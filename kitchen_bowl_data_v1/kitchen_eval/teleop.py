"""Keyboard demonstrations through the benchmark's public control and recording interface."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import signal
import ssl
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlsplit
import uuid

from .catalog import ROOT, load_catalog


class KeyboardController:
    def __init__(self):
        self.targets = None
        self.arms = {}
        self.message = ''

    def action(self, obs, keys, side='left', mode='cartesian', joint=1, slow=False):
        import numpy as np
        from scipy.optimize import least_squares
        from scipy.spatial.transform import Rotation
        from scripts.fridge_ik import SDKArm
        names = obs['joint_names']
        if self.targets is None:
            self.targets = np.asarray(obs['joints'], dtype=float).copy()
        q = self.targets.copy()
        dt = float(obs['dt'])
        factor = .3 if slow else 1.
        axis = lambda positive, negative: int(positive in keys) - int(negative in keys)
        v = np.array([axis('KeyW','KeyS'), axis('KeyA','KeyD')], dtype=float)
        v *= .08 * factor / max(1., float(np.linalg.norm(v)))
        velocity = [*v.tolist(), .25 * factor * axis('KeyQ','KeyE')]
        indices = [names.index(f'xarm_{side}_joint{i}') for i in range(1,8)]
        self.message = ''
        if mode == 'joint':
            index = indices[joint-1]
            q[index] += .18 * dt * factor * axis('Equal','Minus')
        else:
            translation = np.array([axis('ArrowUp','ArrowDown'), axis('ArrowLeft','ArrowRight'),
                                    axis('PageUp','PageDown')]) * .025 * dt * factor
            rotation = np.array([axis('KeyU','KeyJ'),axis('KeyI','KeyK'),axis('KeyO','KeyL')]) * .25 * dt * factor
            if np.any(translation) or np.any(rotation):
                if side not in self.arms:
                    self.arms[side] = SDKArm(side)
                arm = self.arms[side]
                current = np.asarray(obs['joints'])[indices]
                pose, _ = arm.pose(current)
                goal = pose[:3,3] + translation
                orient = Rotation.from_rotvec(rotation).as_matrix() @ pose[:3,:3]
                lo = np.maximum(arm.bounds[0]+1e-7, current-.06)
                hi = np.minimum(arm.bounds[1]-1e-7, current+.06)
                def residual(x):
                    m,_ = arm.pose(x)
                    return np.r_[m[:3,3]-goal,
                                 .12*Rotation.from_matrix(orient.T@m[:3,:3]).as_rotvec(),
                                 .002*(x-current)]
                if np.all(lo < hi):
                    fit = least_squares(residual,np.clip(current,lo,hi),bounds=(lo,hi),max_nfev=35)
                    achieved,_ = arm.pose(fit.x)
                    if np.linalg.norm(achieved[:3,3]-goal) < .006 and np.linalg.norm(
                            Rotation.from_matrix(orient.T@achieved[:3,:3]).as_rotvec()) < .12:
                        q[indices] = fit.x
                    else:
                        self.message = '末端目标暂不可达，请换方向或用关节模式调整。'
                else:
                    self.message = '关节接近限位，请用关节模式向内调整。'
        for i in (1,2):
            index = names.index(f'xarm_{side}_finger_joint{i}')
            q[index] += .025 * dt * factor * axis('KeyV','KeyC')
        limits = np.asarray(obs['joint_limits'])
        changed = q != self.targets
        q[changed] = np.clip(q[changed], limits[changed,0], limits[changed,1])
        self.targets = q
        return dict(joints=q.tolist(), base_velocity=velocity, done=False)


class Session:
    def __init__(self, folder, gpu=None):
        self.folder = folder
        self.gpu = gpu
        self.condition = threading.Condition()
        self.process = None
        self.log = None
        self.out = None
        self.observation = None
        self.controller = KeyboardController()
        self.keys = set()
        self.side = 'left'
        self.mode = 'cartesian'
        self.joint = 1
        self.slow = False
        self.running = False
        self.finished = False
        self.last_input = 0.
        self.port = None
        self.task = None
        self.round = 0
        self.next_tick = 0.

    def start(self, task):
        if task not in load_catalog():
            raise ValueError('未知任务')
        with self.condition:
            if self.process and self.process.poll() is None:
                raise ValueError('请先结束当前回合，等待评分后再开始下一轮')
            if self.log:
                self.log.close()
            self.round += 1
            self.out = self.folder / (time.strftime('%Y%m%d-%H%M%S')+'-'+task+'-'+uuid.uuid4().hex[:6])
            self.folder.mkdir(parents=True,exist_ok=True)
            self.log = self.out.with_suffix('.log').open('wb')
            self.task = task
            self.observation = None
            self.controller = KeyboardController()
            self.keys = set()
            self.running = False
            self.finished = False
            self.last_input = 0.
            self.next_tick = 0.
            command = [sys.executable,'-Bu',str(ROOT/'run_benchmark.py'), '--endpoint',
                       f'http://127.0.0.1:{self.port}/act','--model-name','human-keyboard',
                       '--tasks',task,'--seeds',str(1000+self.round),'--output',str(self.out),
                       '--revision',hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                       '--timeout','86400','--seconds','600','--decisions','6000',
                       '--control-hz','10']
            if self.gpu is not None:
                command += ['--gpus',str(self.gpu)]
            self.process = subprocess.Popen(command,cwd=ROOT,stdout=self.log,stderr=subprocess.STDOUT)

    def input(self, data):
        keys = data.get('keys', [])
        if not isinstance(keys,list) or len(keys)>40 or any(not isinstance(k,str) for k in keys):
            raise ValueError('无效按键')
        side,mode,joint = data.get('side','left'),data.get('mode','cartesian'),data.get('joint',1)
        if side not in ('left','right') or mode not in ('cartesian','joint') or type(joint)!=int or not 1<=joint<=7:
            raise ValueError('无效手臂或控制模式')
        with self.condition:
            self.last_input = time.monotonic()
            self.running = data.get('running') is True
            self.keys = set(keys) if self.running else set()
            self.side,self.mode,self.joint = side,mode,joint
            self.slow = data.get('slow') is True
            if data.get('finish') is True:
                self.finished = True
            self.condition.notify_all()

    def act(self, observation):
        with self.condition:
            self.observation = observation
            while True:
                now = time.monotonic()
                if self.finished:
                    return {'joints': (self.controller.targets.tolist() if self.controller.targets is not None
                                       else observation['joints']), 'base_velocity':[0.,0.,0.], 'done':True}
                if now-self.last_input > .7:
                    self.running = False
                    self.keys.clear()
                if self.running and now>=self.next_tick:
                    result = self.controller.action(observation,self.keys,self.side,self.mode,self.joint,self.slow)
                    self.next_tick = time.monotonic()+observation['dt']
                    return result
                self.condition.wait(.05)

    def state(self):
        with self.condition:
            code = self.process.poll() if self.process else None
            active = self.process is not None and code is None
            obs = self.observation
            result = dict(active=active, ready=active and obs is not None, running=self.running and active,
                          exit_code=code, folder=str(self.out) if self.out else '',
                          instruction=obs['instruction'] if obs else '',
                          step=obs['step'] if obs else 0, t=obs['t'] if obs else 0,
                          rgb=obs['rgb'] if obs else None, operator_rgb=obs.get('operator_rgb') if obs else None, message=self.controller.message,
                          base_pose=obs['base_pose'] if obs else None)
            if self.out and (self.out/'summary.json').is_file() and not active:
                summary=json.loads((self.out/'summary.json').read_text())
                result['summary']=summary['coverage']
                result['report']='/files/'+self.out.name+'/index.html'
                path=self.out/'episodes'/self.task/str(1000+self.round)/'result.json'
                if path.is_file():
                    result['score']=json.loads(path.read_text())['final']
            if not active and code:
                result['error']=Path(self.log.name).read_text(errors='replace')[-3500:]
            return result


def make_server(session, port, host='127.0.0.1', cert=None, key=None):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):
            pass

        def send(self, value, status=200, content_type='application/json; charset=utf-8'):
            data = value if isinstance(value,bytes) else json.dumps(value,ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header('Content-Type',content_type)
            self.send_header('Content-Length',str(len(data)))
            self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff')
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError,ConnectionResetError):
                pass

        def do_GET(self):
            path=urlsplit(self.path).path
            if path=='/':
                return self.send((ROOT/'kitchen_eval/teleop.html').read_bytes(),content_type='text/html; charset=utf-8')
            if path=='/pico':
                return self.send((ROOT/'kitchen_eval/pico_teleop.html').read_bytes(),content_type='text/html; charset=utf-8')
            if path=='/state':
                return self.send(session.state())
            if path=='/tasks':
                return self.send([dict(id=k,title=v['title']) for k,v in load_catalog().items()])
            if path.startswith('/files/'):
                p=(session.folder/unquote(path[7:])).resolve()
                if p.is_relative_to(session.folder.resolve()) and p.is_file():
                    import mimetypes
                    return self.send(p.read_bytes(),content_type=mimetypes.guess_type(str(p))[0] or 'application/octet-stream')
            self.send({'error':'未找到'},404)

        def do_POST(self):
            try:
                origin=self.headers.get('Origin')
                if origin and urlsplit(origin).netloc!=self.headers.get('Host'):
                    return self.send({'error':'请求来源不匹配'},403)
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=8*1024*1024:
                    raise ValueError('请求长度无效')
                data=json.loads(self.rfile.read(size))
                if not isinstance(data,dict):
                    raise ValueError('请求必须为对象')
                if self.path=='/act':
                    return self.send(session.act(data))
                if self.path=='/start':
                    session.start(data.get('task'))
                elif self.path=='/input':
                    session.input(data)
                else:
                    return self.send({'error':'未找到'},404)
                self.send({'ok':True})
            except (ValueError,KeyError,TypeError) as exc:
                self.send({'error':str(exc)},400)
            except Exception as exc:
                self.send({'error':str(exc)},500)
    server=ThreadingHTTPServer((host,port),Handler)
    if cert or key:
        if not cert or not key:
            raise ValueError('Provide both TLS certificate and key')
        context=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(cert,key)
        server.socket=context.wrap_socket(server.socket,server_side=True)
    server.daemon_threads=True
    session.port=server.server_port
    return server


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=8767)
    parser.add_argument('--output',type=Path,default=ROOT/'runs/keyboard_demos')
    parser.add_argument('--gpu',type=int,choices=[0,1,3,4,5,6])
    parser.add_argument('--host',default='127.0.0.1')
    parser.add_argument('--tls-cert',type=Path)
    parser.add_argument('--tls-key',type=Path)
    args=parser.parse_args()
    session=Session(args.output.resolve(),args.gpu)
    server=make_server(session,args.port,args.host,args.tls_cert,args.tls_key)
    scheme='https' if args.tls_cert else 'http'
    print(f'采集服务 {scheme}://{args.host}:{server.server_port}，保存到 {session.folder}',flush=True)
    def stop(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGHUP,stop)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        session.input(dict(finish=True))
        if session.process and session.process.poll() is None:
            try:
                session.process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                session.process.terminate()
        server.server_close()


if __name__=='__main__':
    main()
