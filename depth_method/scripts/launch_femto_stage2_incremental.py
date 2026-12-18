"""Run on the Isaac host. One fast-map experiment per new output directory."""
import argparse,json,os,socket,subprocess,time,shutil,hashlib
from pathlib import Path
SOURCE=Path(__file__).resolve().parents[2]
ROOT=Path(os.environ.get('FEMTO_WORKSPACE',str(SOURCE)))
ISAAC=Path('/home/ubuntu/isaacsim/_build/linux-x86_64/release')


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--cases',type=Path,required=True);p.add_argument('--case-id',required=True);p.add_argument('--gpu',type=int,default=0);p.add_argument('--port-offset',type=int,choices=[0,20],default=0);p.add_argument('--speed',type=float,default=.6);p.add_argument('--scope',choices=['startup','navigation'],default='navigation');p.add_argument('--duration',type=float,default=150.);p.add_argument('--detector',action='store_true');p.add_argument('--goal-profile',choices=['rgbd-stage2-v2'],default='rgbd-stage2-v2');p.add_argument('--peek-side',type=int,choices=[-1,0,1],default=0);a=p.parse_args()
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False);port=19680+a.gpu+a.port_offset
    scene=ROOT/'depth_method/scenes/classroom_femto_nav.usda'
    config={'workspace':str(ROOT),'policy_root':str(out/'source_snapshot/depth_method'),'case_id':a.case_id,'cases':str(a.cases.resolve()),'scene':str(scene),'scope':a.scope,'speed_rad_s':a.speed,'duration_s':a.duration,'semantic_detector':a.detector,'goal_profile':a.goal_profile,'peek_side':a.peek_side,'port_offset':a.port_offset,'infrastructure_variant':'two_native_slots_per_gpu'}
    (out/'run_config.json').write_text(json.dumps(config,indent=2)+'\n');snap=out/'source_snapshot';snap.mkdir()
    baseline=json.loads((ROOT/'our_method/docs/v8final_registration_20261029/before_manifest.json').read_text())
    paths=(list((SOURCE/'depth_method/femto_dev').glob('*.py'))+list((SOURCE/'depth_method/evaluation').glob('*.py'))+list((SOURCE/'depth_method/rgbdnav').glob('*.py'))+
        list((SOURCE/'depth_method/assets').glob('femto_nominal_self_depth.*'))+
        list((SOURCE/'depth_method/config').glob('femto*.json'))+[SOURCE/'depth_method/config/method_v1.json',Path(__file__),SOURCE/'depth_method/scripts/run_femto_stage2_incremental_native.py',SOURCE/'depth_method/scripts/serve_femto_three_stage_semantics.py']+
        [SOURCE/'our_method'/name for name in baseline['frozen_runtime_source_sha256']])
    hashes={}
    for path in paths:
        rel=path.relative_to(SOURCE);dest=snap/rel;dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(path,dest);hashes[str(rel)]=hashlib.sha256(path.read_bytes()).hexdigest()
    (out/'source_sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
    env=os.environ.copy()
    for k in ['DISPLAY','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','http_proxy','https_proxy','all_proxy']:env.pop(k,None)
    rt=Path.home()/'.local/share/isaacsim-nvidia-580.105.08';uuids=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).splitlines()
    env.update(CUDA_VISIBLE_DEVICES=uuids[a.gpu].strip(),CUDA_DEVICE_ORDER='PCI_BUS_ID',LD_LIBRARY_PATH=str(rt/'usr/lib/x86_64-linux-gnu')+':'+env.get('LD_LIBRARY_PATH',''),VK_ICD_FILENAMES=str(rt/'nvidia-egl-icd.json'),__EGL_VENDOR_LIBRARY_FILENAMES=str(rt/'usr/share/glvnd/egl_vendor.d/10_nvidia.json'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PXR_WORK_THREAD_LIMIT='8',FEMTO_STARTUP_OUTPUT=str(out),XDG_CACHE_HOME=f'/workspace/wam_nav_recollection/cache/gpu{a.gpu}_slot{a.port_offset}')
    script=snap/'depth_method/scripts/run_femto_stage2_incremental_native.py'
    cmd=[str(ISAAC/'isaac-sim.sh'),'--no-window','--no-ros-env','--/app/extensions/excluded/0=isaacsim.robot.policy.examples','--/isaac/startup/ros_bridge_extension=','--enable','isaacsim.code_editor.python_server','--/exts/isaacsim.code_editor.python_server/host=127.0.0.1',f'--/exts/isaacsim.code_editor.python_server/port={port}',f'--/exts/omni.services.transport.server.http/port={port+1000}','--/exts/omni.services.transport.server.http/host=127.0.0.1','--/plugins/carb.tasking.plugin/threadCount=8','--/plugins/omni.tbb.globalcontrol/maxThreadCount=8','--/renderer/multiGpu/enabled=false',f'--/renderer/activeGpu={a.gpu}','--/physics/cudaDevice=0','--/ngx/enabled=true','--/rtx/post/aa/op=0','--/rtx-transient/dlssg/enabled=false','--/app/file/ignoreUnsavedOnExit=true','--/app/settings/persistent=false','--exec',str(script)]
    with (out/'isaac.log').open('w') as log:proc=subprocess.Popen(cmd,cwd=ISAAC,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    (out/'launch.json').write_text(json.dumps({'pid':proc.pid,'gpu':a.gpu,'command':cmd},indent=2)+'\n')
    code='from pathlib import Path\nexec(compile(Path('+repr(str(script))+').read_text(),'+repr(str(script))+',"exec"))\n';started=time.monotonic()
    while time.monotonic()-started<180:
        if (out/'progress.json').exists():print('Started '+a.case_id,flush=True);return
        if 'isaacsim.exp.full-' in (out/'isaac.log').read_text(errors='replace'):
            try:
                with socket.create_connection(('127.0.0.1',port),timeout=2) as s:
                    s.settimeout(20);s.sendall(code.encode());s.shutdown(socket.SHUT_WR);reply=b''
                    while True:
                        data=s.recv(65536)
                        if not data:break
                        reply+=data
                (out/'bootstrap_receipt.json').write_text(reply.decode());print(reply.decode(),flush=True);return
            except (OSError,TimeoutError):pass
        time.sleep(2)
    raise RuntimeError('Isaac bootstrap timed out')


if __name__=='__main__':main()
