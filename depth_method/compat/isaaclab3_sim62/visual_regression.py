"""Render actual RTX regression views for sink orientation and the complete robot."""
from __future__ import annotations
import argparse
from copy import deepcopy
import json
from pathlib import Path
import shlex
import subprocess
import time

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[3]


def write(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value));tmp.replace(path)


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--phase',choices=['before','after'],required=True)
    p.add_argument('--backend',default='isaacsim_rtx',choices=['isaacsim_rtx','newton_warp','ovrtx'])
    p.add_argument('--gpu',type=int,default=4);p.add_argument('--trajectory',action='store_true');a=p.parse_args()
    out=a.output.resolve();dest=out/a.phase/a.backend;dest.mkdir(parents=True,exist_ok=False)
    old=ROOT/'classroom_scene/evaluations/kitchen20_sim62_20261115_v1'
    frames=[json.loads(x) for x in (old/'runs/kitchen20_03/camera_states_eval_only.jsonl').read_text().splitlines()]
    requests=[]
    # True saved physical body poses, never estimates or policy inputs.
    for index in [0,len(frames)//2,len(frames)-1]:
        requests.append(dict(label=f'robot_{index:06d}',frame=deepcopy(frames[index]),
                             eye=[-.6,.4,2.8],target=[1.85,2.45,.60]))
    requests.append(dict(label='sink_front',frame=deepcopy(frames[-1]),
                         eye=[.65,2.70,1.65],target=[2.30,2.70,.78]))
    requests.append(dict(label='sink_oblique',frame=deepcopy(frames[-1]),
                         eye=[.65,1.10,2.10],target=[2.30,2.70,.75]))
    if a.trajectory:
        indices=list(range(0,len(frames),2))
        if indices[-1]!=len(frames)-1:indices.append(len(frames)-1)
        for i,index in enumerate(indices):
            frame=deepcopy(frames[index]);xyz=np.array(frame['bodies']['/World/L1Air/DemoPhysics/Base'])[3,:3]
            requests.append(dict(label=f'trajectory_{i:06d}',frame=frame,
                eye=(xyz+[-1.8,-1.6,2.0]).tolist(),target=(xyz+[0,0,.55]).tolist()))
    # Export OpenGL observer camera matrices with USD, without launching Kit.
    converter='''import json,sys
from pxr import Gf
d=json.load(sys.stdin)
for r in d:
 m=Gf.Matrix4d().SetLookAt(Gf.Vec3d(*r['eye']),Gf.Vec3d(*r['target']),Gf.Vec3d(0,0,1)).GetInverse()
 for c in r['frame']['cameras'].values():c['matrix']=[list(row) for row in m]
json.dump(d,sys.stdout)
'''
    converted=subprocess.run(['docker','exec','-i','-u','ubuntu','team-gpu7',
        '/home/ubuntu/envs/isaaclab3-sim6.2/bin/python','-c',converter],
        input=json.dumps(requests),capture_output=True,text=True,check=True)
    requests=json.loads(converted.stdout)
    write(dest/'observer_requests.json',requests);write(dest/'camera_template.json',requests[0]['frame'])
    script=(out/'before/depth_method/compat/isaaclab3_sim62/renderer_service.py' if a.phase=='before'
            else ROOT/'depth_method/compat/isaaclab3_sim62/renderer_service.py')
    scene=(old/'scene_input.usda' if a.phase=='before' else out/'scene_input.usda')
    internal=lambda x:'/workspace/navigation/'+str(x.relative_to(ROOT))
    cmd=['/home/ubuntu/envs/isaaclab3-sim6.2/bin/python',internal(script),
        '--output',internal(dest),'--scene',internal(scene),'--camera-template',internal(dest/'camera_template.json'),
        '--backend',a.backend,'--device','cuda:0',
        '--kit_args='+f'--/renderer/activeGpu={a.gpu} --/renderer/multiGpu/enabled=false --/plugins/carb.tasking.plugin/threadCount=8 --/plugins/omni.tbb.globalcontrol/maxThreadCount=8']
    if a.phase=='after' and a.backend=='isaacsim_rtx':cmd.append('--audit-body-poses')
    command=['docker','exec','-u','ubuntu','-e',f'CUDA_VISIBLE_DEVICES={a.gpu}',
             '-e','OMP_NUM_THREADS=1','-e','OPENBLAS_NUM_THREADS=1','team-gpu7','bash','-c',
             'source /home/ubuntu/isaaclab3-sim62.env\nexec '+shlex.join(cmd)]
    started=time.monotonic();records=[]
    with (dest/'service.log').open('w') as log:
        proc=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
        try:
            while not(dest/'ready.json').exists():
                if proc.poll() is not None:raise RuntimeError('Renderer failed; inspect service.log')
                if time.monotonic()-started>300:raise TimeoutError('Renderer startup')
                time.sleep(.1)
            for r in requests:
                name=r['label'];write(dest/(name+'.request.json'),r['frame']);began=time.monotonic()
                response=dest/(name+'.response.npz')
                while not response.exists():
                    if proc.poll() is not None:raise RuntimeError('Renderer exited')
                    error=dest/(name+'.error.json')
                    if error.exists():raise RuntimeError(error.read_text())
                    if time.monotonic()-began>60:raise TimeoutError(name)
                    time.sleep(.01)
                with np.load(response) as d:
                    Image.fromarray(d['rgb']).save(dest/(name+'.png'));np.save(dest/(name+'_depth.npy'),d['depth'])
                    records.append(dict(label=name,render_seconds=float(d['render_wall_s']),
                                        eye=r['eye'],target=r['target'],original_physics_time_s=r['frame']['time_s']))
                response.unlink();(dest/(name+'.request.json')).unlink()
                if not name.startswith('trajectory') or int(name[-6:])%50==0:
                    print(a.phase,a.backend,name,flush=True)
        finally:
            (dest/'STOP').touch()
            try:proc.wait(timeout=45)
            except subprocess.TimeoutExpired:proc.terminate();proc.wait(timeout=15)
    write(dest/'capture_receipt.json',dict(completed=True,phase=a.phase,backend=a.backend,records=records,
        navigation_runs=0,model_calls=0,physics_steps=0,source='saved actual case03 body poses; fixed observer views',
        original_material_parameters_changed=False))
    if a.trajectory:
        import imageio_ffmpeg
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-loglevel','error','-framerate','5',
            '-i',str(dest/'trajectory_%06d.png'),'-vf','scale=640:360','-c:v','libvpx-vp9',
            '-deadline','realtime','-cpu-used','6','-threads','2','-crf','34','-b:v','0',
            str(dest/'corrected_visual_trajectory.webm')],check=True)


if __name__=='__main__':main()
