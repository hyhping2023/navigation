"""New actual RTX RGB-D at the two planned viewpoints, before and after facing the remembered board."""
from pathlib import Path
import copy, json, math, os, shlex, subprocess, sys, time
import numpy as np
from PIL import Image

out=Path(__file__).resolve().parent
root=out.parents[2]
case=out.with_name('v5_memory_return_20261119')/'trial/runs/kitchen20_12'
frozen=out/'trial/frozen_source'
sys.path[:0]=[str(frozen/'depth_method'),str(frozen/'our_method')]
pair='--pair' in sys.argv
dest=out/('return_view_pair' if pair else 'return_views')
dest.mkdir(exist_ok=False)

def matrix(x,y,a):
    c,s=math.cos(a),math.sin(a)
    return np.array([[c,s,0.,0.],[-s,c,0.,0.],[0,0,1.,0],[x,y,0.,1.]])

def read(p):
    return json.loads(p.read_text())

def ready(p,proc,timeout):
    start=time.monotonic()
    while not p.exists():
        if proc.poll() is not None or time.monotonic()-start>timeout:
            raise RuntimeError(f'No {p}; process exit {proc.poll()}')
        time.sleep(.15)

seq=1390
with (case/'camera_states_eval_only.jsonl').open() as f:
    original=json.loads(next(line for i,line in enumerate(f) if i==seq))
with np.load(case/'maps/001390.npz') as z:
    initial=z['pose'].copy()
    board=next(o for o in json.loads(str(z['v5_semantic_objects_json'])) if o['sequence']==779 and o['label']=='board')
source=original['bodies']['/World/L1Air/DemoPhysics/Base']
base=np.asarray(source)
initial_planar=matrix(*base[3,:2],math.atan2(base[0,1],base[0,0]))
map_to_sim=np.linalg.inv(matrix(*initial))@initial_planar
probe=read(out/'observation_position_probe.json')
views=[('initial_heading',initial)]
for label in ('original','observed_view'):
    x,y=probe[label]['viewpoint']
    point=board['center_xy']
    views.append((label,[x,y,math.atan2(point[1]-y,point[0]-x)]))
if pair:
    views=[('stopped_1',views[-1][1]),('stopped_2',views[-1][1])]
template=root/'classroom_scene/evaluations/kitchen20_sim62_transfer12_v27_20261117_v1/camera_bootstrap.json'
cmd=['/home/ubuntu/envs/isaaclab3-sim6.2/bin/python',str(root/'depth_method/compat/isaaclab3_sim62/renderer_service.py'),
     '--output',str(dest),'--scene',str(out/'trial/scene_input.usda'),'--camera-template',str(template),'--backend','isaacsim_rtx',
     '--audit-body-poses','--device','cuda:0','--kit_args=--/renderer/activeGpu=3 --/renderer/multiGpu/enabled=false --/plugins/carb.tasking.plugin/threadCount=8 --/plugins/omni.tbb.globalcontrol/maxThreadCount=8 --/app/settings/persistent=false']
docker=['docker','exec','--user','ubuntu','-e','CUDA_VISIBLE_DEVICES=3','-e','PYTHONDONTWRITEBYTECODE=1','-e','OPENBLAS_NUM_THREADS=1','team-gpu7','bash','-c','source /home/ubuntu/isaaclab3-sim62.env\nexec '+shlex.join(cmd)]
with (dest/'renderer.log').open('x') as log:
    proc=subprocess.Popen(docker,stdout=log,stderr=subprocess.STDOUT)
    try:
        ready(dest/'ready.json',proc,300)
        for i,(name,pose) in enumerate(views):
            transform=np.linalg.inv(initial_planar)@matrix(*pose)@map_to_sim
            req=copy.deepcopy(original);req.update(sequence=i,time_s=0.,policy_input=False)
            for c in req['cameras'].values():
                c['matrix']=(np.asarray(c['matrix'])@transform).tolist()
            for k,m in req['bodies'].items():
                req['bodies'][k]=(np.asarray(m)@transform).tolist()
            stem=f'{i:06d}';tmp=dest/(stem+'.tmp');tmp.write_text(json.dumps(req));tmp.replace(dest/(stem+'.request.json'))
            ready(dest/(stem+'.response.npz'),proc,120)
            assert read(dest/(stem+'.pose_audit.json'))['passed']
    finally:
        (dest/'STOP').touch()
        proc.wait(timeout=90)
from femto_dev.semantics import StationSAM
from femto_dev.navigation import NativeFrame,NativeAdapter
import torch
torch.cuda.set_device(3);torch.set_num_threads(2)
cfg=read(case/'derived_config.json');cfg['development']['stage2_navigation']['target_centered_mode']=True
model=StationSAM(cfg,'cuda:3')
adapter=NativeAdapter(cfg)
from rgbd_v4.workarea_view import WorkareaViewTrack
from types import SimpleNamespace
tracker=WorkareaViewTrack(cfg,'board',adapter,SimpleNamespace(source_pose=lambda anchor,pose:pose,anchor_id=0))
tracker.view_refresh_allowed_since_s=200.
rows=[]
for i,(name,pose) in enumerate(views):
    with np.load(dest/f'{i:06d}.response.npz') as z:
        rgb=z['rgb'][...,:3];depth=z['depth'].astype(np.float32,copy=True)
    depth[~np.isfinite(depth)|(depth<.25)|(depth>2.88)]=np.nan
    stamp=200.+.5*i
    frame=NativeFrame(rgb,depth,stamp,stamp,stamp,2000+5*i)
    found=model.detect(frame,'board')
    _,_,_,_,_,uv,inside=adapter.project(frame)
    pixels=np.rint(uv[inside]).astype(int)
    counts=[int(d['mask'][pixels[:,1],pixels[:,0]].sum()) for d in found]
    color=rgb.copy()
    for d in found:
        color[d['mask']]=(.6*color[d['mask']]+.4*np.array([0,255,125])).astype(np.uint8)
    Image.fromarray(color).save(dest/(name+'.jpg'),quality=85)
    rows.append(dict(view=name,xyyaw=np.asarray(pose).tolist(),targets=len(found),scores=[d['score'] for d in found],depth_points=counts))
    if pair:
        accepted=tracker.update_native(frame,np.array(pose),found,anchor=0,source_pose=np.array(pose))
        rows[-1].update(accepted=bool(accepted),committed_source=None if tracker.fix is None else int(tracker.fix['sequence']),association_reason=tracker.association_diagnostics.get('reason'))
record=dict(case='kitchen20_12',scenario='static camera poses, no physical movement',map_sequence=seq,remembered_source=779,
            navigation_runs=0,independent_new_rgb_requests=len(rows),rows=rows)
(dest/'validation.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record))
