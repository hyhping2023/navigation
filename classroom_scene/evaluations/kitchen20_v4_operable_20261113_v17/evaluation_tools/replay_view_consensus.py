"""Original recorded RGB-D only; never executes a future navigation action."""
from pathlib import Path
import json,sys
import numpy as np
from PIL import Image
from types import SimpleNamespace
OUT=Path(__file__).resolve().parents[1];ROOT=OUT.parents[2]
sys.path.insert(0,str(ROOT/'depth_method/candidates/rgbd-v4-target-centered-v17/source/depth_method'))
sys.path.insert(0,str(ROOT/'depth_method/candidates/rgbd-v4-target-centered-v17/source/our_method'))
from femto_dev.navigation import NativeAdapter,NativeFrame
from femto_dev.stage2_nav3d import load_nav3d
from rgbd_v4.task_region import RegionTrack
folder=ROOT/'classroom_scene/evaluations/kitchen20_v4_operable_20261113_v9/runs/kitchen20_12/native/kitchen20_12'
rows={r['observation_sequence']:r for r in map(json.loads,(folder/'decisions.jsonl').read_text().splitlines())}
cfg=load_nav3d(ROOT/'depth_method/candidates/rgbd-v4-target-centered-v17/source/depth_method/config/femto_depth_v4_target_centered_v17.json')
adapter=NativeAdapter(cfg);slam=SimpleNamespace(anchor_id=0,source_pose=lambda a,p:np.array(p))
r=RegionTrack(cfg,'sink',adapter,slam);source=rows[1161]
r.fix=dict(source['measured_target']);r.source=dict(anchor=0,
    pose=np.array(rows[r.fix['sequence']]['estimated_pose_se2']),point=np.array(r.fix['source_point_base']))
r.region=dict(anchor=0,pose=np.zeros(3),point=np.array(source['v4']['task_region']['region_center']),time_s=87.,sequence=870,radius_m=.18)
r.identity_seen_s=source['v4']['task_region']['latest_identity_time_s'];r.view_refresh_allowed_since_s=162.3
events=[];initial=r.center().copy()
for seq in [1626,1631]:
    image=np.array(Image.open(folder/'rgb'/f'{seq:06d}.png'))
    depth=np.load(folder/'depth_f32'/f'{seq:06d}.npy')
    frame=NativeFrame(image,depth,seq*.1,seq*.1,seq*.1,seq)
    with np.load(folder/'inference'/f'{seq:06d}.response.npz',allow_pickle=False) as z:
        detections=[dict(mask=m,score=float(s)) for m,s in zip(z['masks'],z['scores'])]
    accepted=r.update_native(frame,np.array(rows[seq]['estimated_pose_se2']),detections)
    events.append(dict(sequence=seq,accepted=accepted,association=r.association_diagnostics,
        original_status=rows[min(seq+1,max(rows))]['status'],source_time_s=r.fix['time_s']))
result=dict(scope='saved_RGBD_component_replay_no_future_motion',new_model_calls=0,new_navigation_runs=0,
    events=events,persistent_region_unchanged=bool(np.allclose(initial,r.center())),source_time_restamped=False,
    same_instance_measurement_updated=bool(events[-1]['accepted']))
(OUT/'same_instance_view_replay.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(result,ensure_ascii=False))
