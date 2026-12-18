"""Actual archived RGB-D/estimated poses only; no future action execution."""
from pathlib import Path
from types import SimpleNamespace
import copy,json,sys
import numpy as np
from PIL import Image

OUT=Path(__file__).resolve().parents[1];ROOT=OUT.parents[2]
C=ROOT/'depth_method/candidates/rgbd-v4-target-centered-v17/source'
sys.path[:0]=[str(C/'depth_method'),str(C/'our_method')]
from femto_dev.navigation import NativeAdapter,NativeFrame
from femto_dev.stage2_nav3d import load_nav3d
from rgbd_v4.operable import OperablePolicy
from rgbd_v4.completed_view_bridge import CompletedViewBridge

old=ROOT/'classroom_scene/evaluations/kitchen20_v4_operable_20261113_v14/runs/kitchen20_12/native/kitchen20_12'
rows={r['observation_sequence']:r for r in map(json.loads,(old/'decisions.jsonl').read_text().splitlines())}
origin=rows[1931];fix=copy.deepcopy(origin['measured_target']);source=rows[fix['sequence']]
assert all(rows[n]['slam']['correction_revision']==0 for n in range(1930,2121))
cfg=load_nav3d(C/'depth_method/config/femto_depth_v4_target_centered_v17.json')
p=OperablePolicy(cfg,'sink')
p.target.odometry=SimpleNamespace(anchor_id=0,source_pose=lambda anchor,pose:np.array(pose))
p.target.fix=fix;p.target.source=dict(anchor=0,pose=np.array(source['estimated_pose_se2']),point=np.array(fix['source_point_base']))
p.target.region=dict(anchor=0,pose=np.zeros(3),point=np.array(origin['v4']['task_region']['region_center']))
p.target.identity_seen_s=origin['v4']['target_track']['latest_identity_time_s']
p.target.begin_local_reference(origin['observation_time_s'])
p.completed_view_bridge=CompletedViewBridge(p.op,p.v4,np.array(origin['estimated_pose_se2']),
    origin['observation_time_s'],(720,1280,3),fix,True,source['v4']['stage2_orientation']['observe_since_s'])
p.edge.current=lambda:origin['v4']['workarea_edge']
p.stage=2;p.phase='transit'
p.staging_orientation=copy.deepcopy(rows[2118]['v4']['stage2_orientation'])
events=[]
for seq in (2118,2120):
    row=rows[seq];p.current_applied=np.array(row['receiver_applied_vw'])
    frame=NativeFrame(np.array(Image.open(old/'rgb'/f'{seq:06d}.png')),
        np.load(old/'depth_f32'/f'{seq:06d}.npy'),seq/10.,seq/10.,seq/10.,seq)
    stopped=bool(np.max(abs(p.current_applied))<.005)
    command=p._orient_staging(frame,np.array(row['estimated_pose_se2']),stopped)
    events.append(dict(sequence=seq,time_s=seq/10.,old_status=row['status'],
        new_status=p.status,stage=p.stage,command=command.tolist(),
        semantic_source_time_s=p.target.fix['time_s'],range=p.range_result,
        bridge=p.completed_view_bridge.diagnostics() if p.completed_view_bridge is not None else p.completed_view_bridge_receipt))
passed=bool(events[0]['stage']==2 and events[1]['stage']==3 and
    events[1]['new_status']=='v4_completed_view_depth_handover' and
    all(not any(e['command']) and e['semantic_source_time_s']==193. for e in events))
result=dict(passed=passed,scope='recorded_full_policy_handover_component_no_future_motion',
    events=events,new_navigation_runs=0,new_model_calls=0,future_motor_actions_executed=False,
    GT_input=False,original_scores_changed=False)
p.shutdown()
(OUT/'archived_completed_view_handover_replay.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(dict(passed=passed,events=[{k:v for k,v in e.items() if k not in ('range','bridge')} for e in events])))
assert passed
