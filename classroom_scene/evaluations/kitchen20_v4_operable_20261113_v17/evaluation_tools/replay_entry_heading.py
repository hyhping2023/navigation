"""Use the actual failed RGB-D view and a causally earlier saved circle map."""
from pathlib import Path
from types import SimpleNamespace
import copy,json,math,sys
import numpy as np
from PIL import Image

OUT=Path(__file__).resolve().parents[1];ROOT=OUT.parents[2]
C=ROOT/'depth_method/candidates/rgbd-v4-target-centered-v17/source'
sys.path[:0]=[str(C/'depth_method'),str(C/'our_method')]
from femto_dev.stage2_nav3d import load_nav3d
from femto_dev.navigation import NativeAdapter,NativeFrame
from rgbd_v4.target import TargetTrack
from rgbd_v4.approach import measured_gap
from rgbd_v4.entry_heading import shared_entry_heading
from rgbd_v3.geometry import CircleMap

old=ROOT/'classroom_scene/evaluations/kitchen20_v4_operable_20261113_v15_repeat_01/runs/kitchen20_12/native/kitchen20_12'
rows={r['observation_sequence']:r for r in map(json.loads,(old/'decisions.jsonl').read_text().splitlines())}
r=next(r for r in rows.values() if r['status']=='v4_correct_final_view_before_entry')
seq=r['observation_sequence'];fix=copy.deepcopy(r['measured_target']);source=rows[fix['sequence']]
assert all(rows[n]['slam']['correction_revision']==0 for n in range(fix['sequence'],seq+1))
cfg=load_nav3d(C/'depth_method/config/femto_depth_v4_target_centered_v17.json')
adapter=NativeAdapter(cfg)
target=TargetTrack(cfg,'board',adapter,SimpleNamespace(source_pose=lambda a,p:np.array(p)))
target.fix=fix;target.source=dict(anchor=0,pose=np.array(source['estimated_pose_se2']),point=np.array(fix['source_point_base']))
pose=np.array(r['estimated_pose_se2']);stamp=r['observation_time_s']
frame=NativeFrame(np.array(Image.open(old/'rgb'/f'{seq:06d}.png')),
    np.load(old/'depth_f32'/f'{seq:06d}.npy'),stamp,stamp,stamp,seq)
live=target.live(pose,stamp);gap=measured_gap(frame,adapter,cfg,live)
length=gap['front_gap_m']-cfg['development']['stage2_navigation']['v4']['desired_gap_m']
endpoint=pose+np.array([length*math.cos(pose[2]),length*math.sin(pose[2]),0.])
normal=r['v4']['workarea_edge']['yaw'];op=cfg['development']['stage2_navigation']['operable']
proposal=shared_entry_heading(target,pose,length,stamp,normal,op['entry_yaw_rad'],.05)
snapshot=old/'maps'/f'{seq//5*5:06d}.npz'
with np.load(snapshot,allow_pickle=False) as z:
    circle=CircleMap(z['single_free']|z['single_occupied'],z['single_occupied'],
        z['origin'],float(z['resolution']),float(z['v3_circle_radius_m']))
    assert float(z['time_s'])<=stamp
    circle_clear=bool(circle.clear(pose));map_time=float(z['time_s'])
old_error=target.live(endpoint,stamp)['center_error']
passed=bool(proposal and abs(live['center_error'])<=.05 and abs(old_error)>.05 and circle_clear)
result=dict(passed=passed,scope='recorded_joint_entry_heading_geometry_no_future_motion',
    sequence=seq,time_s=stamp,semantic_source_time_s=fix['time_s'],current_center_error=live['center_error'],
    old_predicted_endpoint_error=old_error,front_error_rad=normal-pose[2],measured_gap=gap,
    proposal=proposal,proposed_command=[0.,float(np.clip(1.5*proposal['rotation_rad'],-.15,.15))] if proposal else None,
    saved_circle_clear=circle_clear,map_snapshot_time_s=map_time,
    new_navigation_runs=0,new_model_calls=0,future_brakes_or_motor_actions_executed=False,
    original_scores_changed=False,GT_input=False)
(OUT/'archived_entry_heading_replay.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(result,ensure_ascii=False));assert passed
