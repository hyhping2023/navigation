"""Replay the original turn-to-forward sensor prefix, without map or motion."""
from pathlib import Path
import json,sys
import cv2
import numpy as np
OUT=Path(__file__).resolve().parents[1];ROOT=OUT.parents[2]
C=ROOT/'depth_method/candidates/rgbd-v4-target-centered-v17/source/depth_method'
sys.path[:0]=[str(C),str(C.parent/'our_method')]
from femto_dev.navigation import NativeAdapter,NativeFrame
from femto_dev.stage2_nav3d import load_nav3d
from rgbd_v4.fusion import FusedPivotSLAM
old=ROOT/'classroom_scene/evaluations/kitchen20_v4_operable_20261113_v10_repeat_01/runs/kitchen20_12/native/kitchen20_12'
rows=[json.loads(l) for l in (old/'decisions.jsonl').open()]
raw=[json.loads(l) for l in (old/'motion_samples.jsonl').open()]
config=load_nav3d(C/'config/femto_depth_v4_target_centered_v17.json')
adapter=NativeAdapter(config);slam=FusedPivotSLAM(config,adapter)
slam.allow_navigation_pivot=True;slam.suspend_loop_closure=True
def frame(seq):
    rgb=cv2.cvtColor(cv2.imread(str(old/'rgb'/f'{seq:06d}.png')),cv2.COLOR_BGR2RGB)
    return NativeFrame(rgb,np.load(old/'depth_f32'/f'{seq:06d}.npy'),seq/10.,seq/10.,seq/10.,seq)
start=1654;prior=frame(start);aligned=adapter.aligned_depth_grid(prior)
slam.native_frame=prior;slam.aligned_frame_current=aligned;slam.aligned_depth_current=aligned.depth_m
points,desc=slam.native_features();slam.store_reference(points,desc,prior.time_s,slam.feature_pixels)
slam.last_time=prior.time_s;slam.last_sequence=prior.sequence;slam.initialized=True
for row in raw[:start+1]:slam.fusion.add(row['samples'],row['time_s'])
slam.fusion.bias=rows[start]['v4']['sensor_fusion']['gyro_bias_rad_s'];slam.fusion.bias_samples=300
for seq in range(1650,start+1):slam.navigation_pivot_allowed(seq/10.,rows[seq]['receiver_applied_vw'],rows[seq-1]['command_vw'])
events=[]
for seq in range(start+1,1697):
    current=frame(seq);slam.native_frame=current
    slam.fusion.add(raw[seq]['samples'],raw[seq]['time_s'])
    pivot=slam.navigation_pivot_allowed(seq/10.,rows[seq]['receiver_applied_vw'],rows[seq-1]['command_vw'])
    slam.stationary_rotation=pivot
    result=slam.step(adapter.aligned_depth_grid(current))
    readiness=None
    if pivot and rows[seq]['command_vw'][0]>0:
        readiness=slam.translation_handover_ready(current)
    events.append(dict(sequence=seq,time_s=seq/10.,tracked=result.tracked,reason=result.reason,
        stationary_rotation_model=pivot,translation_readiness_requested=readiness,
        handover=dict(slam.translation_handover_diagnostic),seeded=dict(slam.seeded_depth_diagnostic)))
losses=[e['sequence'] for e in events if not e['tracked']]
receipt=dict(passed=not losses,scope='archived_sensor_sequence_actual_frontend_only_no_planner',
    source_prefix_start=start,source_prefix_end=1696,frames=len(events),tracking_loss_sequences=losses,
    original_commands_used_only_as_feedback_contract=True,new_commands_executed=False,
    new_navigation_runs=0,new_model_calls=0,GT_input=False,events=events)
(OUT/'archived_handover_prefix_replay.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(dict(passed=not losses,frames=len(events),losses=losses,
    handovers=[dict(sequence=e['sequence'],ready=e['translation_readiness_requested']) for e in events if e['translation_readiness_requested'] is not None])))
assert not losses
