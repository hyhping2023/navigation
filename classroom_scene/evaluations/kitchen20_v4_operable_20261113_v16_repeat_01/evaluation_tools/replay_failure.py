"""Execute dev-v11 frontend on two archived failing RGB-D intervals only."""
from pathlib import Path
import json
import sys
import cv2
import numpy as np

OUT=Path(__file__).resolve().parents[1];ROOT=OUT.parents[2]
C=ROOT/'depth_method/candidates/rgbd-v4-target-centered-v16/source/depth_method'
sys.path[:0]=[str(C),str(C.parent/'our_method')]
from femto_dev.navigation import NativeAdapter,NativeFrame
from femto_dev.stage2_nav3d import load_nav3d
from rgbd_v4.fusion import FusedPivotSLAM

def main():
    old=ROOT/'classroom_scene/evaluations/kitchen20_v4_operable_20261113_v10_repeat_01/runs/kitchen20_12/native/kitchen20_12'
    config=load_nav3d(C/'config/femto_depth_v4_target_centered_v16.json')
    raw=[json.loads(l) for l in (old/'motion_samples.jsonl').open()]
    rows=[json.loads(l) for l in (old/'decisions.jsonl').open()]
    def frame(seq):
        rgb=cv2.cvtColor(cv2.imread(str(old/'rgb'/f'{seq:06d}.png')),cv2.COLOR_BGR2RGB)
        return NativeFrame(rgb,np.load(old/'depth_f32'/f'{seq:06d}.npy'),seq/10.,seq/10.,seq/10.,seq)
    events=[]
    for seq in (1688,1694):
        adapter=NativeAdapter(config);slam=FusedPivotSLAM(config,adapter)
        prior=frame(1687);aligned=adapter.aligned_depth_grid(prior)
        slam.native_frame=prior;slam.aligned_frame_current=aligned;slam.aligned_depth_current=aligned.depth_m
        points,descriptors=slam.native_features()
        slam.store_reference(points,descriptors,prior.time_s,slam.feature_pixels)
        slam.last_time=prior.time_s;slam.last_sequence=prior.sequence;slam.initialized=True
        for row in raw[:seq+1]:slam.fusion.add(row['samples'],row['time_s'])
        slam.fusion.bias=rows[1687]['v4']['sensor_fusion']['gyro_bias_rad_s'];slam.fusion.bias_samples=300
        current=frame(seq);slam.native_frame=current;slam.stationary_rotation=False
        if seq>1688:
            # Restore the actual stopped feedback history. The original
            # recovery additionally needs two distinct stopped observations.
            slam.loss_since=168.8
            for i in range(1687,seq+1):
                slam.navigation_pivot_allowed(i/10.,rows[i]['receiver_applied_vw'],rows[i-1]['command_vw'])
        result=slam.step(adapter.aligned_depth_grid(current))
        first_recovery=None
        if seq>1688:
            first_recovery=dict(tracked=result.tracked,reason=result.reason,diagnostic=dict(slam.stopped_recovery_diagnostic))
            assert not result.tracked and first_recovery['diagnostic']['status']=='waiting_for_second_stopped_measurement'
            seq+=1;current=frame(seq);slam.native_frame=current
            slam.fusion.add(raw[seq]['samples'],raw[seq]['time_s'])
            slam.navigation_pivot_allowed(seq/10.,rows[seq]['receiver_applied_vw'],rows[seq-1]['command_vw'])
            result=slam.step(adapter.aligned_depth_grid(current))
        events.append(dict(sequence=seq,tracked=result.tracked,reason=result.reason,first_stopped_observation=first_recovery,
            pose=result.pose.tolist(),inliers=result.inliers,residual_m=result.depth_residual_m,
            seeded=slam.seeded_depth_diagnostic,fusion=slam.fusion_diagnostic))
    passed=all(e['tracked'] and e['seeded']['status']=='raw_sensor_seeded_multiscale_depth_consensus' for e in events)
    receipt=dict(passed=passed,scope='archived_two_interval_actual_frontend_component_replay',
        new_navigation_runs=0,new_model_calls=0,GT_input=False,original_scores_changed=False,events=events)
    (OUT/'archived_failure_replay.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(passed=passed,events=[{k:e[k] for k in ('sequence','tracked','reason','pose')} for e in events])))
    assert passed

if __name__=='__main__':main()
