"""Rebuild real causal maps and inspect counterfactual first commands only.

No fabricated future frame, commanded pose integration, GT input, or claim of
new navigation. Each checkpoint is a separate first-action comparison.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
from PIL import Image

CANDIDATE=Path(__file__).resolve().parent
ROOT=CANDIDATE.parents[2]
sys.path[:0]=[str(CANDIDATE/'source/depth_method'),str(CANDIDATE/'source/our_method')]
from femto_dev.navigation import NativeFrame
from femto_dev.stage2_nav3d import Nav3DPolicy,load_nav3d
from rgbd_v2.policy import DepthV2Policy


def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True,type=Path)
    out=parser.parse_args().output.resolve();plan=read(out/'experiment_plan.json')
    folder=Path(plan['baseline_case_directory']);rows=[json.loads(s) for s in (folder/'decisions.jsonl').read_text().splitlines()]
    profile=CANDIDATE/'source/depth_method/config/femto_depth_v2_semantic_inspection_v1.json'
    config=read(folder/'derived_config.json')
    certificate=config['development']['stage2_navigation']['depth_v2']['verified_start_certificate']
    assert certificate['setup_receipt_sha256']==sha(folder/'verified_start_setup_eval_only.json')
    config['development']['stage2_navigation']=load_nav3d(profile)['development']['stage2_navigation']
    config['development']['stage2_navigation']['depth_v2']['verified_start_certificate']=certificate
    policy=DepthV2Policy(config,'board');policy.stage=2
    checkpoints={185,199,213,227,241,255};checks=[];started=time.monotonic()
    for i,row in enumerate(rows):
        raw=NativeFrame(np.asarray(Image.open(folder/'rgb'/f'{i:06d}.png').convert('RGB')),
            np.load(folder/'depth_f32'/f'{i:06d}.npy'),*[row['observation_time_s']]*3,i)
        aligned=policy.adapter.aligned_depth_grid(raw);pose=np.asarray(row['estimated_pose_se2'])
        slam=policy.odometry;slam.native_frame=raw;slam.aligned_depth_current=aligned.depth_m
        slam.aligned_frame_current=aligned;slam.pose=pose.copy();slam.map_from_odom=np.asarray(row['slam']['map_from_odom'])
        if len(slam.keyframes)<row['slam']['keyframes']:
            assert len(slam.keyframes)+1==row['slam']['keyframes']
            slam.keyframes.append(slam._capture(aligned))
        slam.graph.nodes=[np.asarray(q) for q in row['slam']['keyframe_map_poses']]
        policy.grid.integrate(aligned,pose)
        if i not in checkpoints:continue
        assert abs(policy.grid.pose_budget-row['map']['pose_budget_m'])<1e-8
        assert np.allclose([k.odom_pose for k in slam.keyframes],row['slam']['keyframe_odom_poses'])
        policy.current_applied=np.asarray(row['receiver_applied_vw'])
        policy.checker.anchor=np.asarray(row['prior_anchor_se2']);policy.checker.startup_rotation=False
        policy.native_frame=raw;policy.semantic_search_state=None;policy.semantic_inspection_retry=None
        policy.view_total_s=0.;policy.view_count=0;policy.bearing_confirmation_hold=None
        policy.localization_prediction_cache=None;policy.current_frame_view_cache=None
        policy.target_bearings.observations=row['stage2_target_bearing_views']['observations']
        policy.target_bearings.last_attempted_sequence=rows[i-1]['stage2_target_bearing_views']['last_attempted_sequence']
        policy.target_bearings.next_attempt_s=-float('inf')
        model=policy._localization_view_model();prefixes=[]
        for angle in [.24,.12,.06]:
            command=np.array([0.,.25]);duration=angle/.25
            support=model.path_support(pose,[(command,duration)])
            motion=policy.checker.motion(pose,command,duration)
            gate=policy._gate(pose,command)
            prefixes.append(dict(angle_rad=angle,predicted_support=support,
                original_minimum_support=model.settings['minimum_support'],
                body_sweep_passed=bool(motion),native_gate_passed=bool(gate)))
        guidance=policy._semantic_search_guidance(raw,pose,True)
        if not guidance or guidance.get('role')!='semantic_support_heading':
            print(json.dumps(dict(sequence=i,prefixes=prefixes,guidance=guidance,
                bearing_request=str(policy.target_bearings.request(raw.time_s,pose)),
                model_sources=model.sources,cloud_samples=len(model.cloud),features=len(model.features),
                logged_model=row['stage2_localization_view_prediction'],
                current_view=policy.current_frame_view_cache[1].last_assessment
                    if policy.current_frame_view_cache is not None else None)),flush=True)
        assert guidance and guidance.get('role')=='semantic_support_heading',guidance
        state=policy.semantic_search_state.copy()
        command=Nav3DPolicy._travel(policy,raw,pose,True)
        command=policy._guard_current_frame_view(raw,pose,command)
        lease=policy._lease_safe(pose,policy.current_applied,command)
        assert command[0]==0 and command[1]>0 and lease,(i,command,lease)
        checks.append(dict(sequence=i,time_s=row['observation_time_s'],
            original_command_vw=row['command_vw'],original_mode=row['stage2_semantic_search']['state']['mode'],
            new_mode=state['mode'],turn_angle_rad=state['turn_angle_rad'],
            turn_tolerance_rad=state['turn_tolerance_rad'],new_first_command_vw=command.tolist(),
            original_native_lease_and_all_brakes_passed=bool(lease),prefix_checks=prefixes,
            cells_with_positive_free_timestamp_including_occupied=int((policy.grid.free_at>0).sum()),
            future_motion_executed=False))
        print(json.dumps(checks[-1]),flush=True)
    assert len(checks)==6
    result=dict(passed=True,scope='six_independent_counterfactual_first_actions_on_original_causal_RGBD_maps',
        original_source_frames=len(rows),checkpoints=checks,GT_input=False,new_navigation_runs=0,new_model_calls=0,
        current_pose_source='original_RGBD_estimate_not_command_integration',
        original_decisions_sha256=sha(folder/'decisions.jsonl'),
        candidate_source_sha256=sha(CANDIDATE/'source/depth_method/femto_dev/stage2_nav3d.py'),
        elapsed_wall_s=time.monotonic()-started)
    (out/'archived_inspection_replay.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(passed=True,checkpoints=6,new_navigation_runs=0)))


if __name__=='__main__':main()
