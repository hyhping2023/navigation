"""Offline development evidence; never count reference trajectories as V1 rollouts."""
import argparse
import json
import math
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]; WORKSPACE = ROOT.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/'scripts'))
from run_v1 import prepare, frame_from_recording
from rgbdnav.contracts import load_config
from rgbdnav.odometry import RGBDOdometry
from rgbdnav.policy import DepthPolicy
from rgbdnav.planning import wrap


def main():
    p = argparse.ArgumentParser(); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--vo-frames', type=int, default=90); args = p.parse_args()
    config = load_config(); prepare(args.output)
    evidence = WORKSPACE/'classroom_scene/outputs/rgbd_testcases_20261029_v4'
    cases = json.loads((evidence/'frozen_cases.json').read_text())
    if isinstance(cases, dict): cases = cases.get('cases', cases)
    episodes = {p.parent.name: p.parent for p in evidence.glob('*/episodes/*/observations.jsonl')}
    case_meta = {c['id']: c for c in cases}
    cold = []; vo = []; started = time.monotonic()
    for name, episode in sorted(episodes.items()):
        obs = json.loads((episode/'observations.jsonl').open().readline())
        frame = frame_from_recording(episode, obs); category = case_meta[name]['target']
        policy = DepthPolicy(config, category); output = policy.step(frame)
        cold.append(dict(case=name, group=case_meta[name]['group'], category=category,
                         decision=output, offline_only=True))
        (args.output/f'{name}_initial_decision.json').write_text(json.dumps(cold[-1], indent=2)+'\n')
        np.savez_compressed(args.output/f'{name}_initial_map.npz',
            known=policy.grid.layers()[0], occupied=policy.grid.layers()[1],
            free_height_count=((policy.grid.time-policy.grid.free_at <= config['mapping']['free_age_s']).sum(axis=2)
                               if math.isfinite(policy.grid.time) else np.zeros(policy.grid.free_at.shape[:2], int)),
            origin=policy.grid.origin, resolution=policy.grid.resolution)
        print(json.dumps(dict(case=name, tracking=output['tracking']['reason'],
                              status=output['status'], map=output['map'])), flush=True)
    for name in ['door_01', 'desks_01', 'workarea_01']:
        episode = episodes[name]; tracker = RGBDOdometry(config); rows = []
        observations = [json.loads(line) for line in (episode/'observations.jsonl').open()][:args.vo_frames]
        initial = observations[0]; angle = initial['yaw_rad']; cs, sn = math.cos(angle), math.sin(angle)
        initial_rotation = np.array([[cs, -sn], [sn, cs]])
        for obs in observations:
            tracking = tracker.step(frame_from_recording(episode, obs))
            # Evaluation ONLY, after the camera-only estimator returns. Not passed to any navigator.
            relative_xy = (np.asarray(obs['position'][:2])-initial['position'][:2]) @ initial_rotation
            relative_yaw = wrap(obs['yaw_rad']-initial['yaw_rad'])
            rows.append(dict(sequence=obs['index'], time_s=obs['time_s'], tracked=tracking.tracked,
                reason=tracking.reason, estimated_pose=tracking.pose.tolist(),
                evaluator_relative_pose=[*relative_xy, relative_yaw],
                evaluator_position_error_m=float(np.linalg.norm(tracking.pose[:2]-relative_xy)),
                evaluator_yaw_error_rad=abs(wrap(tracking.pose[2]-relative_yaw)),
                inliers=tracking.inliers, depth_residual_m=tracking.depth_residual_m))
        (args.output/f'{name}_vo.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        accepted = [r for r in rows if r['tracked']]
        vo.append(dict(case=name, frames=len(rows), accepted=len(accepted), rejected=len(rows)-len(accepted),
            final_position_error_m=rows[-1]['evaluator_position_error_m'],
            final_yaw_error_rad=rows[-1]['evaluator_yaw_error_rad'],
            max_accepted_position_error_m=max((r['evaluator_position_error_m'] for r in accepted), default=None),
            rejection_reasons={reason: sum(r['reason']==reason for r in rows if not r['tracked']) for reason in set(r['reason'] for r in rows if not r['tracked'])}))
    summary = dict(revision='rgbd-v1', baseline='v8final', scope='offline_existing_reference_rgbd_development_audit',
        lidar_used=False, oracle_input_to_policy=False, semantic_detector_executed=False,
        closed_loop_v1_navigation_runs=0, navigation_success_rate=None,
        cold_start_frames=len(cold), cold_start_nonzero_commands=int(sum(np.max(np.abs(r['decision']['command_vw'])) > 0 for r in cold)),
        cold_start_tracked=int(sum(r['decision']['tracking']['tracked'] for r in cold)),
        voxel_visibility_audit=cold, causal_rgbd_odometry_replays=vo,
        wall_seconds=time.monotonic()-started,
        limitation='Existing RGB-D was recorded under an oracle reference controller. Counterfactual decisions do not change later frames; no V1 arrival/collision or closed-loop success claims.')
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False)+'\n')
    print(json.dumps({k: summary[k] for k in ['cold_start_frames', 'cold_start_nonzero_commands', 'cold_start_tracked', 'causal_rgbd_odometry_replays', 'wall_seconds']}, indent=2))


if __name__ == '__main__': main()
