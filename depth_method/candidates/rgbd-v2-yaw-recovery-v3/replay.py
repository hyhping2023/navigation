"""Causal frontend replay of saved RGB-D, with evaluation poses used afterwards."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
CANDIDATE = Path(__file__).resolve().parent
sys.path[:0] = [str(CANDIDATE/'source/depth_method'), str(CANDIDATE/'source/our_method')]
from femto_dev.navigation import NativeAdapter, NativeFrame
from femto_dev.stage2_slam import KeyframeSLAM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, default=ROOT/'classroom_scene/evaluations/kitchen20_nav5_20261108_v2')
    parser.add_argument('--cases', nargs='+')
    parser.add_argument('--include-navigation',action='store_true')
    args = parser.parse_args(); out = args.output.resolve(); out.mkdir(parents=True, exist_ok=False)
    baseline = args.baseline.resolve()
    summary = []
    for name in args.cases or json.loads((baseline/'experiment_plan.json').read_text())['cases']:
        folder = baseline/'runs'/name/'native'/name
        config = json.loads((folder/'derived_config.json').read_text())
        config['development']['stage2_navigation']=json.loads((CANDIDATE/'source/depth_method/config/femto_depth_v2_yaw_recovery_v3.json').read_text())
        rows = [json.loads(line) for line in (folder/'decisions.jsonl').read_text().splitlines()]
        # Only replay the startup prefix under the stationary constraint.
        cutoff=next((i for i,r in enumerate(rows) if r.get('stage',1)!=1),len(rows))
        if not args.include_navigation:rows=rows[:cutoff]
        adapter = NativeAdapter(config); odometry = KeyframeSLAM(config, adapter)
        odometry.stationary_rotation = True
        traces = []; timings = []; recorded_poses = []
        for i, row in enumerate(rows):
            t = row['observation_time_s']
            native = NativeFrame(np.array(Image.open(folder/'rgb'/f'{i:06d}.png').convert('RGB')),
                np.load(folder/'depth_f32'/f'{i:06d}.npy'), t, t, t, i)
            odometry.native_frame = native
            if args.include_navigation:
                pivot=odometry.navigation_pivot_allowed(t,row['receiver_applied_vw'],rows[i-1]['command_vw'] if i else None)
                odometry.stationary_rotation=row['stage']==1 or pivot
            aligned = adapter.aligned_depth_grid(native)
            began = time.perf_counter(); tracked = odometry.step(aligned)
            timings.append(time.perf_counter()-began)
            recorded_poses.append(tracked.pose.copy())
            traces.append(dict(sequence=i, time_s=t, tracked=tracked.tracked, reason=tracked.reason,
                inliers=tracked.inliers, yaw_rad=float(tracked.pose[2]),
                registration=dict(odometry.stationary_yaw_diagnostic),navigation_pivot=dict(odometry.navigation_pivot_diagnostic)))
        # Evaluation-only state is not opened until every frontend decision is complete.
        states = np.load(folder/'states_eval_only.npy')
        actual = np.array([states[np.argmin(abs(states[:,0]-r['observation_time_s'])),4] for r in rows])
        truth_xy=np.array([states[np.argmin(abs(states[:,0]-r['observation_time_s'])),1:3] for r in rows])
        heading=states[0,4];basis=np.array([[np.cos(heading),-np.sin(heading)],[np.sin(heading),np.cos(heading)]])
        truth_xy=(truth_xy-truth_xy[0])@basis
        position_errors=np.linalg.norm(np.array(recorded_poses)[:,:2]-truth_xy,axis=1)
        actual = actual-actual[0]; estimated = np.array(recorded_poses)[:,2]
        errors = np.degrees(np.abs(np.arctan2(np.sin(estimated-actual),np.cos(estimated-actual))))
        item = dict(case=name, frames=len(rows), tracked=sum(t['tracked'] for t in traces),
            original_tracked=sum(r['tracking']['tracked'] for r in rows),
            reasons=dict(Counter(t['reason'] for t in traces)),
            maximum_position_error_m_evaluation_only=float(position_errors.max()),
            maximum_yaw_error_deg_evaluation_only=float(errors.max()),
            frontend_median_ms=float(np.median(timings)*1000), frontend_p95_ms=float(np.percentile(timings,95)*1000),
            failed_sequences=[t['sequence'] for t in traces if not t['tracked']])
        (out/(name+'.json')).write_text(json.dumps(dict(summary=item,frames=traces),indent=2)+'\n')
        summary.append(item); print(json.dumps(item),flush=True)
        (out/'summary.json').write_text(json.dumps(dict(scope='saved_observation_frontend_replay',
            new_navigation_runs=0, model_calls=0,recorded_actuator_history_used_only_for_motion_constraint=args.include_navigation, evaluation_poses_opened_after_frontend_decisions=True,
            source_sha256=json.loads((CANDIDATE/'source_sha256.json').read_text()),
            cases=summary),indent=2)+'\n')


if __name__ == '__main__': main()
