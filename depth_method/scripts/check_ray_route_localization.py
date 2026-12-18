"""Check recorded ray-map proposals against the unchanged current RGB-D guard.

No SLAM replay, future frame, simulator state, command execution, or model call.
The current guard predicts only its configured 0.4 second horizon, not a whole
route's future localization success.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'depth_method'), str(ROOT / 'our_method')]
import cv2
import numpy as np
from PIL import Image
from femto_dev.navigation import NativeAdapter, NativeFrame
from femto_dev.three_stage import NativeMotionOdometry
from femto_dev.stage2_live_view import CurrentFrameView


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--replay', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    cv2.setNumThreads(1)
    results = []
    for name in ['door_cold_start_05', 'station_transfer_continuous_session_01']:
        replay = args.replay / name
        report = json.loads((replay / 'report.json').read_text())
        folder = Path(report['source_case'])
        config = json.loads((replay / 'derived_config.json').read_text())
        settings = config['development']['stage2_navigation']['localization_views']
        assert settings['current_frame_horizon']['enabled']
        adapter = NativeAdapter(config)
        slam = NativeMotionOdometry(config, adapter)
        rows = {r['observation_sequence']: r for r in map(json.loads, (folder / 'decisions.jsonl').read_text().splitlines())}
        models = {}
        for query in report['queries']:
            seq = query['sequence']
            row = rows[seq]
            if seq not in models:
                stamp = row['observation_time_s']
                rgb_path = folder / 'rgb' / f'{seq:06d}.png'
                depth_path = folder / 'depth_f32' / f'{seq:06d}.npy'
                frame = NativeFrame(np.asarray(Image.open(rgb_path).convert('RGB')), np.load(depth_path), stamp, stamp, stamp, seq)
                slam.native_frame = frame
                slam.aligned_depth_current = adapter.aligned_depth_grid(frame).depth_m
                grid = SimpleNamespace(config=config, camera=config['camera'], time=stamp, current_pose=np.asarray(row['estimated_pose_se2']))
                model = CurrentFrameView.capture(grid, slam, adapter, settings)
                assert model is not None and model.sequence == seq
                models[seq] = model
            model = models[seq]
            commands = query['route']['commands']
            support = None
            if commands:
                support = model.path_support(np.asarray(row['estimated_pose_se2']), [(commands[0], settings['current_frame_horizon']['duration_s'])])
            results.append(dict(case=name, sequence=seq, time_s=row['observation_time_s'], role=query['role'],
                first_command=commands[0] if commands else None, current_tracking_valid=row['tracking']['tracked'],
                minimum_support=support, required_support=settings['minimum_support'],
                passed=bool(row['tracking']['tracked'] and support is not None and support >= settings['minimum_support']),
                assessment=model.last_assessment, current_feature_points=len(model.features), current_depth_points=len(model.cloud),
                original_geometry_complete=query['route']['complete'], original_first_native_lease=query['first_native_lease_and_all_brakes'],
                rgb_sha256=sha(folder / 'rgb' / f'{seq:06d}.png'), depth_sha256=sha(folder / 'depth_f32' / f'{seq:06d}.npy')))
    output = dict(scope='unchanged_current_frame_localization_guard_on_old_causal_route_proposals',
        passed=all(r['passed'] for r in results), queries=results, new_native_runs=0, new_model_calls=0,
        current_horizon_s=.4, future_route_localization_certified=False, GT_input=False,
        source_script_sha256=sha(Path(__file__)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(dict(passed=output['passed'], queries=len(results), minimum_supports=[r['minimum_support'] for r in results])), flush=True)
    if not output['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
