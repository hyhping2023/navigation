"""Audit laser navigation and optional SAM-gated target depth; truth is posthoc only."""
import argparse
import json
from pathlib import Path

import numpy as np

from r16_tools.diagnostic_folders import resolve, matches
from rgbnav.evaluation import read_json, write_json, sha256, yaw, wrap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', type=Path, required=True)
    parser.add_argument('--allow-partial', action='store_true')
    args = parser.parse_args()
    root = args.evaluation.resolve()
    project = Path(__file__).resolve().parents[2]
    manifest = read_json(root / 'manifest.json')
    ready = read_json(root / 'policy_model_ready.json')
    target_only=bool(manifest['adapter_config'].get('target_depth',{}).get('enabled'))
    assert manifest['adapter_config']['geometry']['backend'] == 'laser_icp'
    ready_ok = (ready['depth_model'] is None
                and ready['rgb_depth_estimation_enabled'] is target_only
                and ready['rgb_used_for_localization'] is False
                and ready['pose_source'] == 'C1_only_local_scan_matching')
    if target_only:
        ready_ok &= (ready.get('rgb_depth_scope')=='SAM_positive_target_only'
            and ready.get('rgb_depth_used_for_occupancy') is False
            and ready.get('target_depth_model',{}).get('weights_sha256')==manifest['adapter_config']['geometry']['depth_weights_sha256'])
    records = []
    for case in manifest['cases']:
        episode = root / 'episodes' / case['id']
        if not (episode / 'complete.json').exists():
            if args.allow_partial:
                continue
            raise RuntimeError('Wait for committed physical trials')
        observations = [json.loads(s) for s in (episode / 'observations.jsonl').read_text().splitlines()]
        folder = resolve(root, case)
        assert matches(folder, observations)
        rows = [json.loads(s) for s in (folder / 'predictions.jsonl').read_text().splitlines()]
        poses, times, violations = [], [], [];source_cameras={};source_images={};target_sources=set()
        for row in rows:
            bad = []
            if row.get('geometry_source') != 'laser_icp':
                bad.append('geometry_not_laser_icp')
            if row.get('rgb_depth_estimation_enabled') is not target_only:
                bad.append('rgb_depth_flag')
            if row.get('oracle_used_for_control') or row.get('sensor_depth_enabled'):
                bad.append('oracle_or_depth_input')
            with np.load(folder / f"frame_{row['frame']:06d}.npz") as data:
                if np.isfinite(data['depth_m']).any():
                    bad.append('finite_dense_depth')
                if np.any(data['rgb_height_occupied']):
                    bad.append('rgb_depth_occupancy')
                if not bool(data['occupancy_from_lidar']):
                    bad.append('occupancy_not_laser')
                if abs(float(data['lidar_time_s']) - row['time_s']) > 1e-8:
                    bad.append('scan_timestamp')
                if target_only and (row.get('rgb_depth_scope')!='SAM_positive_target_only'
                        or row.get('rgb_depth_used_for_occupancy') is not False):bad.append('target_depth_scope')
                depth=row['target_state'].get('target_depth')
                if target_only and depth is not None:
                    import hashlib
                    from PIL import Image
                    from rgbnav.geometry import base_from_camera
                    stamp=depth['source_time_s'];source=next((r for r in rows if r['time_s']==stamp),None)
                    if source is None or not 0.<=row['time_s']-stamp:bad.append('invalid_target_depth_source_time')
                    else:
                        if stamp not in source_cameras:
                            with np.load(folder/f"frame_{source['frame']:06d}.npz") as raw:
                                source_cameras[stamp]=raw['map_from_base']@base_from_camera(manifest['adapter_config']['camera'])
                            rgb=np.asarray(Image.open(episode/'rgb'/f"frame_{source['frame']:06d}.png").convert('RGB'))
                            source_images[stamp]=hashlib.sha256(rgb.tobytes()).hexdigest()
                        if (not np.allclose(data['target_depth_source_camera'],source_cameras[stamp],rtol=0.,atol=1e-8)
                                or depth.get('source_rgb_sha256')!=source_images[stamp]):bad.append('target_depth_capture_pose_or_rgb')
                    mask=data['target_depth_source_mask'];selected=data['target_depth_m'];finite=np.isfinite(selected)
                    if (np.any(finite&~mask) or finite.sum()!=depth['samples']
                            or hashlib.sha256(mask.tobytes()).hexdigest()!=depth['class_mask_sha256']
                            or float(data['target_depth_source_time_s'])!=stamp):bad.append('target_depth_mask_provenance')
                    if depth['sam_score']<manifest['adapter_config']['perception']['threshold']:bad.append('depth_without_positive_class')
                    target_sources.add(stamp)
                pose = data['map_from_base']
                poses.append(np.r_[pose[:2, 3], np.arctan2(pose[1, 0], pose[0, 0])])
                times.append(row['time_s'])
            if bad:
                violations.append(dict(frame=row['frame'], reasons=bad))
        with np.load(episode / 'trajectory.npz') as data:
            truth = data['states'].copy()
        # Initial alignment and truth interpolation happen only in this report.
        # Neither is provided to the running policy or scan matcher.
        poses = np.asarray(poses)
        angle = float(yaw(truth[0, 5:9]))
        cs, sn = np.cos(angle), np.sin(angle)
        estimated_xy = poses[:, :2] @ np.array([[cs, sn], [-sn, cs]]) + truth[0, 2:4]
        actual_xy = np.column_stack([np.interp(times, truth[:, 1], truth[:, k]) for k in (2, 3)])
        position = np.linalg.norm(estimated_xy - actual_xy, axis=1)
        heading = abs(wrap(poses[:, 2] + angle - np.interp(times, truth[:, 1], np.unwrap(yaw(truth[:, 5:9])))))
        records.append(dict(
            case=case['id'], frames=len(rows), tracked_frames=sum(row['tracked'] for row in rows),
            all_dense_depth_nan=True if not violations else None,
            rgb_height_obstacle_layer_empty=True if not violations else None,
            position_error_median_p95_max_final_m=np.r_[np.quantile(position, [.5, .95, 1.]), position[-1]].tolist(),
            heading_error_median_p95_max_final_rad=np.r_[np.quantile(heading, [.5, .95, 1.]), heading[-1]].tolist(),
            geometry_latency_median_p95_max_s=np.quantile([row['geometry_wall_s'] for row in rows], [.5, .95, 1.]).tolist(),
            accepted_target_depth_sources=len(target_sources),
            target_depth_model_calls=rows[-1].get('target_depth_model_calls',0),
            result_sha256=sha256(episode / 'result.json'), violations=violations, passed=not violations))
    changed = [path for path, digest in manifest['evaluation_source_sha256'].items() if sha256(project / path) != digest]
    report = dict(scope=__doc__, phase='completed' if len(records) == len(manifest['cases']) else 'partial',
                  ready_proves_depth_model_disabled=bool(ready_ok and not target_only),
                  ready_proves_laser_only_navigation_geometry=bool(ready_ok),rgb_depth_target_only=target_only,
                  runtime_source_files=len(manifest['evaluation_source_sha256']),
                  changed_runtime_sources=changed, records=records,
                  physical_truth_used_only_by_posthoc_report=True,
                  single_scan_layer_is_not_full_height_clearance=True,
                  passed=ready_ok and not changed and all(row['passed'] for row in records))
    write_json(root / 'laser_runtime_audit.json', report)
    print(json.dumps({k: v for k, v in report.items() if k != 'records'}))
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
