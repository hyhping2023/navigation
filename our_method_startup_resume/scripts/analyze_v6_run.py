"""Audit map/video updates from committed V6 runs; no perception is rerun."""
import argparse
from pathlib import Path
import json
import numpy as np
import imageio_ffmpeg
from rgbnav.evaluation import read_json, write_json, summarize
from rgbnav.online_map import OnlineMap
from rgbnav.curvature_map import ArcChecker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', type=Path, required=True)
    args = parser.parse_args()
    root = args.evaluation.resolve()
    manifest, summary = read_json(root/'manifest.json'), summarize(root)
    records = []
    results = {r['id']: r for r in summary['results']}
    for number, case in enumerate(manifest['cases'], 1):
        if case['id'] not in results:
            continue
        result = results[case['id']]
        folder = root/'episodes'/case['id']
        diagnostics = root/'policy_outputs'/f"episode_{number:03d}_{result['target_category']}"
        rows = [json.loads(s) for s in (diagnostics/'predictions.jsonl').read_text().splitlines()]
        frames = [row['mapping_state'].get('map_revision', 0) for row in rows]
        semantics = [row['mapping_state'].get('semantic_updates', 0) for row in rows]
        latencies = [row['latency_wall_s'] for row in rows]
        receipt = read_json(folder/'dashboard_receipt.json')
        observations = [json.loads(s) for s in (folder/'observations.jsonl').read_text().splitlines()]
        media = []
        for path in [folder/'v6_dashboard.mp4']+[folder/f'{name}_live.mp4' for name in ('depth','occupancy','semantic','trajectory')]:
            frame_count, seconds = imageio_ffmpeg.count_frames_and_secs(str(path))
            reader = imageio_ffmpeg.read_frames(str(path))
            metadata = next(reader)
            reader.close()
            expected_size = (1280, 528) if path.name == 'v6_dashboard.mp4' else (320, 240)
            media.append(dict(file=path.name, frames=frame_count, duration_s=seconds,
                size=metadata['size'], passed=frame_count == len(observations) and
                    abs(seconds-len(observations)/manifest['protocol']['policy_hz']) < .03 and
                    tuple(metadata['size']) == expected_size))
        latest = rows[-1]
        with np.load(diagnostics/f"frame_{latest['frame']:06d}.npz") as snapshot:
            if manifest['adapter_config'].get('lidar',{}).get('enabled'):
                from rgbnav.lidar_map import LidarMap
                grid=LidarMap(manifest['adapter_config'])
            else:grid = OnlineMap(manifest['adapter_config'])
            for name in grid.FIELDS:
                setattr(grid, name, snapshot[name].copy() if name in snapshot else np.zeros(snapshot['known'].shape,np.float32))
            grid.origin = snapshot['origin'].copy()
            grid.time = latest['time_s']
            grid.uncertainty_m = float(snapshot['pose_uncertainty_m'])
            if manifest['adapter_config'].get('ray_refinement',{}).get('enabled'):
                from replay_ray_refinement import RayReplay
                grid.ray_refinement=RayReplay(diagnostics,rows,manifest['adapter_config']).context(latest,snapshot)
            transform = snapshot['map_from_base']
            pose = np.r_[transform[:2,3], np.arctan2(transform[1,0],transform[0,0])]
            checker = ArcChecker(grid)
            feasible_pose, pose_reason, risk = checker.pose(pose[:2],pose[2])
            probes = []
            for velocity in [[-.12,0.], [0.,-.7], [0.,.7], [.2,0.]]:
                valid = checker.controls(pose,np.array([velocity]),.25)
                probes.append(dict(command_vw=velocity,feasible=valid,reason=checker.last_reason))
        records.append(dict(case=case['id'], category=result['target_category'],
            outcome=result['outcome'], duration_sim_s=result['duration_sim_s'],
            position_error_m=result['position_error_m'], heading_error_rad=result['heading_error_rad'],
            contacts=len(result['obstacle_contacts']), overlaps=len(result['obstacle_overlap_paths']),
            online_frames=len(rows), map_updates=max(frames), semantic_updates=max(semantics),
            occupancy_corrections_total=latest['mapping_state'].get('occupancy_corrections_total',0),
            corrected_cell_count_is_event_count_not_unique_cells=True,
            map_revisions_monotonic=bool(np.all(np.diff(frames) >= 0)),
            semantic_revisions_monotonic=bool(np.all(np.diff(semantics) >= 0)),
            tracked_frames=sum(row['tracked'] for row in rows),
            depth_and_semantic_updates_present=max(frames)>1 and max(semantics)>1,
            policy_wall_p50_s=float(np.quantile(latencies,.5)),
            policy_wall_p95_s=float(np.quantile(latencies,.95)),
            final_reason=latest['reason'], final_front_errors=latest['controller_state'].get('front_errors'),
            final_pose_feasible_on_recorded_map=feasible_pose, final_pose_check_reason=pose_reason,
            final_short_motion_probes=probes,
            probe_scope='Only short motions on the recorded laser map; not proof of physical safety' if manifest['adapter_config'].get('lidar',{}).get('enabled') else 'Only short checked motions on the recorded RGB map; not proof that a complete physical route exists',
            causal_source_alignment=receipt['causal_source_alignment'], videos=media,
            video_validation_passed=all(item['passed'] for item in media)))
    report = dict(revision=manifest['adapter_config']['method_revision'], records=records,
        passed=len(records)==len(manifest['cases']) and all(r['video_validation_passed'] and
            r['causal_source_alignment'] and r['map_revisions_monotonic'] and r['semantic_revisions_monotonic']
            and r['depth_and_semantic_updates_present'] for r in records),
        strict_successes=sum(r['outcome']=='success' for r in records),
        scope=f"{len(manifest['cases'])}/{manifest['source_split_cases']} frozen {manifest['split']} initializations. Update/video checks do not imply navigation success.",
        rendering=manifest.get('rendering'),
        inference_outputs_recomputed=False, truth_used_only_for_posthoc_evaluation=True)
    write_json(root/'v6_analysis.json', report)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
