"""Read-only map/ray ablation before any new physical execution."""
import argparse
import json
from pathlib import Path
import numpy as np
from rgbnav.slam_handoff import pack_archive, restore_grid, footprint_diagnosis, HandoffSafety, pose_vector
from rgbnav.terminal_refinement import StationScan, StationSafety
from rgbnav.evaluation import sha256

ROOT = Path(__file__).resolve().parents[1]


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    original = ROOT/'outputs/test_v76_r16_three_stage_10_20261024'
    previous = ROOT/'outputs/relative_pose_servo_mpc_20261026_v1'
    config = json.loads((previous/'config.json').read_text())
    manifest = json.loads((previous/'manifest.json').read_text())
    findings = []
    for index, folder in enumerate(['episode_002_toaster', 'episode_003_sink', 'episode_004_microwave']):
        source = original/'policy_outputs'/folder
        arrays = pack_archive(source)
        archive = output/f'handoff_{index}.npz'
        np.savez_compressed(archive, **arrays)
        ref = np.load(previous/f'eval_{index}/station_reference/scans.npz')['ranges_m'][0]
        scan = np.load(previous/f'eval_{index}/scan_servo/lidar/frame_000000.npz')['ranges_m']
        registration = StationScan(config, ref)
        station_pose, info = registration.estimate(scan)
        legacy = StationSafety(config, registration, ref)
        legacy.update(scan, station_pose, 0.)
        grid = restore_grid(config, arrays)
        map_pose = pose_vector(arrays['handoff_map_from_base'])
        full = footprint_diagnosis(grid, map_pose)
        grid.ray_refinement.current = None
        grid.ray_refinement.history = []
        without_rays = footprint_diagnosis(grid, map_pose)
        restored = HandoffSafety(config, arrays)
        points = registration.geometry(scan, station_pose, 0.).lidar_points
        restored.update(points, station_pose, 0., info)
        after_live = restored.diagnosis(station_pose)
        findings.append(dict(case_id=manifest['cases'][index]['id'],
            source=str(source), source_handoff_sha256=sha256(archive),
            legacy_reference_map=footprint_diagnosis(legacy.grid, station_pose),
            restored_grid_without_raw_history=without_rays,
            restored_grid_with_raw_history=full, restored_after_first_live_scan=after_live,
            station_goal_admissible=bool(restored.checker().batch_poses([[0., 0., 0.]])[0]),
            map_from_station=restored.map_from_station.tolist(),
            simulator_world_pose_used=False, map_cells_modified_for_diagnosis=False,
            source_time_s=float(arrays['handoff_map_time_s'])))
    (output/'diagnosis.json').write_text(json.dumps(dict(cases=findings,
        scope='offline controller-array ablation; no new physics',
        interpretation='An occupied raster cell can be rejected only by the unchanged current-plus-independent raw-sector query; occupancy and margin stay unchanged'),
        ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(findings, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output.resolve())
