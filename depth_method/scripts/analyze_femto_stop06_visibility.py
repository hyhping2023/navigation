"""Inspect the frozen fine-depth archive for the 31.7 s stop; no new run."""
from pathlib import Path
import json, math, sys
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
CASE = ROOT / 'depth_method/outputs/femto_full36_native_20261029_v1/workarea_random_cold_start_06'
OUT = ROOT / 'depth_method/outputs/femto_docking_goal_audit_20261030_v1'
sys.path[:0] = [str(CASE/'source_snapshot/depth_method'), str(CASE/'source_snapshot/our_method')]
from femto_dev.navigation import NativeAdapter, NativeFrame
from femto_dev.three_stage import measured_box_proof
from rgbdnav.contracts import base_from_optical, pose_matrix, transform
from rgbdnav.planning import wrap


def main():
    c = json.loads((CASE/'derived_config.json').read_text())
    a = NativeAdapter(c)
    records = [json.loads(x) for x in (CASE/'decisions.jsonl').read_text().splitlines()]
    audit = json.loads((OUT/'workarea06_stop_analysis.json').read_text())
    focus = next(x for x in audit['focus'] if x['sequence'] == 317)
    points = np.array(focus['candidates'][-1]['missing_shell']['examples_map_xyz_m'])
    settings = c['development']['three_stage']
    archived = []; previous = None; budget = 0.
    for i, d in enumerate(records[:318]):
        if not d['tracking']['tracked']:
            continue
        pose = np.array(d['estimated_pose_se2'])
        if previous is not None:
            budget += np.linalg.norm(pose[:2]-previous[:2])*.01 + abs(wrap(pose[2]-previous[2]))*.001
        previous = pose
        if not archived or d['observation_time_s']-archived[-1][1] >= .29:
            archived.append((i, d['observation_time_s'], budget, pose))
    now = records[317]['observation_time_s']
    eligible = [r for r in archived if now-r[1] <= settings['static_memory_max_s']
                and budget-r[2] <= settings['static_pose_budget_m']]
    counts = np.zeros(len(points), dtype=int); proving = []
    rgb = np.zeros((720,1280,3), np.uint8)
    for i, stamp, _, pose in eligible:
        depth = np.asarray(Image.open(CASE/'depth_mm'/f'{i:06d}.png'), np.float32)/1000
        depth[depth == 0] = np.nan
        depth = a.aligned_depth_grid(NativeFrame(rgb,depth,stamp,stamp,stamp,i)).depth_m
        camera_from_map = np.linalg.inv(pose_matrix(pose)@base_from_optical(c['camera']))
        good = measured_box_proof(points, camera_from_map, depth, c['camera'], c['mapping'],
                                  c['mapping']['resolution_m']/4, c['mapping']['z_resolution_m']/2)
        counts += good
        if good.any():
            proving.append({'sequence':i, 'time_s':stamp, 'point_indices':np.flatnonzero(good).tolist()})
    optical = transform(points, np.linalg.inv(pose_matrix(np.array(records[317]['estimated_pose_se2']))
                                              @base_from_optical(c['camera'])))
    outside = np.linalg.norm(optical[:,:2],axis=1) > np.maximum(optical[:,2],0)*math.tan(math.radians(60))
    result = dict(scope='31p7s_causal_mm_replay_visibility_of_16_unproven_fine_boxes',
        archive_selection='frozen_controller_0p29s_sampling_age_and_pose_budget_rules',
        eligible_source_sequences=[x[0] for x in eligible], eligible_source_count=len(eligible),
        fine_points=len(points), current_optical_z_range_m=[float(optical[:,2].min()),float(optical[:,2].max())],
        current_points_below_nominal_min_depth=int((optical[:,2]<c['camera']['depth_min_m']).sum()),
        current_points_outside_nominal_circular_fov=int(outside.sum()),
        source_frames_proving_any=proving, proof_counts=counts.tolist(), required_source_frames=2,
        exact_live_float_depth_unavailable=True)
    (OUT/'workarea06_visibility_analysis.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k != 'eligible_source_sequences'}))


if __name__ == '__main__':
    main()
