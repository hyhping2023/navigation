"""Post-hoc range diagnosis from existing files; never supplies truth to policy."""
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np

OUT = Path(__file__).resolve().parent
RUN = OUT.parent
ROOT = RUN.parents[2]
CASE = RUN / 'runs/kitchen20_12'
sys.path[:0] = [str(CASE / 'source_snapshot/depth_method'),
               str(CASE / 'source_snapshot/our_method')]
from femto_dev.navigation import NativeAdapter
from rgbd_v4.task_region import workarea_mask
from rgbdnav.contracts import transform


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    inputs = [CASE / 'derived_config.json', CASE / 'camera_states_eval_only.jsonl',
              CASE / 'result.json', CASE / 'decisions.jsonl', RUN / 'index.html',
              RUN / 'stop_analysis.json', ROOT / 'classroom_scene/current_evaluation.json',
              ROOT / 'classroom_scene/maps/scanned_kitchen_v1/layout.json',
              ROOT / 'classroom_scene/tasks/scanned_kitchen_blackboard_v2/cases20.json',
              CASE / 'source_snapshot/depth_method/femto_dev/navigation.py',
              CASE / 'source_snapshot/depth_method/scripts/run_femto_nav3d_native.py']
    before = {str(p.relative_to(ROOT)): sha(p) for p in inputs}
    config = read(CASE / 'derived_config.json')
    adapter = NativeAdapter(config)
    # The same-center camera proxy permits pixel-direction projection without
    # inventing a range for invalid pixels. The unit vector is not a depth input.
    assert np.linalg.norm(adapter.rgb_from_depth[:3, 3]) < 1e-10
    layout = read(ROOT / 'classroom_scene/maps/scanned_kitchen_v1/layout.json')
    board = next(x for x in layout['objects'] if x['id'] == 'CuttingBoard')
    corners = np.array(list(itertools.product(*zip(board['minimum_m'], board['maximum_m']))))
    center = np.array(board['center_m'])
    # Existing task's rigid room-to-evaluation transform, post-hoc only.
    corners[:, :2] = [3.17, 6.25] - corners[:, :2]
    center[:2] = [3.17, 6.25] - center[:2]
    states = {r['sequence']: r for r in map(json.loads, (CASE / 'camera_states_eval_only.jsonl').open())}
    k = np.array(config['camera']['K'])
    v, u = np.indices((config['camera']['height'], config['camera']['width']))
    rays = np.stack(((u + .5 - k[0, 2]) / k[0, 0],
                     (v + .5 - k[1, 2]) / k[1, 1], np.ones_like(u)), axis=-1).reshape(-1, 3)
    rgb_rays = transform(rays, adapter.rgb_from_depth)
    uv = rgb_rays[:, :2] / rgb_rays[:, 2, None] * np.diag(adapter.kr)[:2] + adapter.kr[:2, 2] - .5
    w, h = config['development']['rgb']['width'], config['development']['rgb']['height']
    inside = ((rgb_rays[:, 2] > 0) & (uv[:, 0] >= 1) & (uv[:, 0] < w - 2)
              & (uv[:, 1] >= 1) & (uv[:, 1] < h - 2) & adapter.circle.ravel())
    ids = np.flatnonzero(inside)
    pixels = np.rint(uv[inside]).astype(int)
    results = []
    for sample in read(RUN / 'stop_analysis.json')['evidence']:
        if not any(d['complete_view'] for d in sample['detections']):
            continue
        seq = sample['sequence']
        m = np.array(states[seq]['cameras']['Depth']['matrix'])
        local_corners = np.column_stack((corners, np.ones(8))) @ np.linalg.inv(m)
        z = -local_corners[:, 2]  # USD camera looks along -Z; sensor depth is +Z.
        depth_path = CASE / 'depth_f32' / f'{seq:06d}.npy'
        assert sha(depth_path) == sample['source_depth_sha256']
        depth = np.load(depth_path)
        responses = list((CASE / 'inference').glob(f'*{seq:06d}*.response.npz'))
        assert len(responses) == 1
        mask_counts = []
        with np.load(responses[0]) as response:
            assert len(response['masks']) == len(sample['detections'])
            for mask, detection in zip(response['masks'], sample['detections']):
                if not detection['complete_view']:
                    continue
                workarea = workarea_mask(mask, 'board')
                selected = ids[workarea[pixels[:, 1], pixels[:, 0]]]
                values = depth.ravel()[selected]
                mask_counts.append(dict(depth_pixel_directions_in_mask=len(selected),
                                        finite_saved_depth=int(np.isfinite(values).sum())))
        rgb_inverse = np.linalg.inv(np.array(states[seq]['cameras']['RGB']['matrix']))
        q = np.r_[center, 1] @ rgb_inverse
        center_uv = [adapter.kr[0, 0] * q[0] / -q[2] + adapter.kr[0, 2] - .5,
                     adapter.kr[1, 1] * -q[1] / -q[2] + adapter.kr[1, 2] - .5]
        results.append(dict(sequence=seq, time_s=sample['time_s'],
                            optical_z_enclosing_box_min_m=float(z.min()),
                            optical_z_enclosing_box_max_m=float(z.max()),
                            target_center_euclidean_distance_m=float(np.linalg.norm(center - m[3, :3])),
                            entire_target_beyond_limit=bool(z.min() > config['camera']['depth_max_m']),
                            target_center_projected_rgb_px=center_uv, masks=mask_counts,
                            semantic_response_sha256=sha(responses[0]),
                            saved_depth_sha256=sample['source_depth_sha256']))
    assert results
    masks = [m for r in results for m in r['masks']]
    after = {str(p.relative_to(ROOT)): sha(p) for p in inputs}
    summary = dict(complete_observations=len(results),
                   entire_target_beyond_limit=sum(r['entire_target_beyond_limit'] for r in results),
                   optical_z_enclosing_box_global_min_m=min(r['optical_z_enclosing_box_min_m'] for r in results),
                   center_distance_min_m=min(r['target_center_euclidean_distance_m'] for r in results),
                   center_distance_max_m=max(r['target_center_euclidean_distance_m'] for r in results),
                   depth_pixel_directions_in_mask_min=min(m['depth_pixel_directions_in_mask'] for m in masks),
                   depth_pixel_directions_in_mask_max=max(m['depth_pixel_directions_in_mask'] for m in masks),
                   observations_with_finite_saved_depth=sum(m['finite_saved_depth'] > 0 for m in masks),
                   inputs_unchanged=before == after)
    evidence = dict(scope='Offline saved-frame range diagnosis; scene truth for analysis only, never policy input.',
                    new_navigation_runs=0, new_model_calls=0,
                    configured_optical_axis_depth_range_m=[config['camera']['depth_min_m'], config['camera']['depth_max_m']],
                    limitations=['Saved depth is already range-filtered; per-frame pre-filter renderer responses were not retained.',
                                 'Out-of-range geometry is established from the original enclosing box and saved camera matrices.',
                                 'This does not validate a changed controller or a different physical sensor mode.'],
                    summary=summary, samples=results, input_sha256=before, script_sha256=sha(Path(__file__)))
    assert summary['inputs_unchanged']
    (OUT / 'evidence.json').write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
