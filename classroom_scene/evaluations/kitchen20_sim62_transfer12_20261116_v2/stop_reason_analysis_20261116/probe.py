"""Offline target-measurement probes on archived RGB-D; no model or navigation."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parent
EVAL = OUT.parent
CASE = EVAL / 'runs/kitchen20_12'
sys.path[:0] = [str(CASE / 'source_snapshot/depth_method'), str(CASE / 'source_snapshot/our_method')]
from femto_dev.navigation import NativeAdapter, NativeFrame
from femto_dev.stage2_slam import compose, inverse, relative
from rgbd_v4.target import TargetTrack
from rgbd_v4.task_region import RegionTrack


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


protected = [EVAL / 'index.html', CASE / 'result.json', CASE / 'decisions.jsonl',
             EVAL / 'v4_task_scores.json', EVAL / 'delivery_receipt.json']
before = {str(path):sha(path) for path in protected}
config = read(CASE / 'derived_config.json')
rows = [json.loads(line) for line in (CASE / 'decisions.jsonl').open()]


class LoggedGraph:
    def update(self, data):
        self.map_from_odom = np.asarray(data['map_from_odom'])
        self.maps = np.asarray(data['keyframe_map_poses']).reshape(-1, 3)
        self.odoms = np.asarray(data['keyframe_odom_poses']).reshape(-1, 3)
        self.anchor_id = max(0, len(self.maps)-1)

    def source_pose(self, anchor, pose):
        return compose(inverse(self.map_from_odom), compose(
            self.maps[anchor], relative(self.odoms[anchor], pose)))


graph = LoggedGraph()
adapter = NativeAdapter(config)


def packet(index):
    rgb = np.asarray(Image.open(CASE / 'rgb' / f'{index:06d}.png').convert('RGB'))
    depth = np.load(CASE / 'depth_f32' / f'{index:06d}.npy')
    stamp = rows[index]['observation_time_s']
    frame = NativeFrame(rgb, depth, stamp, stamp, stamp, index)
    with np.load(CASE / 'inference' / f'{index:06d}.response.npz') as response:
        detections = [dict(mask=mask.copy(), score=float(score))
                      for mask, score in zip(response['masks'], response['scores'])]
        for k, evidence in enumerate(json.loads(str(response['identity_evidence_json'].item()))):
            if evidence is not None:
                detections[k].update(identity_evidence=evidence,
                    identity_part_mask=response['identity_part_masks'][k].copy())
    return frame, detections, np.asarray(rows[index]['estimated_pose_se2'])


graph.update(rows[804]['slam'])
initial = RegionTrack(config, 'sink', adapter, graph)
frame, detections, pose = packet(804)
assert initial.update_native(frame, pose, detections)
assert np.linalg.norm(initial.center()-rows[805]['v4']['target_track']['region_center']) < 1e-12
observations = []
for receipt in sorted((CASE / 'inference').glob('*.receipt.json')):
    item = read(receipt)
    if item['category'] != 'sink' or not item['targets']:
        continue
    with np.load(receipt.with_name(receipt.name.replace('.receipt.json', '.response.npz'))) as response:
        for mask, score in zip(response['masks'], response['scores']):
            y, x = np.nonzero(mask)
            observations.append(dict(sequence=item['sequence'], time_s=item['time_s'],
                score=float(score), pixels=len(x), bounds=[int(x.min()), int(y.min()), int(x.max()), int(y.max())],
                horizontal_complete=bool(x.min()>0 and x.max()<mask.shape[1]-1)))
complete = [item for item in observations if item['horizontal_complete']]
probes = []
for item in complete:
    index = item['sequence']
    graph.update(rows[index]['slam'])
    frame, detections, pose = packet(index)
    fresh = TargetTrack(config, 'sink', adapter, graph)
    assert fresh.update_native(frame, pose, detections)
    measured = fresh.center()
    state = rows[index]['v4']['stage2_orientation']
    initial.view_refresh_allowed_since_s = (None if state is None
        or np.max(np.abs(rows[index]['receiver_applied_vw'])) > .005 else state.get('observe_since_s'))
    accepted = initial.update_native(frame, pose, detections)
    actual = next((r['v4']['target_track']['association'] for r in rows[index:index+10]
                   if r['v4']['target_track']['association'].get('sequence') == index), None)
    probes.append(dict(**item, candidate_xy=measured[:2].tolist(),
        distance_from_first_reference_m=float(np.linalg.norm(measured[:2]-initial.center()[:2])),
        original_tracker_accepted=accepted, association=initial.association_diagnostics.copy(),
        actual_runtime_association=actual,
        current_applied_vw=rows[index]['receiver_applied_vw'],
        observation_state=state,
        raw_rgb=str(CASE / 'rgb' / f'{index:06d}.png')))
assert len(complete) == 16 and not any(item['original_tracker_accepted'] for item in probes)
assert all(not item['actual_runtime_association'].get('accepted') for item in probes)
assert all(sha(path) == before[str(path)] for path in protected)
result = dict(scope='offline measurement and association probes, not a policy fix or future-action replay',
    new_navigation_runs=0, new_model_calls=0, thresholds_changed=False, ground_truth_used=False,
    first_reference=dict(sequence=804, time_s=80.4, bounds=[0,239,159,645],
        horizontal_complete=False, copied_reference_matches_actual_runtime=True),
    sink_positive_masks=len(observations), horizontally_complete_masks=len(complete),
    complete_measurements_accepted=0, complete_view_probes=probes,
    region_updates_in_actual_run=max(r['v4']['target_track']['region_updates'] for r in rows if r['goal_category']=='sink'),
    instance_association_radius_m=config['development']['stage2_navigation']['v4']['instance_association_radius_m'],
    maximum_target_center_step_m=config['development']['stage2_navigation']['v4']['maximum_target_center_step_m'],
    first_edge_reference_locked_s=80.8, final_target_reference_source_s=80.4,
    final_time_s=157.6, final_reference_age_s=77.2,
    first_observation_waypoint_has_full_view_prediction=False,
    no_positive_forward_commands_after_s=122.8,
    original_artifacts_sha256=before, original_artifacts_unchanged=True,
    fixed_policy_navigation_success_not_evaluated=True)
(OUT / 'evidence.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
print(json.dumps(dict(new_navigation_runs=0, new_model_calls=0,
    complete_views=len(complete), complete_views_accepted=0,
    first_reference_is_cropped=True, artifacts_unchanged=True), ensure_ascii=False))
