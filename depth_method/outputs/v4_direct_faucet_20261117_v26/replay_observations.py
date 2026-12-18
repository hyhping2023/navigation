"""Same archived images/poses through the actual target polling entry, no actions."""
import copy
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
CANDIDATE = ROOT / 'depth_method/candidates/rgbd-v4-target-centered-v26'
RUN = ROOT / 'classroom_scene/evaluations/kitchen20_sim62_transfer12_v25_20261117_v1'
CASE = RUN / 'runs/kitchen20_12'
sys.path[:0] = [str(CANDIDATE / 'source/depth_method'), str(CANDIDATE / 'source/our_method')]
from femto_dev.navigation import NativeAdapter, NativeFrame
from femto_dev.stage2_slam import compose, inverse, relative
from rgbd_v4.workarea_view import WorkareaViewTrack
from rgbd_v4.policy import TargetCenteredPolicy

read = lambda path: json.loads(path.read_text())
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()


class Graph:
    def update(self, row):
        slam = row['slam']
        self.map_from_odom = np.array(slam['map_from_odom'])
        self.maps = np.array(slam['keyframe_map_poses']).reshape(-1, 3)
        self.odoms = np.array(slam['keyframe_odom_poses']).reshape(-1, 3)
        self.anchor_id = max(0, len(self.maps) - 1)

    def source_pose(self, anchor, pose):
        return compose(inverse(self.map_from_odom), compose(self.maps[anchor], relative(self.odoms[anchor], pose)))


profile = read(CANDIDATE / 'source/depth_method/config/femto_depth_v4_target_centered_v26.json')
config = read(CASE / 'derived_config.json')
nav = config['development']['stage2_navigation']
nav.update(revision=profile['revision'], v4=copy.deepcopy(profile['v4']),
           semantic_experiment=copy.deepcopy(profile['semantic_experiment']))
nav['depth_v2'].pop('staged_approach')
graph = Graph()
tracks = {}
windows = {}
records = []
inputs = {str((CASE / name).relative_to(ROOT)): sha(CASE / name)
          for name in ('derived_config.json', 'decisions.jsonl')}
old_rejections = {item['sequence'] for item in read(RUN / 'faucet_measurement_analysis.json')['samples']
                  if item['time_s'] >= 98. and item['reason'] == 'height_gate_rejects_metric_faucet'}

for line in (CASE / 'decisions.jsonl').open():
    row = json.loads(line)
    graph.update(row)
    leg = row['leg']
    sequence = row['observation_sequence']
    stamp = row['observation_time_s']
    category = row['goal_category']
    pose = np.array(row['estimated_pose_se2'])
    stopped = max(abs(np.array(row['receiver_applied_vw']))) <= .005
    windows[leg] = (stamp if windows.get(leg) is None else windows[leg]) if stopped else None
    response = CASE / 'inference' / f'{sequence:06d}.response.npz'
    if not response.exists():
        continue
    if leg not in tracks:
        tracks[leg] = WorkareaViewTrack(config, category, NativeAdapter(config), graph)
    track = tracks[leg]
    rgb_path = CASE / 'rgb' / f'{sequence:06d}.png'
    depth_path = CASE / 'depth_f32' / f'{sequence:06d}.npy'
    for path in (response, rgb_path, depth_path):
        inputs[str(path.relative_to(ROOT))] = sha(path)
    frame = NativeFrame(np.asarray(Image.open(rgb_path).convert('RGB')), np.load(depth_path),
                        stamp, stamp, stamp, sequence)
    with np.load(response) as data:
        if category == 'sink':
            # This is an explicit offline substitution of the actual independent
            # same-image faucet masks into the ordinary detection field. No new
            # model call, fabricated mask, body mask or identity pairing is used.
            detections = [dict(mask=mask.copy(), score=float(score)) for mask, score in
                          zip(data['identity_landmark_masks'], data['identity_landmark_scores'])]
        else:
            detections = [dict(mask=mask.copy(), score=float(score)) for mask, score in
                          zip(data['masks'], data['scores'])]
    track.view_refresh_allowed_since_s = windows[leg]
    before = None if track.fix is None else track.fix['sequence']
    source = SimpleNamespace(frame=frame, task_epoch=leg, category=category,
                             anchor=graph.anchor_id, odom_pose=tuple(pose))
    result = dict(source=source, detections=detections, relevance_scores={})
    owner = SimpleNamespace(semantic_worker=SimpleNamespace(poll=lambda: [result]), v3=nav['v3'],
        atlas=SimpleNamespace(observe=lambda *a: None, coverage=lambda *a: []),
        epoch=leg, category=category, target=track, bearing_guide=SimpleNamespace(observe=lambda *a: None),
        odometry=graph, semantic_records=[], semantic_last_submission=stamp)
    TargetCenteredPolicy.update_semantics(owner, frame, pose)
    current = track.latest_observation
    records.append(dict(leg=leg, category=category, sequence=sequence, time_s=stamp,
        detections=len(detections), original_motion_stopped=bool(stopped),
        current_metric_ready=bool(current is not None and current['sequence'] == sequence and current.get('metric_ready')),
        current_complete=bool(current is not None and current['sequence'] == sequence and current['complete_view']),
        committed=track.fix is not None and track.fix['sequence'] != before,
        reason=track.association_diagnostics.get('reason'),
        source_sequence=None if track.fix is None else track.fix['sequence'],
        center_world=None if track.fix is None else track.latest_center().tolist(),
        association=copy.deepcopy(track.association_diagnostics)))

sink = [r for r in records if r['category'] == 'sink']
formerly_rejected = [r for r in sink if r['sequence'] in old_rejections]
commits = [r for r in sink if r['committed']]
(OUT / 'replay_diagnostic.json').write_text(json.dumps(dict(sink_observations=sink,
    formerly_height_rejected=formerly_rejected), ensure_ascii=False, indent=2) + '\n')
assert len(formerly_rejected) == 17
assert commits
assert not hasattr(tracks[1], 'faucet_calibration')
report = dict(passed=True, scope='Actual polling-entry target component replay only; original poses and stopped windows. Later old images are not results of candidate commands.',
    source_run=str(RUN.relative_to(ROOT)), source_manifest_sha256=sha(CANDIDATE / 'source_sha256.json'),
    observations=len(records), sink_observations=len(sink), sink_stopped_commits=len(commits),
    first_sink_commit=None if not commits else {k: commits[0][k] for k in ('sequence', 'time_s', 'association')},
    formerly_height_rejected_observations=len(formerly_rejected),
    formerly_height_rejected_now_metric_ready=sum(r['current_metric_ready'] for r in formerly_rejected),
    faucet_masks_source='Archived independent faucet channel, explicitly placed in ordinary detections for offline replay; no basin masks supplied.',
    new_prompt_model_inference_executed=False, navigation_runs=0, model_calls=0,
    closed_loop_success_claimed=False, controller_or_map_actions_executed=False,
    all_observations=records)
(OUT / 'observation_replay.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
(OUT / 'replay_input_sha256.json').write_text(json.dumps(inputs, indent=2) + '\n')
print(json.dumps({k: v for k, v in report.items() if k != 'all_observations'}, ensure_ascii=False))
