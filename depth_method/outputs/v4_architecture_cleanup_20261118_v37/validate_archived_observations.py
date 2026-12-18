"""Read-only numerical/reconstruction comparison, never new action outcomes."""
import copy
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

O = Path(__file__).resolve().parent
R = O.parents[2]
C = R / 'depth_method/candidates/rgbd-v4-target-centered-v37'
sys.path[:0] = [str(C/'source/depth_method'), str(C/'source/our_method')]
from femto_dev.navigation import NativeFrame
from femto_dev.stage2_slam import compose, inverse, relative
from rgbd_v4.navigation_core import NavigationPolicy
from rgbd_v4.navigation_diagnostics import compact_packet, expand_packet
from rgbd_v4.target import base_points

case = R/'classroom_scene/evaluations/kitchen20_sim62_transfer12_v36_20261118_v1/runs/kitchen20_12'
read = lambda p: json.loads(p.read_text())
rows = list(map(json.loads, (case/'decisions.jsonl').open()))
by = {r['observation_sequence']: r for r in rows}
cfg = read(case/'derived_config.json')
nav = cfg['development']['stage2_navigation']
nav['revision'] = nav['implementation_revision'] = nav['v4']['revision'] = 'rgbd-v4-target-centered-dev-v37'


class Graph:
    correction_revision = 0
    def update(self, row):
        g = row['slam']
        self.maps = np.asarray(g['keyframe_map_poses']).reshape(-1, 3)
        self.odoms = np.asarray(g['keyframe_odom_poses']).reshape(-1, 3)
        self.map_from_odom = np.asarray(g['map_from_odom'])
        self.anchor_id = len(self.maps)-1
        self.correction_revision = g['correction_revision']
    def source_pose(self, anchor, pose):
        return compose(inverse(self.map_from_odom),
                       compose(self.maps[anchor], relative(self.odoms[anchor], pose)))


def frame(seq):
    time_s = by[seq]['observation_time_s']
    return NativeFrame(np.array(Image.open(case/'rgb'/f'{seq:06d}.png').convert('RGB')),
                       np.load(case/'depth_f32'/f'{seq:06d}.npy'), time_s, time_s, time_s, seq)


def main():
    p = NavigationPolicy(cfg, 'sink')
    graph = Graph()
    graph.update(by[767])
    p.odometry = p.target.odometry = graph
    t = p.target
    old = by[767]
    fix = copy.deepcopy(old['measured_target'])
    seq = fix['sequence']
    src = by[seq]
    anchor = len(src['slam']['keyframe_map_poses'])-1
    source = dict(anchor=anchor, pose=np.asarray(src['estimated_pose_se2']),
                  point=np.asarray(fix['source_point_base']))
    t.source, t.fix = source, fix
    t.region = dict(copy.deepcopy(source), sequence=seq, time_s=fix['time_s'], radius_m=p.op['region_radius_m'])
    # The persistent coarse region is a separately logged measured reference.
    center = np.asarray(old['v4']['task_region']['region_center'])
    t.region['point'] = base_points(center[None, :], graph.source_pose(anchor, source['pose']))[0]
    t.complete_anchor = True
    t.view_refresh_allowed_since_s = 76.5
    seen = []
    for seq in (768, 773):
        graph.update(by[seq])
        with np.load(case/'inference'/f'{seq:06d}.response.npz') as data:
            detections = [dict(mask=mask, score=float(score)) for mask, score in zip(data['masks'], data['scores'])]
        pose = np.asarray(by[seq]['estimated_pose_se2'])
        committed = t.update_native(frame(seq), pose, detections, anchor=graph.anchor_id, source_pose=pose)
        seen.append(dict(sequence=seq, committed=committed))
        print(json.dumps(dict(sequence=seq,association=t.association_diagnostics,
                              metric=t.identity_measurement,pose=pose.tolist()),ensure_ascii=False),flush=True)
    assert seen == [dict(sequence=768, committed=False), dict(sequence=773, committed=True)], seen
    graph.update(by[774])
    p.stage, p.phase = 2, 'transit'
    p.transfer_state, p.transfer_observe_since = 'observe', 76.5
    p._update_transfer_observation(frame(774), np.asarray(by[774]['estimated_pose_se2']), True)
    assert t.reference_mode == 'front_extent' and p.transfer_state == 'complete'
    original = by[774]['v4']['target_track']['front_reference']
    error = float(np.max(np.abs(t.reference['point']-original['point_base'])))
    assert error < 1e-12
    proofs = []
    for row in rows:
        live = row['v4'].get('live_target', {})
        if not live.get('valid') or live.get('identity_source_kind') != 'current_registered_depth_on_original_basin_surface':
            continue
        w = live['current_depth_continuity']
        graph.update(row)
        t.identity_sequence = w['semantic_source_sequence']
        t.identity_seen_s = by[t.identity_sequence]['observation_time_s']
        current = t.live_with_depth(frame(row['observation_sequence']), np.asarray(row['estimated_pose_se2']))
        assert current['valid'] and current['identity_source_sequence'] == row['observation_sequence']
        assert current['identity_source_kind'] == 'current_registered_depth_on_original_basin_surface'
        assert current['source_sequence'] == 773 and current['source_time_s'] == 77.3
        actual = current['current_depth_continuity']['matched_depth_points']
        assert actual == w['matched_depth_points'], (row['observation_sequence'], actual, w['matched_depth_points'])
        proofs.append(dict(sequence=row['observation_sequence'], matched_depth_points=actual))
    assert len(proofs) == 28
    before, after = 0, 0
    dump = lambda j: json.dumps(j, sort_keys=True, separators=(',', ':'), allow_nan=True)
    for row in rows:
        compact = compact_packet(row)
        expanded = expand_packet(json.loads(json.dumps(compact)))
        assert dump(expanded) == dump(row)
        before += len(json.dumps(row).encode())
        after += len(json.dumps(compact).encode())
    p.shutdown()
    result = dict(passed=True, scope='Archived v36 observations and poses only; no new actions or navigation',
                  stopped_pair=seen, measured_reference_max_error_m=error,
                  depth_witnesses=proofs, all_28_original_depth_counts_identical=True,
                  diagnostic_frames_losslessly_reconstructed=len(rows), expanded_json_bytes=before,
                  compact_json_bytes=after, diagnostic_reduction_fraction=1-after/before,
                  old_case_result_sha256=hashlib.sha256((case/'result.json').read_bytes()).hexdigest(),
                  navigation_runs=0, model_calls=0, old_artifacts_modified=False)
    (O/'archived_observation_validation.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k != 'depth_witnesses'}))


if __name__ == '__main__':
    main()
