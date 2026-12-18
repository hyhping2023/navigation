"""Exercise the v38 checkpoint using only archived v37 observations and estimates."""
from dataclasses import replace
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
RELEASE = ROOT / 'depth_method/candidates/rgbd-v4-target-centered-v38/source'
sys.path[:0] = [str(RELEASE/'depth_method'), str(RELEASE/'our_method')]
from probe_sources import Graph, case, detections, frame
from femto_dev.stage2_nav3d import load_nav3d
from rgbd_v4.navigation_core import NavigationPolicy
from rgbd_v4.fridge_continuity import FridgeDepthTrack
from rgbd_v4.approach import measured_gap

read = lambda path: json.loads(path.read_text())
sha = lambda path: sha256(path.read_bytes()).hexdigest()


def main():
    import rgbd_v4.navigation_core as core
    assert Path(core.__file__).is_relative_to(RELEASE)
    wanted = {2220, 2225, *range(2365,2378), 2400}
    with (case/'decisions.jsonl').open() as stream:
        rows = {i:json.loads(line) for i,line in enumerate(stream) if i in wanted}
    profile = RELEASE/'depth_method/config/femto_depth_v4_target_centered_v38.json'
    config = load_nav3d(profile)
    p = NavigationPolicy(config,'fridge')
    tracker = p.target
    assert isinstance(tracker, FridgeDepthTrack)
    graph = Graph()
    p.odometry = tracker.odometry = graph
    p.stage, p.phase, p.leg = 2, 'transit', 2
    p._initialize_goal()
    p.shutdown()
    tracker.view_refresh_allowed_since_s = 221.8
    for seq in (2220,2225):
        graph.read(rows[seq])
        pose = np.asarray(rows[seq]['estimated_pose_se2'])
        assert tracker.update_native(frame(seq), pose, detections(seq)) == (seq==2225)
    surface = tracker.confirmed_surface
    assert len(surface['points']) == 597 and surface['sequence'] == 2225
    old_fix_time = tracker.fix['time_s']
    old_identity_time = tracker.identity_seen_s
    old_point = tracker.source['point'].copy()
    p.transfer_state, p.transfer_observe_since = 'observe', 236.5
    p.transfer_started_s = 236.5
    p.transfer_source = dict(tracker.source, sequence=2225, time_s=222.5)
    proof = []
    for seq in range(2366,2376):
        graph.read(rows[seq])
        pose = np.asarray(rows[seq]['estimated_pose_se2'])
        f = frame(seq)
        if seq % 5 == 1:
            assert not detections(seq-1)
            tracker.update_native(frame(seq-1), pose, [])
        p._front_update_semantics(f, pose)
        live = tracker.live(pose, f.time_s)
        proof.append(dict(sequence=seq, matched_points=tracker.depth_witness.get('associated_points'),
            transfer_state=p.transfer_state, depth_identity=live.get('identity_source_kind'),
            current_front=p.edge.diagnostics(pose,f.time_s)))
        assert tracker.fix['time_s']==old_fix_time and tracker.identity_seen_s==old_identity_time
        np.testing.assert_array_equal(tracker.source['point'],old_point)
    assert proof[0]['transfer_state']=='front'
    completion = next(row for row in proof if row['transfer_state']=='complete')
    minimum_frames = math.ceil(10*p.op['independent_map_interval_s'])
    assert completion['sequence'] >= 2366 + minimum_frames
    assert p.local_edge.last['sequences'][1] - p.local_edge.last['sequences'][0] >= minimum_frames
    front = p.edge.current()
    record_seq, record_s = front['sequence'],front['time_s']
    # The next real same-pose frame supports the retained front. A substituted
    # missing depth array is a negative test only, with the time left intact.
    graph.read(rows[2400])
    pose = np.asarray(rows[2400]['estimated_pose_se2'])
    f = frame(2400)
    assert f.time_s - record_s > p.op['edge_age_s']
    p._front_update_semantics(f, pose)
    assert p.local_edge.ready(f.time_s)
    gap = measured_gap(f, p.adapter,p.config,tracker.live(pose,f.time_s))
    assert gap['valid'] and gap['associated_with_target'] and gap['source_time_s']==f.time_s
    assert not p.local_edge.ready(f.time_s+.1), 'No current evidence for that timestamp'
    blank = replace(f, depth_m=np.full_like(f.depth_m,np.nan))
    p._front_update_semantics(blank,pose)
    assert not p.local_edge.ready(f.time_s)
    assert not tracker.live(pose,f.time_s)['valid']
    assert p.edge.current()['sequence']==record_seq and p.edge.current()['time_s']==record_s
    p.stage,p.phase=3,'entry'
    assert not np.any(p._front_align(blank,pose,True)), 'Missing current evidence must hold'
    assert not p.terminal
    result=dict(passed=True, old_source_sequence=2225, old_source_time_s=old_fix_time,
                completed_checkpoint_sequence=completion['sequence'],
                independent_front_sequences=p.local_edge.last.get('sequences'),
                semantic_time_preserved=tracker.identity_seen_s==old_identity_time,
                current_gap_m=gap['front_gap_m'], gap_source_time_s=gap['source_time_s'],
                stale_and_missing_depth_hold=True, checkpoint_frames=proof,
                reprojection_source='archived real RGB-D and recorded graph only',
                result_input_sha256=sha(case/'result.json'), new_navigation_runs=0, sam_calls=0)
    (OUT/'checkpoint_replay.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='checkpoint_frames'}))


if __name__=='__main__':
    main()
