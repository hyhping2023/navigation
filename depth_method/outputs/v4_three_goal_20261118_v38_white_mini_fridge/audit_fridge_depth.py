"""Recompute the actual fridge depth witnesses from captured frames and SLAM poses."""
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
CASE = ROOT/'classroom_scene/evaluations/kitchen20_sim62_transfer12_fridge_v38_white_mini_fridge_20261118_v1/runs/kitchen20_12'
sys.path[:0] = [str(CASE/'source_snapshot/depth_method'), str(CASE/'source_snapshot/our_method')]
from femto_dev.navigation import NativeAdapter, NativeFrame, depth_surface_samples
from femto_dev.stage2_slam import compose, inverse, relative
from rgbd_v4.associated_surface import SurfaceMeasurement
from rgbd_v4.navigation_diagnostics import read_decisions
from rgbd_v4.target import base_points, world_points
from rgbdnav.contracts import base_from_optical

read = lambda p: json.loads(p.read_text())


class Graph:
    def set_row(self, row):
        value = row['slam']
        self.maps = np.asarray(value['keyframe_map_poses']).reshape(-1,3)
        self.odoms = np.asarray(value['keyframe_odom_poses']).reshape(-1,3)
        self.frame = np.asarray(value['map_from_odom'])
        self.anchor_id = len(self.maps)-1

    def source_pose(self, anchor, pose):
        return compose(inverse(self.frame), compose(self.maps[anchor], relative(self.odoms[anchor], pose)))


def frame(sequence, row):
    stamp = row['observation_time_s']
    rgb = np.asarray(Image.open(CASE/'rgb'/f'{sequence:06d}.png').convert('RGB'))
    depth = np.load(CASE/'depth_f32'/f'{sequence:06d}.npy')
    return NativeFrame(rgb, depth, stamp, stamp, stamp, sequence)


def recover_surface(index, rows, adapter, config, graph):
    source_row = rows[index]
    selected_fix = next(row['measured_target'] for row in rows[index:]
        if row.get('measured_target',{}).get('sequence') == index and row['goal_category']=='fridge')
    graph.set_row(source_row)
    pose = np.asarray(source_row['estimated_pose_se2'])
    f = frame(index, source_row)
    matches = []
    with np.load(CASE/'inference'/f'{index:06d}.response.npz') as response:
        for mask, score in zip(response['masks'], response['scores']):
            m = SurfaceMeasurement(config, 'fridge', adapter, graph)
            if m.update_native(f, pose, [dict(mask=mask, score=float(score))]):
                if np.allclose(m.fix['source_point_base'], selected_fix['source_point_base'], atol=1e-8, rtol=0):
                    matches.append(m.surface_source)
    assert len(matches) == 1, (index, len(matches))
    return matches[0]


def main():
    config = read(CASE/'derived_config.json')
    op = config['development']['stage2_navigation']['operable']
    tol = op['region_update_limit_m']
    adapter = NativeAdapter(config)
    extrinsic = base_from_optical(config['camera'])
    graph = Graph()
    rows = list(read_decisions(CASE/'decisions.jsonl'))
    sources, witnesses = {}, []
    for row in rows:
        if row['goal_category'] != 'fridge':
            continue
        target = row['v4']['target_track']
        w = target.get('current_fridge_depth_identity', {})
        seq = row['observation_sequence']
        if not (w.get('valid') and w['current_sequence'] == seq):
            continue
        geometry = w['geometry_source_sequence']
        assert geometry < seq and rows[geometry]['goal_category']=='fridge'
        assert w['geometry_source_time_s']==rows[geometry]['observation_time_s']
        assert w['capture_time_s']==w['current_time_s']==row['observation_time_s']
        assert w['maximum_3d_distance_m']==tol and w['minimum_front_points']==40
        assert not (w['semantic_time_restamped'] or w['geometry_timestamp_restamped'] or w['free_space_authority'])
        if geometry not in sources:
            sources[geometry] = recover_surface(geometry, rows, adapter, config, graph)
        source = sources[geometry]
        graph.set_row(row)
        pose = np.asarray(row['estimated_pose_se2'])
        seeds = base_points(world_points(source['points'],graph.source_pose(source['anchor'],source['pose'])),pose)
        depth = adapter.project(frame(seq,row))[0]
        surface,_ = depth_surface_samples(depth,config['camera'],extrinsic,stride=1)
        distance = cKDTree(seeds).query(surface,distance_upper_bound=tol)[0]
        matched = surface[np.isfinite(distance)]
        assert len(seeds)==w['source_points']
        assert len(matched)==w['associated_points'] and len(matched)>=40,(seq,len(matched),w)
        edge = row['v4']['workarea_edge']
        if row['v4']['local_surface_edge'].get('ready') and target.get('depth_reuse_active'):
            point = base_points(np.array([[*edge['point'],0.]]),pose)[0,:2]
            normal = np.array([-np.cos(edge['yaw']-pose[2]),-np.sin(edge['yaw']-pose[2])])
            delta = matched[:,:2] - point
            good = abs(delta @ normal) <= op['edge_max_residual_m']
            assert int(good.sum())>=40
            bounds = np.quantile(delta[good]@np.array([-normal[1],normal[0]]),[.03,.97])
            assert float(bounds[1]-bounds[0])>=op['edge_min_span_m']
        witnesses.append(dict(sequence=seq,geometry_sequence=geometry,matched_points=len(matched),
                              depth_control=bool(target['depth_reuse_active'])))
    actual = read(CASE/'actual_runtime_validation.json')
    events = [event for event in actual['transfer_events'] if event['event']=='confirmed_fridge_surface_reused']
    active = [w for w in witnesses if w['depth_control']]
    assert not events or active
    receipt = dict(passed=True, witness_count=len(witnesses), active_witness_count=len(active),
        first_reuse=events[0] if events else None, witnesses=witnesses,
        rule='Current registered depth on the original confirmed fridge surface. Graph poses and original semantic mask only.',
        GT_or_future_frames_used=False)
    (OUT/'fridge_depth_validation.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({k:v for k,v in receipt.items() if k!='witnesses'},ensure_ascii=False))


if __name__=='__main__':
    main()
