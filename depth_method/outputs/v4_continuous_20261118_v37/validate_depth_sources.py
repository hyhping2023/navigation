"""Rebuild actual v37 depth witnesses from the committed RGB-D source and causal poses."""
import json

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree


def validate_depth_sources(case, config, rows):
    from femto_dev.navigation import NativeAdapter, NativeFrame
    from femto_dev.stage2_slam import compose, inverse, relative
    from rgbd_v4.basin_front_track import front_extent_center
    from rgbd_v4.basin_plane import fit_basin_orientation
    from rgbd_v4.target import base_points, mask_bounds, world_points
    from rgbdnav.contracts import base_from_optical, transform

    settings = config['development']['stage2_navigation']
    op, v4 = settings['operable'], settings['v4']
    minimum = v4['minimum_depth_points']
    residual = op['edge_max_residual_m']
    tolerance = op['region_update_limit_m']
    adapter = NativeAdapter(config)
    extrinsic = base_from_optical(config['camera'])
    by = {row['observation_sequence']: row for row in rows}
    cache, witnesses, seen = {}, [], set()

    def source_cloud(sequence):
        stamp = by[sequence]['observation_time_s']
        rgb = np.asarray(Image.open(case / 'rgb' / f'{sequence:06d}.png').convert('RGB'))
        depth = np.load(case / 'depth_f32' / f'{sequence:06d}.npy')
        frame = NativeFrame(rgb, depth, stamp, stamp, stamp, sequence)
        _, cloud, _, _, _, uv, inside = adapter.project(frame)
        return transform(cloud, extrinsic), np.flatnonzero(inside), np.rint(uv[inside]).astype(int)

    def reference_samples(geometry):
        commit_row = next(row for row in rows if any(
            event['event'] == 'basin_reference_committed' and event['source_sequence'] == geometry
            for event in row['v4']['transfer_observation']['events']))
        event = next(event for event in commit_row['v4']['transfer_observation']['events']
                     if event['event'] == 'basin_reference_committed' and event['source_sequence'] == geometry)
        track = commit_row['v4']['target_track']
        assert track['association']['confirmation_sequences'][-1] == geometry
        assert event['source_time_s'] == by[geometry]['observation_time_s']
        assert event['free_space_authority'] is False and event['geometry_timestamp_restamped'] is False
        points, ids, pixel = source_cloud(geometry)
        bounds = track['association']['bounds']
        matches = []
        with np.load(case / 'inference' / f'{geometry:06d}.response.npz') as detection:
            for mask, score in zip(detection['masks'], detection['scores']):
                if not mask.any() or mask_bounds(mask)['bounds'] != bounds:
                    continue
                if score < config['perception']['threshold']:
                    continue
                masked = points[ids[mask[pixel[:, 1], pixel[:, 0]]]]
                masked = masked[np.isfinite(masked).all(axis=1)]
                if len(masked) < minimum:
                    continue
                distance = np.linalg.norm(masked[:, :2] - np.median(masked, axis=0)[:2], axis=1)
                cluster = masked[distance <= max(.08, float(np.quantile(distance, .75)))]
                _, kept = np.unique(np.floor(cluster / residual).astype(np.int64), axis=0, return_index=True)
                support = cluster[kept]
                if len(support) != track['surface_source']['points']:
                    continue
                if event['reference_mode'] == 'front_extent':
                    model = fit_basin_orientation(support, residual, minimum)
                    front = None if model is None else front_extent_center(
                        masked, support, model, residual, minimum, op['edge_min_span_m'])
                    if front is None or not np.allclose(front['point'], event['point_base'], atol=1e-8, rtol=0):
                        continue
                    support = support[np.abs((support - model['point']) @ model['normal']) <= residual]
                else:
                    assert event['reference_mode'] == 'stopped_mask_depth'
                    assert np.allclose(event['point_base'], track['checkpoint_reference']['raw_ray_point_base'])
                if len(support) >= minimum:
                    matches.append(support)
        assert len(matches) == 1, (geometry, bounds, len(matches))
        source = by[geometry]
        return len(source['slam']['keyframe_map_poses']) - 1, np.asarray(source['estimated_pose_se2']), matches[0]

    for row in rows:
        live = row['v4'].get('live_target', {})
        if not live.get('valid') or live.get('identity_source_kind') != 'current_registered_depth_on_original_basin_surface':
            continue
        witness = live['current_depth_continuity']
        seq, geometry = witness['sequence'], witness['geometry_source_sequence']
        if (seq, geometry) in seen:
            continue
        seen.add((seq, geometry))
        assert geometry <= seq <= row['observation_sequence'] and witness['valid']
        assert live['identity_source_sequence'] == seq and by[seq]['goal_category'] == 'sink'
        assert witness['time_s'] == by[seq]['observation_time_s']
        assert witness['geometry_source_time_s'] == by[geometry]['observation_time_s']
        assert not witness['semantic_timestamp_restamped'] and not witness['geometry_timestamp_restamped']
        assert witness['free_space_authority'] is False
        if geometry not in cache:
            cache[geometry] = reference_samples(geometry)
        anchor, source_pose, support = cache[geometry]
        graph = by[seq]['slam']
        maps = np.asarray(graph['keyframe_map_poses']).reshape(-1, 3)
        odoms = np.asarray(graph['keyframe_odom_poses']).reshape(-1, 3)
        corrected = compose(inverse(np.asarray(graph['map_from_odom'])),
                            compose(maps[anchor], relative(odoms[anchor], source_pose)))
        seeds = base_points(world_points(support, corrected), np.asarray(by[seq]['estimated_pose_se2']))
        current, _, _ = source_cloud(seq)
        current = current[np.isfinite(current).all(axis=1)]
        distance = cKDTree(seeds).query(current, k=1, distance_upper_bound=tolerance)[0]
        count = int(np.isfinite(distance).sum())
        assert count == witness['matched_depth_points'] and count >= minimum, (seq, count, witness)
        assert len(seeds) == witness['measured_source_samples']
        assert witness['maximum_3d_distance_m'] == tolerance and witness['minimum_depth_points'] == minimum
        witnesses.append(dict(source_sequence=seq, geometry_source_sequence=geometry,
                              independently_matched_raw_depth_points=count,
                              source_sample_count=len(seeds), reference_time_s=witness['geometry_source_time_s']))
    receipt = dict(passed=True, witness_count=len(witnesses), witnesses=witnesses,
                   scope='Reprojected archived v37 source masks and current raw registered depth with causal SLAM poses',
                   GT_or_future_frame_used=False)
    (case / 'depth_continuity_validation.json').write_text(json.dumps(receipt, indent=2) + '\n')
    return receipt
