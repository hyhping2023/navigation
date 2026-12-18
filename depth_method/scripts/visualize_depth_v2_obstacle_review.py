"""Build an offline RGB-D endpoint / two-height-layer evidence review.

Only recorded native RGB-D, online estimated poses, and recorded diagnostic
maps are read. No simulator scene geometry or evaluation poses are used.
"""
import argparse
import base64
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'depth_method'), str(ROOT / 'our_method')]
from femto_dev.navigation import NativeAdapter, NativeFrame
from rgbdnav.contracts import base_from_optical, pose_matrix, transform
from rgbd_v2.ray_geometry import segment_intersects_prism


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def packed(array, dtype):
    return base64.b64encode(gzip.compress(
        np.ascontiguousarray(array, dtype=dtype).tobytes(), mtime=0)).decode()


def png(array):
    buf = io.BytesIO()
    Image.fromarray(array).save(buf, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()


def endpoint_projection(points, delta, band, origin, resolution, shape):
    """Independent vectorized segment / XY cell oracle; never proves freedom."""
    low, high = band
    start = points - delta
    direction = 2 * delta
    dz = direction[:, 2]
    moving = np.abs(dz) > 1e-14
    t0 = np.zeros(len(points))
    t1 = np.ones(len(points))
    a = np.divide(low - start[:, 2], dz, out=np.zeros_like(dz), where=moving)
    b = np.divide(high - start[:, 2], dz, out=np.zeros_like(dz), where=moving)
    t0[moving] = np.maximum(0, np.minimum(a, b)[moving])
    t1[moving] = np.minimum(1, np.maximum(a, b)[moving])
    valid = (t0 <= t1) & (moving | ((start[:, 2] >= low) & (start[:, 2] <= high)))
    p = (start + direction * t0[:, None])[valid, :2]
    q = (start + direction * t1[:, None])[valid, :2]
    imin = np.floor((np.minimum(p, q) - origin) / resolution).astype(int)
    imax = np.floor((np.maximum(p, q) - origin) / resolution).astype(int)
    out = np.zeros(shape, np.uint8)
    if len(p):
        for dx in range(int((imax - imin)[:, 0].max()) + 1):
            for dy in range(int((imax - imin)[:, 1].max()) + 1):
                ij = imin + [dx, dy]
                ok = ((ij <= imax).all(axis=1) & (ij >= 0).all(axis=1)
                      & (ij < np.asarray(shape)).all(axis=1))
                enter = np.zeros(len(p))
                leave = np.ones(len(p))
                for axis in (0, 1):
                    v = q[:, axis] - p[:, axis]
                    moves = np.abs(v) > 1e-14
                    lo = origin[axis] + ij[:, axis] * resolution
                    hi = lo + resolution
                    tlo = np.divide(lo - p[:, axis], v, out=np.zeros_like(v), where=moves)
                    thi = np.divide(hi - p[:, axis], v, out=np.zeros_like(v), where=moves)
                    enter = np.maximum(enter, np.where(moves, np.minimum(tlo, thi), 0))
                    leave = np.minimum(leave, np.where(moves, np.maximum(tlo, thi), 1))
                    ok &= moves | ((p[:, axis] >= lo - 1e-12) & (p[:, axis] <= hi + 1e-12))
                ij = ij[ok & (enter <= leave + 1e-12)]
                out[tuple(ij.T)] = 4
    selected = (points[:, 2] >= low) & (points[:, 2] <= high)
    ij = np.floor((points[selected, :2] - origin) / resolution).astype(int)
    ij = ij[((ij >= 0) & (ij < np.asarray(shape))).all(axis=1)]
    out[tuple(ij.T)] = 3
    return out


def build(source, output):
    output.mkdir(parents=True, exist_ok=True)
    inputs, cases, checks = {}, [], []

    def record(path):
        inputs[str(path.relative_to(ROOT))] = sha(path)

    for name, title, sequences in [
        ('door_cold_start_05', '门口 05', [0, 265, 390, 490]),
        ('workarea_random_cold_start_06', '操作区 06', [0, 205, 410, 494]),
    ]:
        trial = source / name
        config_path = trial / 'derived_config.json'
        decision_path = trial / 'decisions.jsonl'
        record(config_path)
        record(decision_path)
        cfg = json.loads(config_path.read_text())
        rows = {r['observation_sequence']: r for r in map(json.loads, decision_path.read_text().splitlines())}
        adapter = NativeAdapter(cfg)
        record(ROOT / 'depth_method' / cfg['development']['self_depth_template'])
        snaps = []
        for seq in sequences:
            row = rows[seq]
            map_path = trial / 'maps' / f'{seq:06d}.npz'
            rgb_path = trial / 'rgb' / f'{seq:06d}.png'
            depth_path = trial / 'depth_f32' / f'{seq:06d}.npy'
            for path in (map_path, rgb_path, depth_path):
                record(path)
            rgb = np.asarray(Image.open(rgb_path).convert('RGB'))
            raw_depth = np.load(depth_path, allow_pickle=False)
            time_s = row['observation_time_s']
            frame = NativeFrame(rgb, raw_depth, time_s, time_s, time_s, seq)
            filtered, optical, v, u, _, uv, inside = adapter.project(frame)
            world_from_camera = pose_matrix(row['estimated_pose_se2']) @ base_from_optical(cfg['camera'])
            world = transform(optical, world_from_camera)
            depths = filtered[v, u]
            pixels = v.astype(np.uint32) * cfg['camera']['width'] + u.astype(np.uint32)
            error = (cfg['mapping']['depth_error_constant_m']
                     + cfg['mapping']['depth_error_quadratic_m'] * depths.astype(float)**2)
            delta = (world - world_from_camera[:3, 3]) * (error / depths)[:, None]
            colors = np.full((len(world), 3), 157, np.uint8)
            mx = np.full(raw_depth.shape, -1, np.float32)
            my = mx.copy()
            mx[v[inside], u[inside]] = uv[inside, 0]
            my[v[inside], u[inside]] = uv[inside, 1]
            sampled_rgb = cv2.remap(rgb, mx, my, cv2.INTER_LINEAR)
            colors[inside] = sampled_rgb[v[inside], u[inside]]
            preview = np.zeros((*raw_depth.shape, 3), np.uint8)
            valid = np.isfinite(raw_depth) & (raw_depth >= cfg['camera']['depth_min_m']) & (raw_depth <= cfg['camera']['depth_max_m']) & adapter.circle
            t = np.clip((raw_depth[valid] - .25) / (2.88 - .25), 0, 1)
            preview[valid] = np.column_stack((245 * (1-t), 190 * np.sin(np.pi*t), 245*t)).astype(np.uint8)
            own = valid & ~np.isfinite(filtered)
            preview[own] = [146, 86, 176]
            with np.load(map_path, allow_pickle=False) as m:
                assert int(m['sequence']) == seq
                assert abs(float(m['time_s']) - time_s) < 1e-9
                assert np.allclose(m['pose'], row['estimated_pose_se2'], atol=1e-12, rtol=0)
                origin = m['origin'].astype(float)
                res = float(m['resolution'])
                layers = []
                map_available = 'body_0_height_m' in m.files
                for layer in (0, 1):
                    n = f'body_{layer}'
                    body = cfg['robot']['collision_boxes_base'][layer]
                    band = (m[n + '_height_m'].tolist() if map_available else
                            [body['center'][2]-body['size'][2]/2, body['center'][2]+body['size'][2]/2])
                    flags = np.zeros(m['occupied_2d'].shape, np.uint8)
                    if map_available:
                        for bit, suffix in [(1, 'measured_slice_occupied'), (2, 'measurement_uncertainty'),
                                            (4, 'free'), (8, 'unknown'), (16, 'pending'), (32, 'uncomputed')]:
                            flags[m[n + '_' + suffix]] |= bit
                    else:
                        # No exported raster is different from an observed
                        # unknown map. The UI disables runtime mode here.
                        flags[:] = 16 | 32
                    state = np.zeros(flags.shape, np.uint8)
                    for bit, value in [(16, 2), (4, 1), (2, 4), (1, 3)]:
                        state[(flags & bit) != 0] = value
                    projection = endpoint_projection(world, delta, band, origin, res, flags.shape)
                    nominal = (world[:, 2] >= band[0]) & (world[:, 2] <= band[1])
                    only_error = ~nominal & (world[:, 2] + np.abs(delta[:, 2]) >= band[0]) & (world[:, 2] - np.abs(delta[:, 2]) <= band[1])
                    layers.append(dict(height=band, flags=packed(flags, 'u1'), state=packed(state, 'u1'),
                                       frame_projection=packed(projection, 'u1'),
                                       state_counts=np.bincount(state.ravel(), minlength=5).tolist(),
                                       frame_projection_counts=np.bincount(projection.ravel(), minlength=5).tolist(),
                                       point_counts=dict(measured=int(nominal.sum()), uncertainty_only=int(only_error.sum()),
                                                         below=int((world[:, 2] < band[0]).sum()))))
                route = json.loads(str(m['stage2_route_json'])) or {}
                queries = [json.loads(str(m['blocking_volume_json'])) or {}, route.get('blocker') or {}]
                # Prefer a query on this exact recorded revision. Older cached
                # route blockers remain explicitly labelled historical records.
                queries.sort(key=lambda q: q.get('map_revision') == int(m['map_revision']), reverse=True)
                query = next((q for q in queries if (q.get('first_blocker') or {}).get('occupied_envelope')), None)
                witness = None
                if query:
                    first = query['first_blocker']
                    env = first['occupied_envelope']
                    p = np.asarray(env['point_xyz_m'])
                    src_pose = rows[env['first_sequence']]['estimated_pose_se2']
                    src_camera = (pose_matrix(src_pose) @ base_from_optical(cfg['camera']))[:3, 3]
                    e = (np.asarray(env['high']) - env['low']) / 2
                    d = np.sign(p - src_camera) * e
                    witness = dict(query=query, first=first, envelope=env,
                                   segment=[(p-d).tolist(), (p+d).tolist()],
                                   direction_reconstruction='recorded_envelope_half_extent_and_source_camera_direction',
                                   same_map_revision=query['map_revision'] == int(m['map_revision']))
                    witness['reconstructed_segment_intersects_recorded_prism'] = segment_intersects_prism(
                        p-d, p+d, np.asarray(first['required_vertices_m']))
                    assert witness['reconstructed_segment_intersects_recorded_prism']
                    assert env['error_geometry'] == 'source_ray_segment'
                    assert p[2] < .02 < env['high'][2]
                # Independent pixel backprojection oracle, evaluated again in
                # the browser against its reconstructed float64 coordinates.
                sample = np.unique(np.linspace(0, len(world)-1, 24, dtype=int))
                oracles = [dict(index=int(i), pixel=int(pixels[i]), xyz=world[i].tolist(),
                                error_delta=delta[i].tolist()) for i in sample]
                snap = dict(sequence=seq, time_s=time_s, stage=row['stage'], status=row['status'],
                            pose=row['estimated_pose_se2'], revision=int(m['map_revision']),
                            geometry_epoch=int(m['geometry_epoch']), origin=origin.tolist(), resolution=res,
                            shape=list(flags.shape), layers=layers, runtime_map_available=map_available,
                            prior_anchor=m['prior_anchor'].tolist(),
                            prior_radius=float(m['v2_fixed_start_radius_m']),
                            world_from_camera=world_from_camera.tolist(),
                            pixel_ids=packed(pixels, '<u4'), depths=packed(depths, '<f4'), colors=packed(colors, 'u1'),
                            point_count=len(world), rgb_covered=int(inside.sum()), self_filtered=int(own.sum()),
                            rgb=png(np.asarray(Image.fromarray(rgb).resize((768, 432)))), depth_preview=png(preview),
                            witness=witness, route=route,
                            index_stats=json.loads(str(m['v2_measured_height_slice_stats_json'])),
                            ray_free_stats=json.loads(str(m['v2_ray_free_stats_json'])),
                            oracle=oracles, source_files=[str(p.relative_to(ROOT)) for p in (rgb_path, depth_path, map_path)])
                snaps.append(snap)
                checks.append(dict(case=name, sequence=seq, valid_endpoints=len(world),
                                   map_depth_pose_synchronized=True, witness_same_map_revision=None if not witness else witness['same_map_revision'],
                                   layer_point_counts=[l['point_counts'] for l in layers],
                                   layer_frame_projection_counts=[l['frame_projection_counts'] for l in layers]))
        cases.append(dict(name=name, title=title, camera=cfg['camera'],
                          boxes=cfg['robot']['collision_boxes_base'], margin=cfg['robot']['obstacle_margin_m'],
                          depth_error=[cfg['mapping']['depth_error_constant_m'], cfg['mapping']['depth_error_quadratic_m']],
                          snapshots=snaps))
    template = ROOT / 'depth_method/assets/depth_v2_obstacle_review.html'
    library = ROOT / 'our_method/third_party/moge2/moge/utils/gradio_3d_viewer/assets/three.module.js'
    data = json.dumps(cases, ensure_ascii=False, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')
    page = template.read_text().replace('__DATASETS__', data).replace('__THREE_MODULE__',
            'data:text/javascript;base64,' + base64.b64encode(library.read_bytes()).decode())
    target = output / 'Depth_V2_Obstacle_Review.html'
    target.write_text(page)
    receipt = dict(scope='recorded_simulated_camera_endpoint_and_two_layer_map_review', native_executions_added=0,
                   hardware_femto_capture=False, simulator_ground_truth_used=False,
                   reconstructed_points='all_valid_native_depth_pixels_no_display_voxel_decimation',
                   invalid_and_self_filtered_depth_proves_free_space=False,
                   map_semantics='original_recorded_cumulative_evidence_not_current_frame_only',
                   floor_endpoints_raised_into_base=False,
                   current_frame_projection='nominal_endpoint_height_and_exact_error_segment_clipping_no_free_space_inference',
                   extra_vertical_body_padding_m=0, horizontal_body_padding_m=.04,
                   uncertainty_model='0.015 + 0.0025 * optical_depth_m ** 2',
                   snapshots=checks, inputs_sha256=inputs,
                   generator_sha256={str(p.relative_to(ROOT)):sha(p) for p in (Path(__file__),template,library)},
                   output_sha256=sha(target), bytes=target.stat().st_size)
    (output / 'provenance.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2)+'\n')
    (output / 'index.html').write_text('<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="0;url=Depth_V2_Obstacle_Review.html"><a href="Depth_V2_Obstacle_Review.html">打开深度散点与双层地图</a>')
    print(json.dumps(dict(output=str(target), bytes=target.stat().st_size, snapshots=len(checks)), ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    build(args.source.resolve(), args.output.resolve())
