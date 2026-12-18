"""Offline design review: horizontal planes intersect RGB-D returns and rays.

This is a new nominal-geometry visualization, not the runtime whole-body map.
Historical views are expressed in the saved final SLAM coordinate system.
"""
import argparse
import base64
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'depth_method'), str(ROOT / 'our_method')]
from femto_dev.navigation import NativeAdapter, NativeFrame
from femto_dev.stage2_slam import compose, inverse, relative
from rgbdnav.contracts import base_from_optical, pose_matrix, transform

GRID = dict(origin=[-6., -6.], resolution=.025, shape=[480, 480])
MAX_EDGE = .04
MAX_DEPTH_JUMP = .02


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pack(array, dtype):
    return base64.b64encode(gzip.compress(np.ascontiguousarray(array, dtype).tobytes(), mtime=0)).decode()


def image_uri(array):
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode()


def raster_ids(points):
    ij = np.floor((points[:, :2] - GRID['origin']) / GRID['resolution']).astype(np.int64)
    valid = ((ij >= 0) & (ij < GRID['shape'])).all(axis=1)
    return ij[valid, 0] * GRID['shape'][1] + ij[valid, 1]


def oracle_map(frames, height, uncertainty=False):
    """Vectorized oracle, independent of the browser's per-return loop."""
    count = int(np.prod(GRID['shape']))
    free, occupied, possible = [np.zeros(count, bool) for _ in range(3)]
    for frame in frames:
        points, d, camera = frame['world'], frame['depth'], frame['camera']
        valid = d > 0
        pts = points[valid]
        optical = d[valid].astype(float)
        denominator = pts[:, 2] - camera[2]
        t = np.divide(height-camera[2], denominator, out=np.full(len(pts), np.nan), where=np.abs(denominator)>1e-14)
        err = (.015+.0025*optical**2)/optical
        hit = (t > 1e-10) & (t < (1-err if uncertainty else 1)-1e-10)
        q = camera + (pts-camera)*t[:, None]
        free[raster_ids(q[hit])] = True
        if uncertainty:
            hit = (t > 1e-10) & (t >= 1-err-1e-10) & (t <= 1+err+1e-10)
            possible[raster_ids(q[hit])] = True
        occupied[raster_ids(pts[np.abs(pts[:, 2]-height) <= 1e-10])] = True
        for axis in (0, 1):
            first = [slice(None), slice(None)]
            last = first.copy()
            first[axis], last[axis] = slice(None, -1), slice(1, None)
            a, b = points[tuple(first)], points[tuple(last)]
            da, db = d[tuple(first)], d[tuple(last)]
            crossing = ((da > 0) & (db > 0) &
                        (np.minimum(a[..., 2], b[..., 2]) <= height) &
                        (np.maximum(a[..., 2], b[..., 2]) >= height) &
                        (np.abs(da.astype(float)-db.astype(float)) <= MAX_DEPTH_JUMP) &
                        (np.sum((b-a)**2, axis=-1) <= MAX_EDGE**2))
            aa, bb = a[crossing], b[crossing]
            dz = bb[:, 2]-aa[:, 2]
            alpha = np.divide(height-aa[:, 2], dz, out=np.full(len(aa), .5), where=np.abs(dz)>1e-14)
            q = aa + alpha[:, None]*(bb-aa)
            occupied[raster_ids(q)] = True
    state = np.zeros(count, np.uint8)
    state[free] = 1
    state[possible] = 2
    state[occupied] = 3
    return state


def build(source, output):
    output.mkdir(parents=True, exist_ok=True)
    cases, hashes, summary = [], {}, []

    def record(path):
        hashes[str(path.relative_to(ROOT))] = sha(path)

    for case, title in [('door_cold_start_05', '门口 05'), ('workarea_random_cold_start_06', '操作区 06')]:
        trial = source / case
        paths = [trial/'derived_config.json', trial/'decisions.jsonl', trial/'saved_session/graph.npz', trial/'saved_session/measured_sources.npz']
        for path in paths:
            record(path)
        config = json.loads(paths[0].read_text())
        rows = {r['observation_sequence']: r for r in map(json.loads, paths[1].read_text().splitlines())}
        with np.load(paths[2], allow_pickle=False) as graph, np.load(paths[3], allow_pickle=False) as sources:
            graph_sequences = graph['sequences']
            sequences = set(int(graph_sequences[i]) for i in np.linspace(0, len(graph_sequences)-1, 16, dtype=int))
            sequences.update([0, max(rows), next(s for s,r in rows.items() if r['stage']==2)])
            source_ids = {int(s):i for i,s in enumerate(sources['sequences'])}
            anchors, odom_poses, key_odom, key_map = sources['anchors'], sources['odom_poses'], graph['odom_poses'], graph['map_poses']
            poses = {seq:compose(inverse(graph['map_from_odom']), compose(key_map[anchors[source_ids[seq]]],
                         relative(key_odom[anchors[source_ids[seq]]], odom_poses[source_ids[seq]]))) for seq in sequences}
        adapter = NativeAdapter(config)
        record(ROOT/'depth_method'/config['development']['self_depth_template'])
        frames, oracle_frames = [], []
        total_valid = 0
        for seq in sorted(sequences):
            rgb_path, depth_path = trial/'rgb'/f'{seq:06d}.png', trial/'depth_f32'/f'{seq:06d}.npy'
            record(rgb_path)
            record(depth_path)
            rgb, raw_depth = np.asarray(Image.open(rgb_path).convert('RGB')), np.load(depth_path, allow_pickle=False)
            stamp = rows[seq]['observation_time_s']
            filtered, optical, v, u, *_ = adapter.project(NativeFrame(rgb,raw_depth,stamp,stamp,stamp,seq))
            depth = np.zeros(filtered.shape, np.float32)
            depth[v,u] = filtered[v,u]
            matrix = pose_matrix(poses[seq]) @ base_from_optical(config['camera'])
            xyz = np.zeros((*depth.shape, 3), np.float64)
            xyz[v,u] = transform(optical, matrix)
            oracle_frames.append(dict(world=xyz, depth=depth, camera=matrix[:3,3]))
            samples = np.unique(np.linspace(0, len(v)-1, 8, dtype=int))
            frames.append(dict(sequence=seq,time_s=stamp,pose=poses[seq].tolist(),world_from_camera=matrix.tolist(),
                               depth=pack(depth,'<f4'), valid_points=len(v),
                               rgb=image_uri(np.asarray(Image.fromarray(rgb).resize((640,360)))),
                               oracle=[dict(pixel=int(v[i]*512+u[i]), xyz=xyz[v[i],u[i]].tolist()) for i in samples]))
            total_valid += len(v)
        oracles=[]
        for height,uncertainty in [(.02,False),(.13,False),(.65,False),(.02,True)]:
            state = oracle_map(oracle_frames,height,uncertainty)
            oracles.append(dict(height=height,uncertainty=uncertainty,scope='all_selected_frames',
                                state=pack(state,'u1'),counts=np.bincount(state,minlength=4).tolist()))
        cases.append(dict(name=case,title=title,camera=config['camera'],boxes=config['robot']['collision_boxes_base'],
                          depth_error=[.015,.0025],frames=frames,oracles=oracles))
        summary.append(dict(case=case,frames=len(frames),valid_returns=total_valid,sequences=sorted(sequences),
                            default_map_counts=[dict(height=o['height'],uncertainty=o['uncertainty'],counts=o['counts']) for o in oracles]))
        print(json.dumps(summary[-1],ensure_ascii=False),flush=True)
    template = ROOT/'depth_method/assets/depth_v2_plane_slice_viewer.html'
    library = ROOT/'our_method/third_party/moge2/moge/utils/gradio_3d_viewer/assets/three.module.js'
    settings=dict(grid=GRID,max_edge_m=MAX_EDGE,max_optical_depth_jump_m=MAX_DEPTH_JUMP,cases=cases)
    html=template.read_text().replace('__DATASETS__',json.dumps(settings,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<','\\u003c')).replace(
        '__THREE_MODULE__','data:text/javascript;base64,'+base64.b64encode(library.read_bytes()).decode())
    target=output/'Depth_V2_Plane_Slices.html'
    target.write_text(html)
    receipt=dict(scope='design_review_of_exact_horizontal_planes',cases=summary,grid=GRID,
        point_height_changed=False,occupied_geometry='local valid adjacent-depth surface edges intersected with exact plane',
        local_surface_max_edge_m=MAX_EDGE,local_surface_max_optical_depth_jump_m=MAX_DEPTH_JUMP,
        free_geometry='valid measured ray crosses plane strictly before nominal endpoint; cell contains intersection, not entire volume proof',
        unseen_is_certified_free=False,default_uncertainty_overlay=False,default_plane_heights_m=[.13,.65],
        historical_poses='saved final SLAM source corrections; post-hoc review, not causal navigation replay',
        native_simulation_added=0,navigation_modified=False,hardware_data=False,default_configuration_modified=False,
        input_sha256=hashes,source_sha256={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),template,library]},
        output_sha256=sha(target),bytes=target.stat().st_size)
    (output/'provenance.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')
    (output/'index.html').write_text('<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="0;url=Depth_V2_Plane_Slices.html"><a href="Depth_V2_Plane_Slices.html">水平切面地图</a>')
    print(json.dumps(dict(output=str(target),bytes=target.stat().st_size),ensure_ascii=False))


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    build(args.source.resolve(),args.output.resolve())
