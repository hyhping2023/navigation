"""Explicit two-plane entry: check, causal recorded-data replay, prepare, native."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'depth_method'), str(ROOT/'our_method')]
from femto_dev.stage2_nav3d import load_nav3d
from femto_dev.navigation import NativeAdapter, NativeFrame
from femto_dev.stage2_slam import compose, inverse, relative
from rgbd_v2.plane_navigation import TwoPlaneMap, TwoPlaneChecker, REVISION
from rgbd_v2.planner_adapter import RoutePlannerAdapter
from rgbd_v2.task_goal import REVISION as TASK_REVISION
from rgbd_v2.validation import protected_assets, freeze_sources, stats

PROFILE = ROOT/'depth_method/config/femto_depth_v2_two_plane_v1.json'
ARCHIVE = ROOT/'depth_method/outputs/depth_v2_ray_free_20261102_v1/native_original_v1/native'


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')


class LoggedGraph:
    correction_revision = 0
    anchor_id = 0

    def update(self, data):
        self.correction_revision = data['correction_revision']
        self.maps = np.asarray(data['keyframe_map_poses'])
        self.odoms = np.asarray(data['keyframe_odom_poses'])
        self.map_from_odom = np.asarray(data['map_from_odom'])
        self.anchor_id = max(0,len(self.maps)-1)

    def source_pose(self, anchor, pose):
        return compose(inverse(self.map_from_odom),
            compose(self.maps[anchor],relative(self.odoms[anchor],pose)))


def replay(config, folder, output, end_sequence=None):
    output.mkdir(parents=True, exist_ok=False)
    rows = [json.loads(line) for line in (folder/'decisions.jsonl').read_text().splitlines()]
    if end_sequence is not None: rows = [r for r in rows if r['observation_sequence'] <= end_sequence]
    graph = LoggedGraph(); grid = TwoPlaneMap(config, graph); adapter = NativeAdapter(config)
    checker = TwoPlaneChecker(grid, config['development']['stage2_navigation']['depth_v2'])
    inputs = {}; times = []; count = 0
    for row in rows:
        graph.update(row['slam'])
        if not row['tracking']['tracked']: continue
        seq = row['observation_sequence']; stamp = row['observation_time_s']
        dp = folder/'depth_f32'/f'{seq:06d}.npy'; rp = folder/'rgb'/f'{seq:06d}.png'
        for path in (dp, rp): inputs[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
        frame = NativeFrame(np.asarray(Image.open(rp).convert('RGB')), np.load(dp), stamp,stamp,stamp,seq)
        pose = np.asarray(row['estimated_pose_se2'])
        began = perf_counter(); grid.integrate(adapter.aligned_depth_grid(frame),pose)
        times.append(perf_counter()-began); count += 1
        if count % 100 == 0: print(json.dumps(dict(case=folder.name,causal_frames=count)),flush=True)
    if not count: raise ValueError('No tracked source frames')
    anchor = rows[-1]['prior_anchor_se2']; checker.anchor = None if anchor is None else np.asarray(anchor)
    # Fixed queries from measured pose; no GT, semantic oracle or future poses.
    queries = []; best = None
    for angle in [0.,math.pi/4,-math.pi/4,math.pi/2,-math.pi/2,math.pi,3*math.pi/4,-3*math.pi/4]:
        yaw = pose[2]+angle; goal = pose.copy(); goal[:2] += 1.5*np.array([math.cos(yaw),math.sin(yaw)])
        route = RoutePlannerAdapter(config).route(checker,pose,goal,False)
        queries.append(dict(goal_se2=goal.tolist(),route=route))
        if best is None or route['progress_m'] > best['route']['progress_m']: best = queries[-1]
    np.savez_compressed(output/'planes.npz', origin=grid.origin, resolution=grid.resolution,
        heights=grid.z, free=grid.free_voxels(), occupied=grid.occupied,
        current_pose=pose, start_anchor=checker.anchor,
        path=np.asarray(best['route']['path']), goal=np.asarray(best['goal_se2']))
    result = dict(scope='causal_old_RGBD_map_and_route_components_not_new_navigation',case=folder.name,
        source_frames=count, final_source_sequence=rows[-1]['observation_sequence'],
        geometry_epochs=grid.geometry_epoch, grid=grid.stats,
        startup_unknown_spin_allowed=True, current_pose_assessment=checker.diagnostic(checker.assess(pose)),
        selected_query=best, all_route_queries=queries, mapping_including_alignment=stats(times),
        route_query_timing=stats([q['route']['elapsed_wall_s'] for q in queries]),
        checker=checker.stats(), new_native_executions=0, full_height_3d_checked=False,
        final_SLAM_or_future_frames_used=False, fixed_start_prior_written_to_map=False)
    write(output/'report.json',result); write(output/'input_sha256.json',inputs)
    print(json.dumps(dict(case=folder.name,frames=count,best_progress_m=best['route']['progress_m'],
                          complete=best['route']['complete'],map_p95_ms=result['mapping_including_alignment']['p95_ms'])),flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode',choices=['check','replay','prepare','native'],default='check')
    parser.add_argument('--config',type=Path,default=PROFILE)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--cases',default='door_cold_start_05,workarea_random_cold_start_06')
    parser.add_argument('--source',type=Path,default=ARCHIVE)
    parser.add_argument('--end-sequence',type=int)
    parser.add_argument('--duration',type=float,default=120.)
    parser.add_argument('--gpus',default='0,5'); parser.add_argument('--semantic-gpu',type=int,default=7)
    args = parser.parse_args(); output = args.output.resolve(); config = load_nav3d(args.config)
    revision = config['development']['stage2_navigation']['revision']
    if revision not in (REVISION,TASK_REVISION):
        raise ValueError('Explicit two-plane configuration required')
    cases = args.cases.split(',')
    if any(Path(name).name != name or not name for name in cases): raise ValueError('Case names only')
    if args.mode == 'prepare':
        from run_nav3d_development import prepare
        prepare(output,cases,args.duration,args.config.resolve(),register_experiment=False)
        record = json.loads((output/'experiment.json').read_text())
        record.update(scope='two_plane_nominal_geometry_development',full_height_3d_checked=False,
            green_cells_are_free=True,startup_rotation_assumed_clear=True,
            entry='depth_method/scripts/run_depth_v2_two_plane.py',
            information_condition='single_fixed_RGBD_two_nominal_planes_original_fixed_start_prior')
        if revision == TASK_REVISION:
            record.update(entry='depth_method/scripts/run_depth_v2_task_navigation.py',
                scope='two_plane_measured_task_goal_development',task_goal_reporting=True)
        write(output/'experiment.json',record); return
    if args.mode == 'native':
        from run_nav3d_development import native
        record = json.loads((output/'experiment.json').read_text())
        if record['revision'] != revision: raise ValueError('Prepared two-plane run required')
        native(output,[int(v) for v in args.gpus.split(',')],args.semantic_gpu); return
    output.mkdir(parents=True,exist_ok=False)
    write(output/'protected_before.json',protected_assets())
    freeze_sources(output); write(output/'actual_config.json',config)
    if args.mode == 'check':
        grid=TwoPlaneMap(config); grid.time=0.
        checker=TwoPlaneChecker(grid,config['development']['stage2_navigation']['depth_v2'])
        checker.anchor=np.zeros(3); checker.startup_rotation=True
        result=dict(revision=revision,heights_m=grid.z.tolist(),storage_shape=list(grid.occupied.shape),
            unknown_start_spin=checker.certify_native_lease(np.zeros(3),[0,0],[0,.6]),
            start_prior_written_to_map=bool(grid.free_voxels().any()),new_native_executions=0)
    else:
        replay_method=replay
        if revision == TASK_REVISION:
            from run_depth_v2_task_navigation import replay_case
            replay_method=replay_case
        result=dict(revision=revision,cases=[replay_method(config,args.source/name,output/name,args.end_sequence)
                                           for name in cases],new_native_executions=0)
    write(output/'result.json',result); write(output/'protected_after.json',protected_assets())


if __name__ == '__main__': main()
