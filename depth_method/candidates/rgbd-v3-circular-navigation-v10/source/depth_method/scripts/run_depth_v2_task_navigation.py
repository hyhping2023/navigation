"""Explicit task-aware two-plane candidate and real recorded-task route audit.

Replay uses the causal measured semantic estimates saved by the original
controller. It does not rerun SAM, replay new movement or consult eval-only GT.
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
from PIL import Image

from run_depth_v2_two_plane import ROOT, ARCHIVE, LoggedGraph, write
from femto_dev.stage2_nav3d import load_nav3d
from femto_dev.navigation import NativeAdapter, NativeFrame
from femto_dev.stage2_docking3d import AnchoredSurfaceTracker, DockingCandidates
from rgbd_v2.plane_navigation import TwoPlaneMap, TwoPlaneChecker
from rgbd_v2.planner_adapter import RoutePlannerAdapter
from rgbd_v2.task_goal import task_goal_summary, REVISION
from rgbd_v2.validation import freeze_sources, protected_assets, stats

PROFILE = ROOT/'depth_method/config/femto_depth_v2_two_plane_task_v2.json'


def measured_queries(config, grid, checker, adapter, graph, row):
    """Recheck real docking candidates; retain the original exploratory intent."""
    pose = np.asarray(row['estimated_pose_se2'])
    nav = config['development']['stage2_navigation']
    summary = task_goal_summary(row, nav['docking']['target_memory_s'])
    queries = []; candidates = []; assessment = dict(status='unobserved', source_sequence=None)
    if summary['target_state'] != 'not_localized':
        tracker = AnchoredSurfaceTracker(config, row['goal_category'], adapter, graph)
        tracker.fix = deepcopy(row['measured_target']); tracker.complete_anchor = True
        for key in ('center','surface','normal'): tracker.fix[key] = np.asarray(tracker.fix[key])
        selector = DockingCandidates(config)
        assessment, goal = selector.assess(tracker, checker, pose)
        candidates = [{k:v for k,v in item.items() if k != 'missing_volume'} for item in selector.last]
        if goal is not None:
            normal = -np.array([np.cos(goal[2]),np.sin(goal[2])])
            entry = goal.copy(); entry[:2] += normal*nav['target_approach_corridor']['entry_distance_m']
            # This is the same measured normal/entry distance used by the
            # production controller, not a fixture goal in the camera heading.
            queries.append(dict(label='接近入口：先到桌前，再沿法向接近',
                role='target_corridor_entry', goal_se2=entry.tolist(), require_yaw=True))
            queries.append(dict(label='真实停靠位：位置与最终朝向',
                role='target_approach', goal_se2=goal.tolist(), require_yaw=True))
    else:
        action = row.get('action_goal_assessment') or {}
        goal = action.get('planning_goal_se2'); role = action.get('planning_goal_role')
        if goal is not None and role and not role.startswith('target'):
            queries.append(dict(label='原控制器的探索观察点：尚未定位砧板',
                role=role, goal_se2=goal, require_yaw=role.endswith('_heading')))
    for query in queries:
        goal = query['goal_se2']; yaw = query['require_yaw']
        # Same current map, same requested pose, same soft budget. Geometry
        # caches are cleared before each query; timing is a component sample.
        old_config = deepcopy(config)
        old_config['development']['stage2_navigation']['search']['direct_task_pose_connection'] = False
        checker.cache.clear(); checker.expanded.clear()
        query['before_route'] = RoutePlannerAdapter(old_config).route(checker, pose, goal, yaw)
        checker.cache.clear(); checker.expanded.clear()
        query['route'] = RoutePlannerAdapter(config).route(checker, pose, goal, yaw)
        report = checker.assess(goal)
        query['endpoint'] = dict(valid=report['valid'], reason=report['reason'],
            occupied_cells=len(report['occupied_xyz']), missing_cells=len(report['missing_xyz']))
    # Publish the actual object/dock/waypoint distinction through the exact
    # helper also connected to live DepthV2Policy packets.
    packet = deepcopy(row); packet['map_revision'] = grid.revision
    packet['docking_candidate_assessment'] = assessment
    if queries:
        selected = queries[0]
        packet['action_goal_assessment'] = dict(planning_goal_role=selected['role'],
            planning_goal_se2=selected['goal_se2'], route_map_revision=grid.revision)
        packet['stage2_route'] = selected['route']
    else:
        packet['action_goal_assessment'] = {}; packet['stage2_route'] = None
    return dict(task=task_goal_summary(packet, nav['docking']['target_memory_s']),
        queries=queries, docking_candidates=candidates,
        measured_target=row.get('measured_target'), original_task_status=row['status'],
        original_stage=row['stage'], original_task_failed=bool(row.get('terminal')))


def replay_case(config, source, output, end_sequence):
    output.mkdir(parents=True, exist_ok=False)
    rows = [json.loads(line) for line in (source/'decisions.jsonl').read_text().splitlines()]
    if end_sequence is not None: rows = [r for r in rows if r['observation_sequence'] <= end_sequence]
    tracked = [r for r in rows if r['tracking']['tracked']]
    if not tracked: raise ValueError('No tracked frames')
    graph = LoggedGraph(); adapter = NativeAdapter(config); grid = TwoPlaneMap(config, graph)
    checker = TwoPlaneChecker(grid, config['development']['stage2_navigation']['depth_v2'])
    times = []; hashes = {}; frames = 0
    for row in rows:
        graph.update(row['slam'])
        if not row['tracking']['tracked']: continue
        seq = row['observation_sequence']; stamp = row['observation_time_s']
        rgb = source/'rgb'/f'{seq:06d}.png'; depth = source/'depth_f32'/f'{seq:06d}.npy'
        for path in (rgb,depth): hashes[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
        frame = NativeFrame(np.asarray(Image.open(rgb).convert('RGB')),np.load(depth),stamp,stamp,stamp,seq)
        pose = np.asarray(row['estimated_pose_se2']); began = perf_counter()
        grid.integrate(adapter.aligned_depth_grid(frame),pose); times.append(perf_counter()-began); frames += 1
        if frames%100 == 0: print(json.dumps(dict(case=source.name,causal_frames=frames)),flush=True)
    row = tracked[-1]; checker.anchor = np.asarray(row['prior_anchor_se2']) if row['prior_anchor_se2'] is not None else None
    result = measured_queries(config,grid,checker,adapter,graph,row)
    # Archive the exact observed task evidence (not the scene's eval goal).
    paths = [source/'decisions.jsonl', source/'derived_config.json']
    if result['task']['semantic_source_sequence'] is not None:
        seq = result['task']['semantic_source_sequence']
        paths += [source/'inference'/f'{seq:06d}.response.npz',source/'inference'/f'{seq:06d}.request.json']
    for path in paths: hashes[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    np.savez_compressed(output/'planes.npz',origin=grid.origin,resolution=grid.resolution,heights=grid.z,
        free=grid.free_voxels(),occupied=grid.occupied,free_at=grid.free_at,hit_at=grid.hit_at,
        current_pose=pose,start_anchor=checker.anchor,time_s=grid.time,
        map_revision=grid.revision,geometry_epoch=grid.geometry_epoch)
    result.update(case=source.name, source=str(source.relative_to(ROOT)),source_frames=frames,
        final_source_sequence=row['observation_sequence'], final_time_s=row['observation_time_s'],
        mapping_including_alignment=stats(times),
        scope='old_causal_RGBD_map_and_archived_measured_task_estimate_route_replay',
        semantic_inference_rerun=False, eval_only_goal_used=False,
        final_SLAM_or_future_frames_used=False, new_native_executions=0,
        trajectory_executed=False, full_height_3d_checked=False)
    write(output/'report.json',result); write(output/'input_sha256.json',hashes)
    print(json.dumps(dict(case=source.name,task=result['task'],queries=[dict(role=q['role'],
        complete=q['route']['complete'],before_complete=q['before_route']['complete'],
        elapsed_ms=1000*q['route']['elapsed_wall_s']) for q in result['queries']]),ensure_ascii=False),flush=True)
    return result


def main():
    probe=argparse.ArgumentParser(add_help=False);probe.add_argument('--mode',default='check')
    mode,_=probe.parse_known_args()
    if mode.mode != 'replay':
        from run_depth_v2_two_plane import main as base_main
        if not any(a=='--config' or a.startswith('--config=') for a in sys.argv[1:]):
            sys.argv += ['--config',str(PROFILE)]
        return base_main()
    p = argparse.ArgumentParser(); p.add_argument('--mode'); p.add_argument('--output',type=Path,required=True)
    p.add_argument('--config',type=Path,default=PROFILE); p.add_argument('--source',type=Path,default=ARCHIVE)
    p.add_argument('--cases',default='door_cold_start_05,workarea_random_cold_start_06')
    p.add_argument('--end-sequence',type=int)
    args = p.parse_args(); config = load_nav3d(args.config); output = args.output.resolve()
    if config['development']['stage2_navigation']['revision'] != REVISION: raise ValueError('Task v2 profile required')
    cases = args.cases.split(',')
    if any(Path(name).name != name or not name for name in cases): raise ValueError('Case names only')
    output.mkdir(parents=True,exist_ok=False); freeze_sources(output)
    write(output/'protected_before.json',protected_assets()); write(output/'actual_config.json',config)
    results = [replay_case(config,args.source/name,output/name,args.end_sequence) for name in cases]
    write(output/'result.json',dict(revision=REVISION,cases=results,new_native_executions=0))
    write(output/'protected_after.json',protected_assets())


if __name__ == '__main__': main()
