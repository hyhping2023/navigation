"""Reconstruct causal Nav3D geometry and replay every native early-braking branch."""
import argparse
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import numpy as np
from PIL import Image


def completed_frames(folder, status_path):
    """Yield only frames whose RGB and depth writes have finished."""
    from rgbd_v4.navigation_diagnostics import expand_packet

    with (folder / 'decisions.jsonl').open() as stream:
        sequence = 0
        while True:
            try:
                progress = json.loads((folder / 'progress.json').read_text())
            except (FileNotFoundError, json.JSONDecodeError):
                progress = {}
            if progress.get('status') == 'complete':
                expected = json.loads((folder / 'result.json').read_text())['frames']
                if sequence == expected:
                    assert not stream.readline()
                    return
                available = expected
            else:
                available = progress.get('frames', 0)
            if sequence < available:
                line = stream.readline()
                assert line.endswith('\n'), (sequence, progress)
                decision = expand_packet(json.loads(line))
                assert sequence == decision['observation_sequence']
                yield decision
                sequence += 1
                continue
            state = json.loads(status_path.read_text())
            if progress.get('status') == 'infrastructure_failure' or state['status'] == 'failed':
                raise RuntimeError(f'Execution did not write a complete result: {state}')
            time.sleep(0.5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--case',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--follow-status',type=Path)
    args = parser.parse_args()
    folder = args.case.resolve()
    sys.path[:0] = [str(folder/'source_snapshot/depth_method'),str(folder/'source_snapshot/our_method')]
    from femto_dev.navigation import NativeAdapter, NativeFrame, RotationReservationChecker
    from femto_dev.stage2_evidence import PersistentEvidenceMap
    from femto_dev.stage2_body import LayeredBodyChecker
    from femto_dev.stage2_slam import compose, inverse, relative
    from rgbnav.motion_lease import leased_motion_safe
    from femto_dev.stage2_horizon import horizon_leased_motion_safe

    config = json.loads((folder/'derived_config.json').read_text())
    frozen_template=Path(config['development']['self_depth_template'])
    if frozen_template.as_posix() == '/workspace/navigation/depth_method/assets/v6_pitch35/self_depth.npy':
        config['development']['self_depth_template']=str(Path(__file__).resolve().parents[2]/'assets/v6_pitch35/self_depth.npy')

    assert config['development']['stage2_navigation']['revision']=='rgbd-v4-target-centered-dev-v38'
    class LoggedGraph:
        correction_revision = 0
        anchor_id = 0
        def update(self, data):
            self.correction_revision = data['correction_revision']
            self.map_from_odom = np.asarray(data['map_from_odom'])
            self.maps = np.asarray(data['keyframe_map_poses']).reshape(-1,3)
            self.odoms = np.asarray(data['keyframe_odom_poses']).reshape(-1,3)
            self.anchor_id = max(0,len(self.maps)-1)
        def source_pose(self, anchor, pose):
            return compose(inverse(self.map_from_odom),compose(self.maps[anchor],relative(self.odoms[anchor],pose)))

    graph = LoggedGraph()
    v2=config['development']['stage2_navigation'].get('depth_v2',{})
    two_plane=v2.get('backend_mode')=='two_plane'
    full_height=v2.get('backend_mode')=='full_height_single_map'
    v3=any(config['development']['stage2_navigation'].get(k,{}).get('enabled',False) for k in ('v3','v4'))
    if full_height:
        from rgbd_v2.full_height_map import FullHeightMap,FullHeightChecker
        grid=FullHeightMap(config,graph);checker=FullHeightChecker(grid,v2)
        if v3:
            if config['development']['stage2_navigation']['v3'].get('incremental_map'):
                from rgbd_v3.incremental_map import IncrementalRayMap
                grid=IncrementalRayMap(config,graph)
                if config['development']['stage2_navigation'].get('operable'):
                    from rgbd_v4.dual_map import DualRayMap
                    grid=DualRayMap(config,graph)
            from rgbd_v3.checker import RetraceChecker
            checker=RetraceChecker(grid,v2)
            if config['development']['stage2_navigation']['revision']=='rgbd-v4-target-centered-dev-v38':
                from rgbd_v4.navigation_checker import ViewReverseChecker
                checker=ViewReverseChecker(grid,v2)
    elif two_plane:
        from rgbd_v2.plane_navigation import TwoPlaneMap,TwoPlaneChecker
        grid=TwoPlaneMap(config,graph);checker=TwoPlaneChecker(grid,v2)
    else:
        grid = PersistentEvidenceMap(config,graph)
        checker = LayeredBodyChecker(grid)
    adapter = NativeAdapter(config)
    began = time.monotonic()
    failures = []
    counts = {1:0,2:0,3:0}
    frames = 0
    body_routes=[];seen_body_routes=set()
    from rgbd_v4.navigation_diagnostics import read_decisions
    records = (completed_frames(folder, args.follow_status) if args.follow_status else
               read_decisions(folder/'decisions.jsonl'))
    for index,decision in enumerate(records):
        stamp = decision['observation_time_s']
        pose = np.asarray(decision['estimated_pose_se2'])
        graph.update(decision['slam'])
        if decision['tracking']['tracked']:
            color = np.asarray(Image.open(folder/'rgb'/f'{index:06d}.png').convert('RGB'))
            depth = np.load(folder/'depth_f32'/f'{index:06d}.npy')
            frame = NativeFrame(color,depth,stamp,stamp,stamp,index)
            if hasattr(grid,'focus_tiles'):
                grid.focus_tiles={tuple(t) for t in decision['map'].get('focus_tiles_at_integration',[])}
            grid.integrate(adapter.aligned_depth_grid(frame),pose)
            frames += 1
        anchor = decision['prior_anchor_se2']
        checker.anchor = None if anchor is None else np.asarray(anchor)
        command = np.asarray(decision['command_vw'])
        action=decision['v4']['recovery'].get('active')
        if action and action['kind']=='body_recovery' and (decision['leg'],action['id']) not in seen_body_routes:
            from rgbd_v3.trajectory import path_clear
            from rgbd_v3.geometry import CircleMap
            seen_body_routes.add((decision['leg'],action['id']))
            path=np.asarray(decision['v4']['transit_path'],float)
            poses=np.column_stack((path,np.full(len(path),pose[2])))
            op=config['development']['stage2_navigation']['operable']
            circle=CircleMap.from_checker(checker,decision['v4']['circle_radius_m'])
            length=float(np.linalg.norm(np.diff(path,axis=0),axis=1).sum())
            checks=dict(original_selection_frame=abs(stamp-action['selected_s'])<1e-7,
                bounded_path=0<length<=op['clipped_view_lateral_limit_m']+1e-9,
                starts_at_actual_estimate=bool(np.linalg.norm(path[0]-pose[:2])<1e-8),
                original_full_body_continuous_path=bool(path_clear(checker,poses)),
                endpoint_circle_with_original_tolerance=bool(circle.clear(poses[-1],op['target_endpoint_tolerance_m'])))
            body_routes.append(dict(sequence=index,leg=decision['leg'],action_id=action['id'],
                path_length_m=length,path=poses.tolist(),checks=checks,passed=all(checks.values())))
            if not all(checks.values()):failures.append(dict(sequence=index,stage=decision['stage'],reason='body_recovery_selection_contract',checks=checks))
        if index % 200 == 0:print(json.dumps(dict(sequence=index,time_s=stamp,commands=sum(counts.values()))),flush=True)
        if not command.any():
            continue
        counts[decision['stage']] += 1
        active = checker
        if two_plane or full_height:
            checker.startup_rotation=decision['stage']==1
            if v3:
                state=decision['v3']
                checker.exit_enabled=(decision['stage']==3 and state['phase']=='exit'
                    and state['exit_authorized'] is True and isinstance(state.get('trajectory_id'),str)
                    and len(state['trajectory_id'])==64 and 0<=state['exit_remaining_m']<=.8)
            if hasattr(checker,'stage2_reverse_enabled'):
                route=decision['v4'].get('stage2_reverse',{})
                checker.stage2_reverse_enabled=bool(decision['stage']==2 and route.get('active') is True and
                    np.isfinite(route.get('path_length_m',np.inf)) and
                    0<route.get('path_length_m',np.inf)<=config['development']['stage2_navigation']['v4']['maximum_local_entry_m'])
            valid=checker.certify_native_lease(pose,decision['receiver_applied_vw'],command)
        elif decision['stage'] == 1:
            active = RotationReservationChecker(checker,np.zeros(3),config['development']['startup'])
        if not (two_plane or full_height):
            horizon=(decision['stage']!=1 and config['development']['stage2_navigation']['evidence'].get('qualify_motion_horizon',False))
            check=horizon_leased_motion_safe if horizon else leased_motion_safe
            valid = check(active,pose,decision['receiver_applied_vw'],command)
        if not valid:
            failures.append(dict(sequence=index,time_s=stamp,command=command.tolist(),
                stage=decision['stage'],reason=active.last_reason,blocking_volume=checker.diagnostic()))
    report = dict(scope='Nav3D_frozen_causal_lease_and_all_early_braking_replay',planning_selection_and_arrival_audited_separately=True,
        candidate_revision='rgbd-v4-target-centered-dev-v38',
        motion_contract='original_full_height_padded_body_continuous_cover_and_all_early_brakes',
        circle_role='route_staging_and_body_recovery_endpoint_selection_not_second_execution_veto',
        commands_filtered=0,passed=not failures,source_frames=frames,nonzero_commands_by_stage=counts,
        rejected_commands=failures,depth_source='archived_original_float32',
        selected_body_recovery_paths=body_routes,
        pose_source='causal_logged_RGBD_estimates_and_graph_corrections',
        actuator_source='receiver_feedback_in_decision',future_frames_or_GT_input=False,
        geometry_contract='nominal_full_height_single_cuboid_projection' if full_height else 'nominal_two_planes_only' if two_plane else 'legacy_full_height',
        full_height_3d_checked=not two_plane and not getattr(grid,'ray_rule',False),
        free_rule=grid.settings['free_rule'] if full_height else None,
        elapsed_wall_s=time.monotonic()-began)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='rejected_commands'}),flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
