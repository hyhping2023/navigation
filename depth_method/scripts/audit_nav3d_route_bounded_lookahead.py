"""Causal first-handover view search; design-only settings, no native motion."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--round',type=Path,required=True)
    parser.add_argument('--case',type=Path,required=True)
    parser.add_argument('--label',default='initial_long_view_design_audit')
    args = parser.parse_args()
    run,case = args.round.resolve(),args.case.resolve()
    sys.path[:0] = [str(run/'frozen_source/depth_method'),str(run/'frozen_source/our_method')]
    from femto_dev.navigation import NativeAdapter,NativeFrame
    from femto_dev.stage2_nav3d import Nav3DPolicy
    from femto_dev.stage2_evidence import PersistentEvidenceMap
    from femto_dev.stage2_body import LayeredBodyChecker
    from femto_dev.stage2_slam import compose,inverse,relative
    from rgbnav.motion_lease import leased_motion_safe
    config = json.loads((case/'derived_config.json').read_text())
    settings = json.loads((run/'frozen_source/depth_method/config/femto_stage2_nav3d_v4.json').read_text())
    settings['views'].update(preturn_angles_rad=[.4,-.4,.8,-.8,1.2,-1.2,np.pi/2,-np.pi/2],
                             lookahead_s=4.,preemptive_distance_m=0.,one_view_budget_s=24.,soft_search_budget_s=8.)
    config['development']['stage2_navigation'] = settings
    class Graph:
        correction_revision = 0
        anchor_id = 0
        def update(self,d):
            self.correction_revision = d['correction_revision']
            self.map_from_odom = np.asarray(d['map_from_odom'])
            self.maps = np.asarray(d['keyframe_map_poses']).reshape(-1,3)
            self.odoms = np.asarray(d['keyframe_odom_poses']).reshape(-1,3)
            self.anchor_id = max(0,len(self.maps)-1)
        def source_pose(self,anchor,pose):
            return compose(inverse(self.map_from_odom),compose(self.maps[anchor],relative(self.odoms[anchor],pose)))
    graph = Graph()
    grid = PersistentEvidenceMap(config,graph)
    checker = LayeredBodyChecker(grid)
    adapter = NativeAdapter(config)
    decisions = [json.loads(line) for line in (case/'decisions.jsonl').read_text().splitlines()]
    handover = next(i for i,d in enumerate(decisions) if d['status']=='nav3d_brake_before_observation' and d.get('stage2_route') and d['stage2_route']['blocker'] is None)
    for index,d in enumerate(decisions[:handover+1]):
        graph.update(d['slam'])
        stamp = d['observation_time_s']
        pose = np.asarray(d['estimated_pose_se2'])
        frame = NativeFrame(np.asarray(Image.open(case/'rgb'/f'{index:06d}.png').convert('RGB')),
                            np.load(case/'depth_f32'/f'{index:06d}.npy'),stamp,stamp,stamp,index)
        grid.integrate(adapter.aligned_depth_grid(frame),pose)
        checker.anchor = None if d['prior_anchor_se2'] is None else np.asarray(d['prior_anchor_se2'])
    from femto_dev.stage2_lattice import route_waypoint
    import hashlib
    policy=Nav3DPolicy(config,'board');policy.checker=checker;policy.grid=grid
    policy.current_applied=np.asarray(d['receiver_applied_vw'])
    waypoint=route_waypoint(d['stage2_route'],pose)
    command=policy._toward(pose,waypoint)
    goal_state=d['stage2_exploration_departure'];goal=graph.source_pose(goal_state['anchor_id'],np.asarray(goal_state['goal']))
    horizon=min(settings['views']['lookahead_s'],np.linalg.norm(goal[:2]-pose[:2])/command[0])
    before=[hashlib.sha256(a.tobytes()).hexdigest() for a in (grid.free_at,grid.occupied,grid.seen)]
    long_ok,long_report=checker.motion(pose,command,settings['views']['lookahead_s'],details=True)
    bounded_ok,bounded_report=checker.motion(pose,command,horizon,details=True)
    lease=leased_motion_safe(checker,pose,policy.current_applied,command)
    after=[hashlib.sha256(a.tobytes()).hexdigest() for a in (grid.free_at,grid.occupied,grid.seen)]
    old_view=next((x['stage2_observation'] for x in decisions[handover:] if x['stage2_observation'] is not None),None)
    result=dict(scope='causal_old_r9_route_bounded_lookahead_counterfactual_not_native',source_sequence=handover,
        original_status=d['status'],original_route_has_blocker=d['stage2_route']['blocker'] is not None,
        original_route_expansions=d['stage2_route']['expansions'],original_search_elapsed_s=d['stage2_route']['elapsed_wall_s'],
        source_pose=pose.tolist(),selected_goal=goal.tolist(),certified_short_command=command.tolist(),
        original_lookahead_s=settings['views']['lookahead_s'],bounded_lookahead_s=horizon,
        original_lookahead_valid=bool(long_ok),original_rejection=checker.diagnostic(long_report) if long_report else None,
        bounded_lookahead_valid=bool(bounded_ok),native_lease_and_all_early_brakes_valid=bool(lease),
        initial_probes_already_free=None if old_view is None else sum(old_view['initial_free']),
        initial_probes_already_occupied=None if old_view is None else sum(old_view['initial_occupied']),
        initial_probe_count=None if old_view is None else len(old_view['probes']),
        causal_map_statistics_match_source={k:bool(np.isclose(grid.stats[k],d['map'][k])) for k in
            ['revision','memory_qualified_free_voxels','occupied_columns','map_rebuilds','pose_budget_m']},
        measured_map_arrays_unchanged=before==after,future_frames_or_GT_inputs=False,new_native_executions=0)
    result['passed']=not long_ok and bounded_ok and lease and before==after and all(result['causal_map_statistics_match_source'].values())
    (run/(args.label+'.json')).write_text(json.dumps(result,indent=2)+'\n')
    print({k:v for k,v in result.items() if k!='original_rejection'},flush=True)
    if not result['passed']:raise SystemExit(1)

if __name__=='__main__':main()
