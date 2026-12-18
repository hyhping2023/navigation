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
    handover = next(i for i,d in enumerate(decisions) if d['stage']==2)
    for index,d in enumerate(decisions[:handover+1]):
        graph.update(d['slam'])
        stamp = d['observation_time_s']
        pose = np.asarray(d['estimated_pose_se2'])
        frame = NativeFrame(np.asarray(Image.open(case/'rgb'/f'{index:06d}.png').convert('RGB')),
                            np.load(case/'depth_f32'/f'{index:06d}.npy'),stamp,stamp,stamp,index)
        grid.integrate(adapter.aligned_depth_grid(frame),pose)
        checker.anchor = None if d['prior_anchor_se2'] is None else np.asarray(d['prior_anchor_se2'])
    policy = Nav3DPolicy(config,'board')
    policy.grid,policy.checker = grid,checker
    policy.stage = 2
    policy.current_applied = np.asarray(d['receiver_applied_vw'])
    before = grid.free_at.copy(),grid.occupied.copy()
    command = policy._travel(SimpleNamespace(time_s=stamp,sequence=handover),pose,True)
    safe = bool(command.any() and leased_motion_safe(checker,pose,policy.current_applied,command))
    from femto_dev import stage2_views3d as views
    probes = policy.observation_planner.probes(checker,policy.blocker,pose)
    delta = probes[:,:2].mean(axis=0)-pose[:2] if len(probes) else np.array([1.,0.])
    direction = delta/max(np.linalg.norm(delta),1e-9)
    left = np.array([-direction[1],direction[0]])
    original_visibility = views.potential_visibility
    def lateral_visibility(g,q,points):
        if np.array_equal(np.asarray(q),pose) or abs((q[:2]-pose[:2])@left)>=.15:
            return original_visibility(g,q,points)
        return np.zeros(len(points),bool)
    views.potential_visibility = lateral_visibility
    try:
        lateral = policy.observation_planner.select(checker,pose,probes,[],policy._gate,allow_diagnostic=False)
    finally:
        views.potential_visibility = original_visibility
    stats_match = {key:bool(np.isclose(grid.stats[key],d['map'][key])) for key in
                   ['revision','memory_qualified_free_voxels','occupied_columns','map_rebuilds','pose_budget_m']}
    result = dict(scope='first_handover_long_baseline_view_design_only_not_native',
        source_sequence=handover,time_s=stamp,status=policy.status,command=command.tolist(),
        command_passes_all_early_brakes=safe,view=policy.view,search=policy.observation_planner.last_search,
        lateral_only_view=lateral,minimum_lateral_baseline_m=.15,
        blocker=policy.blocker,settings=settings['views'],
        causal_map_statistics_match_source=stats_match,
        future_frames_or_GT_inputs=False,native_executions=0,
        map_unchanged=np.array_equal(before[0],grid.free_at) and np.array_equal(before[1],grid.occupied))
    (run/(args.label+'.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['view','blocker','settings']}),flush=True)
    if policy.view:
        print(json.dumps({k:policy.view[k] for k in ['pose','commands','predicted_gain','predicted_blocker_gain','predicted_context_gain']}),flush=True)


if __name__=='__main__':
    main()
