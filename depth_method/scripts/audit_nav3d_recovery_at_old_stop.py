"""Evaluate the recovery policy on causal maps at the old door-05 stops.

This is a counterfactual engineering check, not a new navigation trajectory.
Only already observed RGB-D, logged RGB-D poses and their graph corrections
are used. Independent evaluation states are never read.
"""
import argparse
import json
from pathlib import Path
import sys
import pickle
from types import SimpleNamespace
import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--round',type=Path,required=True)
    parser.add_argument('--case',type=Path,required=True)
    parser.add_argument('--sequence',type=int,action='append')
    args = parser.parse_args()
    folder,run = args.case.resolve(),args.round.resolve()
    sys.path[:0] = [str(run/'frozen_source/depth_method'),str(run/'frozen_source/our_method')]
    from femto_dev.navigation import NativeAdapter,NativeFrame
    from femto_dev.stage2_nav3d import Nav3DPolicy
    from femto_dev.stage2_evidence import PersistentEvidenceMap
    from femto_dev.stage2_body import LayeredBodyChecker
    from femto_dev.stage2_slam import compose,inverse,relative
    from rgbnav.motion_lease import leased_motion_safe

    config = json.loads((folder/'derived_config.json').read_text())
    config['development']['stage2_navigation'] = json.loads(
        (run/'frozen_source/depth_method/config/femto_stage2_nav3d_v4.json').read_text())
    class Graph:
        correction_revision = 0
        anchor_id = 0
        def update(self,data):
            self.correction_revision = data['correction_revision']
            self.map_from_odom = np.asarray(data['map_from_odom'])
            self.maps = np.asarray(data['keyframe_map_poses']).reshape(-1,3)
            self.odoms = np.asarray(data['keyframe_odom_poses']).reshape(-1,3)
            self.anchor_id = max(0,len(self.maps)-1)
        def source_pose(self,anchor,pose):
            return compose(inverse(self.map_from_odom),compose(self.maps[anchor],relative(self.odoms[anchor],pose)))
    graph = Graph()
    grid = PersistentEvidenceMap(config,graph)
    checker = LayeredBodyChecker(grid)
    adapter = NativeAdapter(config)
    decisions = [json.loads(line) for line in (folder/'decisions.jsonl').read_text().splitlines()]
    records = []
    for index,d in enumerate(decisions):
        graph.update(d['slam'])
        pose = np.asarray(d['estimated_pose_se2'])
        stamp = d['observation_time_s']
        if d['tracking']['tracked']:
            rgb = np.asarray(Image.open(folder/'rgb'/f'{index:06d}.png').convert('RGB'))
            depth = np.load(folder/'depth_f32'/f'{index:06d}.npy')
            grid.integrate(adapter.aligned_depth_grid(NativeFrame(rgb,depth,stamp,stamp,stamp,index)),pose)
        checker.anchor = None if d['prior_anchor_se2'] is None else np.asarray(d['prior_anchor_se2'])
        if index not in (args.sequence or [215,218,295]):
            continue
        policy = Nav3DPolicy(config,'board')
        policy.grid,policy.checker = grid,checker
        policy.stage = 2
        policy.route = d['stage2_route']
        policy.route_time = stamp
        exploration = policy._exploration_goals(pose)
        policy.route_goal = exploration[0].copy()
        policy.last_view_pose = np.asarray(decisions[181]['estimated_pose_se2'])
        policy.last_progress_s,policy.last_progress_pose = stamp,pose.copy()
        policy.current_applied = np.asarray(d['receiver_applied_vw'])
        command = policy._travel(SimpleNamespace(time_s=stamp,sequence=index),pose,index!=215)
        valid = bool(command.any() and leased_motion_safe(checker,pose,policy.current_applied,command))
        record = dict(sequence=index,original_status=d['status'],new_status=policy.status,
                      command_vw=command.tolist(),new_command_passes_all_early_brakes=valid,
                      observation=policy.view,search=policy.observation_planner.last_search)
        micro = []
        for speed in [.025,.015,.008]:
            for rate in [0.,.12,-.12,.25,-.25,.4,-.4]:
                candidate = np.array([speed,rate])
                if policy._gate(pose,candidate):
                    micro.append(candidate.tolist())
        record['certified_micro_prefixes'] = micro
        record['exploration_goal_candidates'] = [goal.tolist() for goal in exploration]
        records.append(record)
        print(json.dumps({k:v for k,v in record.items() if k!='observation'}),flush=True)
    with np.load(folder/'final_voxel_map.npz') as archived:
        same = {k:bool(np.array_equal(getattr(grid,k),archived[k]))
                for k in ['free_at','occupied','seen','source_budget','current_pose']}
    result = dict(scope='counterfactual_engineering_recovery_not_native_navigation',
                  passed=all(same.values()) and all(
                      r['new_command_passes_all_early_brakes'] if any(r['command_vw']) else
                      r['new_status']=='nav3d_brake_before_observation' for r in records),
                  frames=records,final_map_arrays_match_original=same,
                  GT_or_future_policy_inputs=False,new_native_executions=0)
    # Internal read-only diagnostic cache. It is never a navigation initial
    # map: native cold starts still rebuild from their own new observations.
    grid.slam = None
    grid.rectangle_cache.filters.clear()
    grid.fine_free,grid.fine_rejected = {},{}
    with (run/'diagnostic_static_query_cache.pkl').open('wb') as target:
        pickle.dump(grid,target,protocol=5)
    result['static_query_cache_scope'] = 'end-of-recording_diagnostic_queries_only_not_navigation_initialization'
    (run/'old_stop_counterfactual.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    if not result['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
