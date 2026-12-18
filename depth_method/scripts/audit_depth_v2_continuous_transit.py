"""Causal old observations: certify an alternative continuous first command."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'depth_method'),str(ROOT/'our_method'),str(ROOT/'depth_method/scripts')]
from femto_dev.stage2_nav3d import load_nav3d
from femto_dev.navigation import NativeAdapter,NativeFrame
from femto_dev.stage2_slam import KeyframeSLAM
from femto_dev.stage2_live_view import CurrentFrameView
from rgbd_v2.continuous_transit import ContinuousTransit
from rgbd_v2.plane_navigation import TwoPlaneMap,TwoPlaneChecker
from rgbd_v2.planner_adapter import RoutePlannerAdapter
from rgbd_v2.policy import DepthV2Policy
from experiment_depth_v2_surface_slices import filtered_depth
from run_depth_v2_two_plane import LoggedGraph


def run(output):
    config=load_nav3d(ROOT/'depth_method/config/femto_depth_v2_continuous_transit_v1.json')
    nav=config['development']['stage2_navigation'];results=[];source_hashes={}
    selected={'door_cold_start_05':[1070,1082,1200],
              'workarea_random_cold_start_06':[703,706,800]}
    total=0
    for name,sequences in selected.items():
        folder=ROOT/'depth_method/outputs/depth_v2_surface_slices_20261103_v1/run_v1/native'/name
        rows=[json.loads(l) for l in (folder/'decisions.jsonl').open()]
        source_hashes[str((folder/'decisions.jsonl').relative_to(ROOT))]=hashlib.sha256((folder/'decisions.jsonl').read_bytes()).hexdigest()
        graph=LoggedGraph();grid=TwoPlaneMap(config,graph);adapter=NativeAdapter(config)
        for row in rows:
            seq=row['observation_sequence']
            if seq>max(sequences):break
            graph.update(row['slam'])
            if not row['tracking']['tracked']:continue
            depth_path=folder/'depth_f32'/f'{seq:06d}.npy'
            depth=filtered_depth(depth_path,config)
            pose=np.array(row['estimated_pose_se2']);stamp=row['observation_time_s']
            grid.integrate(SimpleNamespace(depth_m=depth,time_s=stamp,sequence=seq),pose)
            total+=1
            if seq not in sequences:continue
            checker=TwoPlaneChecker(grid,nav['depth_v2']);checker.anchor=np.array(row['prior_anchor_se2'])
            raw=NativeFrame(np.asarray(Image.open(folder/'rgb'/f'{seq:06d}.png').convert('RGB')),
                np.load(depth_path),stamp,stamp,stamp,seq)
            odom=KeyframeSLAM(config,adapter);odom.native_frame=raw
            odom.aligned_depth_current=adapter.aligned_depth_grid(raw).depth_m
            live=CurrentFrameView.capture(grid,odom,adapter,nav['localization_views'])
            policy=DepthV2Policy.__new__(DepthV2Policy)
            policy.checker=checker;policy.current_applied=np.array(row['receiver_applied_vw']);policy.stage=2;policy.blocker=None
            goal=np.array(row['action_goal_assessment']['planning_goal_se2'])
            planner=RoutePlannerAdapter(config)
            planner.start_motion_predicate=lambda q,c,d:live is not None and live.path_support(q,[(c,min(d,.4))])>=nav['localization_views']['minimum_support']
            route=planner.route(checker,pose,goal,False)
            transit=ContinuousTransit(nav['depth_v2']['continuous_transit'])
            began=transit.begin(route,pose,goal,'target_approach',goal,stamp,seq,grid.geometry_epoch)
            attempts=[]
            def certify(command):
                support=0. if live is None else live.path_support(pose,[(command,.4)])
                geometric=bool(policy._gate(pose,command))
                attempts.append(dict(command=command.tolist(),current_localization_support=float(support),
                    sweep_and_all_native_brakes=geometric))
                return support>=nav['localization_views']['minimum_support'] and geometric
            command=transit.command(pose,stamp,seq,False,certify) if began else None
            result=dict(case=name,sequence=seq,source_time_s=stamp,old_command=row['command_vw'],
                new_command=None if command is None else command.tolist(),committed=began,
                proposed_route_complete=route['complete'],attempts=attempts,diagnostic=transit.last)
            results.append(result)
            print(json.dumps(result,ensure_ascii=False),flush=True)
    record=dict(scope='causal_old_timeline_single_command_counterfactual_not_navigation',
        input_frames=total,queries=results,source_sha256=source_hashes,GT_input=False,
        future_observations_used=False,new_native_executions=0)
    output.write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args().output)
