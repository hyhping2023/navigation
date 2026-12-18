"""Read-only causal R49 map queries; no GT, future frames or native motion."""
import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'depth_method'),str(ROOT/'our_method')]
from femto_dev.navigation import NativeFrame,NativeAdapter
from femto_dev.stage2_evidence import PersistentEvidenceMap,DepthSource
from femto_dev.stage2_slam import compose,inverse,relative,KeyframeSLAM
from femto_dev.stage2_body import LayeredBodyChecker
from femto_dev.stage2_nav3d import Nav3DPolicy
from femto_dev.stage2_lattice import BodyLatticePlanner,route_waypoint
from femto_dev.stage2_live_view import CurrentFrameView
from rgbdnav.contracts import transform


def classify(grid,points,masks,circle):
    records=[];half=np.array([grid.resolution/8]*2+[grid.z_resolution/4])
    offsets=np.array([[a,b,c] for a in [-1,1] for b in [-1,1] for c in [-1,1]])*half
    for point in points:
        counts=Counter();proved=[]
        for stamp,budget,seq,camera_from_map,depth in grid.archive:
            if grid.time-stamp>grid.dev['static_memory_max_s'] or grid.pose_budget-budget>grid.dev['static_pose_budget_m']:
                counts['ineligible_source']+=1;continue
            optical=transform(point+offsets,camera_from_map);z=optical[:,2]
            if z.min()<grid.camera['depth_min_m']:
                counts['behind_or_inside_minimum_range']+=1;continue
            if z.max()>grid.p['integration_max_depth_m']:
                counts['beyond_mapping_range']+=1;continue
            k=np.array(grid.camera['K']);uv=optical[:,:2]/z[:,None]*np.diag(k)[:2]+k[:2,2]-grid.camera['pixel_center_offset']
            if (uv.min(0)<0).any() or (uv.max(0)>np.array(depth.shape[::-1])-1).any():
                counts['outside_depth_field_of_view']+=1;continue
            low=np.floor(uv.min(0)).astype(int);high=np.ceil(uv.max(0)).astype(int)
            patch=depth[low[1]:high[1]+1,low[0]:high[0]+1];v=float(patch.min());mx=float(patch.max())
            if not np.isfinite(patch).all() or v<grid.camera['depth_min_m'] or mx>grid.camera['depth_max_m']:
                area=np.s_[low[1]:high[1]+1,low[0]:high[0]+1]
                own,raw_invalid=masks[seq]
                cause=('outside_circular_depth_mask' if not circle[area].all() else
                    'matching_robot_return_filtered' if own[area].any() else
                    'invalid_raw_depth_pixel' if raw_invalid[area].any() else 'other_invalid_depth')
                counts[cause]+=1;continue
            error=grid.p['depth_error_constant_m']+grid.p['depth_error_quadratic_m']*v*v
            if v-error<=z.max():counts['return_not_behind_whole_box']+=1;continue
            counts['whole_box_proved']+=1;proved.append(int(seq))
        records.append(dict(point=point.tolist(),sources=dict(counts),proved_sequences=proved))
    return records


def audit(case,sequence,candidate):
    rows=[json.loads(s) for s in (case/'decisions.jsonl').read_text().splitlines()];row=rows[sequence];data=row['slam']
    class Graph:
        correction_revision=data['correction_revision'];anchor_id=max(0,data['keyframes']-1)
        def source_pose(self,anchor,pose):
            return compose(inverse(data['map_from_odom']),compose(data['keyframe_map_poses'][anchor],relative(data['keyframe_odom_poses'][anchor],pose)))
    config=json.loads((case/'derived_config.json').read_text());adapter=NativeAdapter(config);grid=PersistentEvidenceMap(config,Graph())
    source_hash=hashlib.sha256();blank=np.zeros((720,1280,3),np.uint8);masks={}
    def remember_masks(i,depth):
        own=np.isfinite(adapter.self_depth)&np.isfinite(depth)&(np.abs(depth-adapter.self_depth)<=config['development']['self_depth_match_tolerance_m'])
        invalid=~np.isfinite(depth)|(depth<grid.camera['depth_min_m'])|(depth>grid.camera['depth_max_m'])
        masks[i]=(own,invalid)
    for i in range(sequence):
        path=case/'depth_f32'/f'{i:06d}.npy';source_hash.update(hashlib.sha256(path.read_bytes()).digest())
        stamp=rows[i]['observation_time_s'];raw=NativeFrame(blank,np.load(path),stamp,stamp,stamp,i)
        remember_masks(i,raw.depth_m)
        z=adapter.aligned_depth_grid(raw).depth_m;z.setflags(write=False)
        grid.sources.append(DepthSource(stamp,i,max(0,rows[i]['slam']['keyframes']-1),np.asarray(rows[i]['estimated_pose_se2']),z))
    grid.applied_correction_revision=Graph.correction_revision-1
    rgb=np.asarray(Image.open(case/'rgb'/f'{sequence:06d}.png').convert('RGB'));stamp=row['observation_time_s']
    raw=NativeFrame(rgb,np.load(case/'depth_f32'/f'{sequence:06d}.npy'),stamp,stamp,stamp,sequence)
    remember_masks(sequence,raw.depth_m)
    aligned=adapter.aligned_depth_grid(raw);pose=np.array(row['estimated_pose_se2']);grid.integrate(aligned,pose)
    checker=LayeredBodyChecker(grid);checker.anchor=np.array(row['prior_anchor_se2'])
    policy=Nav3DPolicy.__new__(Nav3DPolicy);policy.grid=grid;policy.checker=checker;policy.settings=config['development']['stage2_navigation']
    policy.current_applied=np.array(row['receiver_applied_vw']);policy.blocker=None
    if row['stage2_route'] is not None:
        goal=np.array(row['stage2_route']['query_goal_se2'])
    else:
        state=row['stage2_semantic_search']['state'];goal=Graph().source_pose(state['anchor_id'],np.array(state['goal']))
    extractor=KeyframeSLAM(config,adapter);extractor.native_frame=raw;extractor.aligned_depth_current=aligned.depth_m
    live=CurrentFrameView.capture(grid,extractor,adapter,policy.settings['localization_views'])
    checks=[]
    for speed in [.06,.12]:
        for distance in [.048,.12,.18,.24,.36,.60]:
            start=time.perf_counter();ok,report=checker.motion(pose,[speed,0.],distance/speed,details=True)
            checks.append(dict(speed_m_s=speed,length_m=distance,valid=bool(ok),wall_s=time.perf_counter()-start,
                rejection=None if report is None else checker.diagnostic(report)))
    variants=[]
    for label,settings in [('r49',deepcopy(policy.settings)),('r50',candidate)]:
        config['development']['stage2_navigation']=settings;policy.settings=settings
        planner=BodyLatticePlanner(config);planner.start_motion_predicate=lambda q,c,d:live.path_support(q,[(c,min(d,.4))])>=settings['localization_views']['minimum_support']
        started=time.perf_counter();route=planner.route(checker,pose,goal,require_yaw=False)
        waypoint=route_waypoint(route,pose);command=None if waypoint is None else policy._toward(pose,waypoint)
        policy.route=route;policy.next_optional_observation_s=0.;policy.view_count=row['stage2_observation_count'];policy.view_total_s=row['stage2_observation_elapsed_s']
        interruptions=[]
        policy._begin_observation=lambda *a,**k:interruptions.append(a[4]) or np.zeros(2)
        guarded=None if command is None else policy._guard_exploration_prefix(SimpleNamespace(time_s=stamp),pose,True,goal,command,True)
        variants.append(dict(label=label,route=route,waypoint=None if waypoint is None else waypoint.tolist(),
            command=None if command is None else command.tolist(),guarded_command=None if guarded is None else guarded.tolist(),
            optional_observation_interruptions=interruptions,
            current_view_support=None if command is None else float(live.path_support(pose,[(command,.4)])),
            current_sweep_and_all_native_brakes_passed=False if command is None else bool(policy._gate(pose,command)),
            comparison_wall_s=time.perf_counter()-started))
    blocker=row.get('blocking_volume');points=np.array([] if not blocker else blocker.get('missing_xyz',[])).reshape(-1,3)
    return dict(case=case.name,sequence=sequence,source_time_s=stamp,source_depth_sha256_chain=source_hash.hexdigest(),
        decisions_sha256=hashlib.sha256((case/'decisions.jsonl').read_bytes()).hexdigest(),
        reconstructed_pose_budget_m=grid.pose_budget,logged_pose_budget_m=row['map']['pose_budget_m'],
        nominal_budget_matches=bool(abs(grid.pose_budget-row['map']['pose_budget_m'])<1e-8),
        causal_source_count=len(grid.sources),historical_free_projection_is_lazy=grid.lazy_history_active,
        queries=checks,variants=variants,original_blocker_source_diagnosis=classify(grid,points,masks,adapter.circle),
        timing_scope='warm_same_map_ordered_queries_not_native_or_controlled_speed_benchmark')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--case',type=Path,required=True)
    parser.add_argument('--sequence',type=int,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();candidate=json.loads((ROOT/'depth_method/config/femto_stage2_nav3d_r50.json').read_text())
    record=audit(args.case,args.sequence,candidate)
    record.update(scope='causal_recorded_RGBD_queries_not_new_navigation',new_native_executions=0,GT_or_future_frames_used=False)
    args.output.write_text(json.dumps(record,indent=2)+'\n');print(json.dumps({k:v for k,v in record.items() if k not in ['queries','variants','original_blocker_source_diagnosis']}),flush=True)
    print(json.dumps([dict(label=v['label'],progress=v['route']['progress_m'],command=v['command'],guarded=v['guarded_command'],brakes=v['current_sweep_and_all_native_brakes_passed']) for v in record['variants']]),flush=True)


if __name__=='__main__':main()
