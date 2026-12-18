"""Independent raw-cloud validation of every depth identity used by navigation."""
import json,math
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree


def validate_depth_sources(case,config,rows):
 from femto_dev.navigation import NativeFrame
 from femto_dev.stage2_slam import compose,inverse,relative
 from rgbd_v4.target import world_points,base_points
 from rgbd_v4.basin_depth_policy import BasinDepthContinuityPolicy
 from rgbd_v4.task_region import workarea_mask
 from rgbdnav.contracts import transform
 case=Path(case);by={r['observation_sequence']:r for r in rows};p=BasinDepthContinuityPolicy(config,'sink')
 issues=[];proof=[];cache={}
 def require(ok,reason,seq):
  if not ok:issues.append(dict(sequence=seq,reason=reason))
 def frame(seq):
  stamp=by[seq]['observation_time_s'];return NativeFrame(np.array(Image.open(case/'rgb'/f'{seq:06d}.png').convert('RGB')),np.load(case/'depth_f32'/f'{seq:06d}.npy'),stamp,stamp,stamp,seq)
 try:
  for r in rows:
   live=r['v4'].get('live_target',{});w=live.get('current_depth_continuity',{})
   if live.get('identity_source_kind')!='current_registered_depth_on_original_basin_surface' or not live.get('valid'):continue
   seq=w['sequence'];geometry=w['geometry_source_sequence'];key=(seq,geometry)
   if any(t['source_sequence']==seq and t['geometry_source_sequence']==geometry for t in proof):continue
   require(seq<=r['observation_sequence'] and seq in by and geometry in by,'causal_actual_source_ids',seq)
   require(live['identity_source_sequence']==seq and by[seq]['goal_category']=='sink','same_goal_depth_identity',seq)
   require(w['time_s']==by[seq]['observation_time_s'],'actual_depth_capture_time',seq)
   require(not w['semantic_timestamp_restamped'] and not w['geometry_timestamp_restamped'],'no_restamp',seq)
   if geometry not in cache:
    src=by[geometry];anchor=len(np.asarray(src['slam']['keyframe_map_poses']).reshape(-1,3))-1;source_pose=np.asarray(src['estimated_pose_se2'])
    observer=next(row for row in rows if any(e['event']=='basin_front_center_observed' and e['source_sequence']==geometry for e in row['v4']['transfer_observation']['events']))
    event=next(e for e in observer['v4']['transfer_observation']['events'] if e['event']=='basin_front_center_observed' and e['source_sequence']==geometry)
    plane=next(e for e in observer['v4']['transfer_observation']['events'] if e['event']=='basin_parking_orientation_observed' and e['source_sequence']==geometry)
    f=frame(geometry);_,cloud,_,_,_,uv,inside=p.adapter.project(f);ids=np.flatnonzero(inside);pixels=np.rint(uv[inside]).astype(int)
    masks=np.load(case/'inference'/f'{geometry:06d}.response.npz')['masks'];rawmask=np.zeros(f.rgb.shape[:2],bool)
    for mask in masks:rawmask|=workarea_mask(mask,'sink')
    points=transform(cloud,p.target.extrinsic)[ids[rawmask[pixels[:,1],pixels[:,0]]]];points=points[np.isfinite(points).all(axis=1)]
    center=np.asarray(event['point_base']);normal=np.asarray(plane['normal_base']);lo,hi=event['sampled_height_bounds_m']
    seeds=points[(np.abs((points-center)@normal)<=p.op['edge_max_residual_m']+1e-9)&(points[:,2]>=lo-1e-9)&(points[:,2]<=hi+1e-9)]
    require(len(seeds)>=p.v4['minimum_depth_points'],'original_complete_basin_actual_mask_depth_samples',seq)
    cache[geometry]=(anchor,source_pose,seeds,center)
   anchor,source_pose,seeds,center=cache[geometry];d=by[seq]['slam'];maps=np.asarray(d['keyframe_map_poses']).reshape(-1,3);odoms=np.asarray(d['keyframe_odom_poses']).reshape(-1,3)
   corrected=compose(inverse(np.asarray(d['map_from_odom'])),compose(maps[anchor],relative(odoms[anchor],source_pose)))
   pose=np.asarray(by[seq]['estimated_pose_se2']);current_seeds=base_points(world_points(seeds,corrected),pose)
   f=frame(seq);_,cloud,_,_,_,_,_=p.adapter.project(f);current=transform(cloud,p.target.extrinsic);current=current[np.isfinite(current).all(axis=1)]
   tolerance=p.op['region_update_limit_m'];dist=cKDTree(current_seeds).query(current,k=1,distance_upper_bound=tolerance)[0];count=int(np.isfinite(dist).sum())
   require(count>=p.v4['minimum_depth_points'] and w['matched_depth_points']>=p.v4['minimum_depth_points'],'current_raw_depth_matches_original_surface',seq)
   require(w['maximum_3d_distance_m']==tolerance and w['minimum_depth_points']==p.v4['minimum_depth_points'],'original_association_limits',seq)
   proof.append(dict(source_sequence=seq,source_time_s=w['time_s'],geometry_source_sequence=geometry,
    semantic_source_sequence=w['semantic_source_sequence'],semantic_source_age_s=w['semantic_source_age_s'],
    independently_matched_raw_depth_points=count,reported_matched_points=w['matched_depth_points'],
    independent_source_seeds=len(seeds),threshold_m=tolerance,body_motion_authority=False))
 finally:p.shutdown()
 result=dict(passed=not issues,scope='All actual depth-continuity witnesses independently reprojected from original masked source and current raw float depth; no future frames orGT',witnesses=proof,witness_count=len(proof),issues=issues,commands_modified=0,geometry_or_semantic_timestamps_renewed=False)
 (case/'depth_continuity_validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
 if issues:raise AssertionError(issues)
 return result
