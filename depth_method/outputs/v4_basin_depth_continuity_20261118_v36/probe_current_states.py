"""Actual source470 and later observed frames only; no commands or new model."""
import json,sys,numpy as np
from pathlib import Path
from PIL import Image
O=Path(__file__).resolve().parent;R=O.parents[2];C=R/'depth_method/candidates/rgbd-v4-target-centered-v36';CASE=R/'classroom_scene/evaluations/kitchen20_sim62_sink03_v35_local_20261118_r1/runs/kitchen20_03'
sys.path[:0]=[str(C/'source/depth_method'),str(C/'source/our_method')]
from rgbd_v4.basin_depth_policy import BasinDepthContinuityPolicy
from rgbd_v4.basin_arrival import basin_arrival
from rgbd_v4.basin_plane import fit_basin_orientation
from rgbd_v4.associated_surface import SurfaceMeasurement,associated_points
from rgbd_v4.target import world_points,base_points
from femto_dev.stage2_slam import compose,inverse,relative
from femto_dev.navigation import NativeFrame
from rgbdnav.contracts import transform
class Graph:
 def update(self,row):
  d=row['slam'];self.map_from_odom=np.asarray(d['map_from_odom']);self.maps=np.asarray(d['keyframe_map_poses']).reshape(-1,3);self.odoms=np.asarray(d['keyframe_odom_poses']).reshape(-1,3);self.anchor_id=len(self.maps)-1
 def source_pose(self,a,p):return compose(inverse(self.map_from_odom),compose(self.maps[a],relative(self.odoms[a],p)))
rows={r['observation_sequence']:r for r in map(json.loads,(CASE/'decisions.jsonl').open())}
cfg=json.loads((CASE/'derived_config.json').read_text().replace('dev-v35','dev-v36'));p=BasinDepthContinuityPolicy(cfg,'sink');graph=Graph();graph.update(rows[470]);p.target.odometry=graph
def frame(s):return NativeFrame(np.array(Image.open(CASE/'rgb'/f'{s:06d}.png').convert('RGB')),np.load(CASE/'depth_f32'/f'{s:06d}.npy'),s/10,s/10,s/10,s)
try:
 f=frame(470);pose=np.asarray(rows[470]['estimated_pose_se2'])
 with np.load(CASE/'inference/000470.response.npz') as z:ds=[dict(mask=m,score=float(s)) for m,s in zip(z['masks'],z['scores'])]
 ds=[dict(d,mask=p.target._prepare_observation(d['mask'],f,pose)[1]) for d in ds]
 measurement=SurfaceMeasurement(cfg,'sink',p.adapter,graph);assert measurement.update_native(f,pose,ds)
 p.target.update_native(f,pose,ds)
 source=measurement.surface_source;model=fit_basin_orientation(source['points'],p.op['edge_max_residual_m'],p.v4['minimum_depth_points'])
 assert p.target.install_front_reference(model,source) is not None
 support=source['points'][np.abs((source['points']-model['point'])@model['normal'])<=p.op['edge_max_residual_m']]
 out=[]
 for s in [700,716,735,760,800,839]:
  if s not in rows:continue
  r=rows[s];graph.update(r);pose=np.asarray(r['estimated_pose_se2']);f=frame(s)
  seeds=base_points(world_points(support,graph.source_pose(source['anchor'],source['pose'])),pose)
  _,cloud,_,_,_,uv,inside=p.adapter.project(f);points=transform(cloud,p.target.extrinsic);points=points[np.isfinite(points).all(axis=1)]
  matched=associated_points(points,seeds,p.op['region_update_limit_m'])
  old=r['v4']['live_target'];p.target.identity_sequence=old.get('identity_source_sequence');p.target.identity_seen_s=r['observation_time_s']-old.get('identity_age_s',0.)
  live=p.target.live_with_depth(f,pose);eligible=basin_arrival(live,r['v4']['range'],p.v4,p.v4['transit_memory_s'])['eligible']
  out.append(dict(new_live_valid=live['valid'],new_identity_kind=live.get('identity_source_kind'),new_identity_source=live.get('identity_source_sequence'),original_semantic_source=live.get('semantic_identity'),new_arrival_predicate_only=eligible,sequence=s,time_s=s/10,current_depth_supported_points=len(matched),original_minimum_points=p.v4['minimum_depth_points'],semantic_identity_age_s=r['v4'].get('live_target',{}).get('identity_age_s'),controller_status=r['status'],physical_commands_executed_by_probe=0))
 v=dict(scope='Actual paused-run data component probe, not new navigation outcome',source_sequence=470,source_time_s=47.,seed_points=len(support),maximum_3d_distance_m=p.op['region_update_limit_m'],results=out,new_model_calls=0,new_navigation_runs=0,geometry_timestamp_restamped=False,GT_policy_input=False)
 (O/'current_state_probe.json').write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n');print(json.dumps(v))
finally:p.shutdown()
