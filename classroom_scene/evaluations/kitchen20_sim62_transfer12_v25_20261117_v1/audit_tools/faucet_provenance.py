"""Recompute faucet depth/instance and current body-source authority."""
import json,numpy as np
from functools import lru_cache
from rgbdnav.contracts import transform

class FaucetProof:
 def __init__(self,parent):
  self.p=parent;self.rows=parent.rows;self.case=parent.case;self.adapter=parent.adapter;self.config=parent.config;self.details={}
  self.calibrations={}
  for r in self.rows.values():
   cal=(r['v4']['target_track'].get('faucet_anchor') or {}).get('calibration')
   if cal is not None:self.calibrations.setdefault(r['leg'],cal)
 @lru_cache(None)
 def data(self,seq):
  with np.load(self.case/'inference'/f'{seq:06d}.response.npz') as a:return {k:a[k].copy() for k in a.files}
 def faucet(self,seq,require_complete=True):
  from rgbd_v4.target import world_points
  from rgbd_v4.view_refresh_track import ViewRegionTrack
  from rgbd_v4.faucet_track import FaucetRegionTrack
  r=self.rows[seq];cal=self.calibrations.get(r['leg']);checks={}
  if cal is None:return False
  g=self.p.graph(seq);frame=self.p.frame(seq);pose=np.array(r['estimated_pose_se2'])
  t=FaucetRegionTrack(self.config,'sink',self.adapter,g);d=self.data(seq)
  t.identity_landmarks=(seq,frame.time_s,[dict(mask=m,score=float(s),label='faucet') for m,s in zip(d['identity_landmark_masks'],d['identity_landmark_scores'])])
  items=t._measure_faucets(frame,pose)
  corrected=g.source_pose(cal['anchor'],np.array(cal['pose']));expected=world_points(np.array(cal['faucet_point'])[None,:],corrected)[0]
  nav=self.config['development']['stage2_navigation'];radius=nav['v4']['instance_association_radius_m'];height=nav['operable']['region_update_limit_m']
  matches=[i for i in items if i['world'] is not None and np.linalg.norm(i['world'][:2]-expected[:2])<=radius and abs(i['world'][2]-expected[2])<=height]
  passed=len(matches)==1 and (not require_complete or matches[0]['bounds']['complete_view'])
  self.details.setdefault(seq,{}).update(faucet=dict(passed=bool(passed),complete_required=require_complete,calibration_sequence=cal['sequence'],metric_matches=len(matches),
   candidates=[dict(bounds=i['bounds'],depth_points=i['points'],world=None if i['world'] is None else i['world'].tolist()) for i in items]))
  return bool(passed)
 @lru_cache(None)
 def complete_body(self,seq):
  from rgbd_v4.associated_surface import SurfaceMeasurement
  r=self.rows[seq];d=self.data(seq);e=json.loads(str(d['identity_evidence_json'].item()));result=[]
  for i,(m,s) in enumerate(zip(d['masks'],d['scores'])):
   if not self.p.raw_complete(m) or not e[i]:continue
   measure=SurfaceMeasurement(self.config,'sink',self.adapter,self.p.graph(seq))
   detection=dict(mask=m,score=float(s),identity_evidence=e[i],identity_part_mask=d['identity_part_masks'][i])
   if measure.update_native(self.p.frame(seq),np.array(r['estimated_pose_se2']),[detection]):result.append(measure.surface_source)
  return result
 def surface(self,seq):
  from rgbd_v4.target import world_points,base_points
  from rgbd_v4.associated_surface import associated_points
  r=self.rows[seq];cal=self.calibrations.get(r['leg'])
  if not cal or not self.faucet(seq,False):return False
  if self.complete_body(seq):
   self.details.setdefault(seq,{})['body']=dict(passed=True,reason='same_frame_complete_depth_verified_basin_faucet_pair');return True
  refs=[]
  for s in sorted(self.rows):
   if s>seq:break
   if self.rows[s]['leg']==r['leg'] and (self.case/'inference'/f'{s:06d}.response.npz').exists():
    full=self.complete_body(s)
    if full:refs=full
  if not refs:return False
  f=self.p.frame(seq);_,cloud,_,_,_,uv,inside=self.adapter.project(f);ids=np.flatnonzero(inside);pixels=np.rint(uv[inside]).astype(int)
  from rgbdnav.contracts import base_from_optical
  masks=[m for m,s in self.p.masks(seq) if s>=self.config['perception']['threshold']]
  if not masks:return False
  support=np.logical_or.reduce(masks);points=transform(cloud,base_from_optical(self.config['camera']))[ids[support[pixels[:,1],pixels[:,0]]]]
  ref=refs[0];corrected=self.p.graph(seq).source_pose(ref['anchor'],ref['pose']);seeds=base_points(world_points(ref['points'],corrected),np.array(r['estimated_pose_se2']))
  selected=associated_points(points,seeds,self.config['development']['stage2_navigation']['operable']['region_update_limit_m'])
  passed=len(selected)>=self.config['development']['stage2_navigation']['v4']['minimum_depth_points']
  self.details.setdefault(seq,{})['body']=dict(passed=bool(passed),reason='current_mask_depth_on_prior_complete_body',complete_body_sequence=ref['sequence'],points=len(selected))
  return bool(passed)
