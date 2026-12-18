"""Rebuild each used basin measurement and its original normal from native sources."""
from pathlib import Path
import json,sys,hashlib,math
import numpy as np
H=Path(__file__).resolve().parent;R=H.parents[2];read=lambda p:json.loads(p.read_text());F=H/'run_01/frozen_source'
sys.path[:0]=[str(F/'depth_method'),str(F/'our_method')]
from femto_dev.navigation import NativeAdapter,NativeFrame
from femto_dev.stage2_slam import compose,inverse,move_points
from rgbdnav.contracts import transform,pose_matrix,base_from_optical

def delta_from(rows,source,current):
 s=rows[source];r=rows[current];slam=r['slam'];anchor=s['slam']['keyframes']-1;pose=np.array(s['estimated_pose_se2'])
 corrected=compose(inverse(slam['map_from_odom']),compose(slam['keyframe_map_poses'][anchor],compose(inverse(slam['keyframe_odom_poses'][anchor]),pose)))
 return compose(corrected,inverse(pose))

def rotate(n,a):return np.array([[math.cos(a),-math.sin(a)],[math.sin(a),math.cos(a)]])@n

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
records=[];inputs={}
for i in [1,2,3]:
 run=H/f'run_{i:02d}';assert read(run/'validation_final.json')['passed']
 folder=run/'native/door_cold_start_09';rows=[json.loads(l) for l in (folder/'decisions.jsonl').read_text().splitlines()]
 c=read(folder/'derived_config.json');adapter=NativeAdapter(c);g=c['development']['stage2_navigation']['target_geometry'];settings=c['development']['stage2_navigation']['current_support_geometry'];sources={};checked=0;maximum_error=0.
 for p in [folder/'decisions.jsonl',folder/'derived_config.json']:inputs[str(p.relative_to(H))]=sha(p)
 for r in rows:
  extent=(r.get('current_support_geometry') or {}).get('target_extent')
  if extent is None:continue
  q=extent['sequence'];now=r['observation_sequence']
  assert extent['center_projection_uses_source_normal'] and extent['center_projection_normal_source_sequence']==q
  assert extent['time_s']==rows[q]['observation_time_s'] and 0<=r['observation_time_s']-extent['time_s']<=45.
  if q not in sources:
   origin=rows[q];fix=origin['measured_target'];used=origin['current_support_geometry']['target_extent'];u=used['support_sequence']
   # observe() runs before the same-frame outer update, so recover the actual
   # previous outer source and reexpress it with the observation's SLAM graph.
   old=rows[u]['current_support_geometry'];assert old['sequence']==u and u<q
   d=delta_from(rows,u,q);normal=rotate(np.array(old['normal']),d[2]);surface=move_points(np.array(old['surface'])[None,:],d)[0]
   baseline=np.array(fix['center']);surface[:2]=baseline[:2]-normal*(normal@(baseline[:2]-surface[:2]))
   tangent=np.array([-normal[1],normal[0]])
   depth=folder/'depth_f32'/f'{q:06d}.npy';response=folder/'inference'/f'{q:06d}.response.npz'
   for p in [depth,response]:inputs[str(p.relative_to(H))]=sha(p)
   with np.load(response) as z:assert len(z['scores'])==1;mask=z['masks'][0].astype(bool)
   stamp=origin['observation_time_s'];frame=NativeFrame(np.zeros((720,1280,3),np.uint8),np.load(depth),stamp,stamp,stamp,q)
   _,cloud,_,_,_,uv,inside=adapter.project(frame);ids=np.flatnonzero(inside);pixels=np.rint(uv[inside]).astype(int)
   points=transform(cloud,pose_matrix(origin['estimated_pose_se2'])@base_from_optical(c['camera']));points=points[ids[mask[pixels[:,1],pixels[:,0]]]]
   low,high=fix['surface_source_height_range_m'];points=points[(points[:,2]>=low-settings['height_tolerance_m'])&(points[:,2]<=high+settings['height_tolerance_m'])]
   shift=(points[:,:2]-surface[:2])@normal;distance=c['docking']['max_target_surface_xy_m'];points=points[(shift<=.05)&(shift>=-distance)]
   xyz=np.column_stack([points[:,:2]@tangent,points[:,:2]@normal,points[:,2]])
   _,ids=np.unique(np.floor((xyz-np.median(xyz,axis=0))/g['voxel_m']).astype(np.int64),axis=0,return_index=True)
   lower,upper=np.quantile(xyz[ids,0],g['tangent_quantiles']);center=np.median(points,axis=0);center[:2]+=tangent*((lower+upper)/2-center[:2]@tangent)
   assert abs(float(upper-lower)-used['observed_width_m'])<1e-9
   assert np.allclose(normal,used['center_projection_normal_xy'],atol=1e-9,rtol=0)
   sources[q]=dict(center=center,normal=normal,support_source=u,width_m=float(upper-lower))
  s=sources[q];d=delta_from(rows,q,now);center=move_points(s['center'][None,:],d)[0];normal=rotate(s['normal'],d[2]);tangent=np.array([-normal[1],normal[0]])
  baseline=np.array(r['measured_target']['center']);correction=float(np.clip((center[:2]-baseline[:2])@tangent,-g['maximum_correction_m'],g['maximum_correction_m']))
  expected=baseline.copy();expected[:2]+=tangent*correction
  error=float(np.max(abs(expected-np.array(extent['center']))));maximum_error=max(maximum_error,error)
  assert error<1e-9 and np.allclose(normal,extent['center_projection_normal_xy'],atol=1e-9,rtol=0)
  assert abs(correction-extent['tangent_correction_m'])<1e-9
  assert not extent['free_space_authority'] and not extent['semantic_confirmation_refreshed'];checked+=1
 records.append(dict(trial=i,used_sources=sorted(sources),raw_sources=len(sources),projection_rows=checked,maximum_center_error_m=maximum_error))
result=dict(passed=True,records=records,inputs_sha256=inputs,new_native=0,new_models=0,GT_used=False,
 scope='All used native basin masks/depth reconstructed with the actual pre-update support normal and original anchor; all later centres/normal metadata checked at original1e-9 tolerance, original source times and clipped correction preserved.')
(H/'extent_projection_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(records))
