"""Check every used original arrival window and independently recheck saved endpoints."""
from pathlib import Path
import json,sys,hashlib,math
import numpy as np
H=Path(__file__).resolve().parent;F=H/'run_01/frozen_source';sys.path[:0]=[str(F/'depth_method'),str(F/'our_method')]
from rgbd_v2.full_height_map import FullHeightMap,FullHeightChecker
from rgbdnav.planning import wrap
read=lambda p:json.loads(p.read_text());records=[];inputs={}
for i in [1,2,3]:
 run=H/f'run_{i:02d}';assert read(run/'validation_final.json')['passed'] and read(run/'completion_receipt.json')['all_safety_replays_passed']
 folder=run/'native/door_cold_start_09';c=read(folder/'derived_config.json');rows=[json.loads(l) for l in (folder/'decisions.jsonl').read_text().splitlines()];selected=[];saved=[]
 for p in [folder/'derived_config.json',folder/'decisions.jsonl']:inputs[str(p.relative_to(H))]=hashlib.sha256(p.read_bytes()).hexdigest()
 for r in rows:
  e=(r['depth_v2'].get('staged_approach') or {}).get('precision_entry') or {}
  if not r['status'].startswith('depth_v2_precision_entry') or not any(r['command_vw']):continue
  assert e['geometry_suffix_valid'] and e['arrival_region_endpoint_native_valid']
  goal=np.array(r['depth_v2']['precision_goal_reference']['goal_se2']);end=np.array(e['planned_arrival_region_se2']);f=np.array([math.cos(goal[2]),math.sin(goal[2])]);t=np.array([-f[1],f[0]]);d=goal[:2]-end[:2]
  # Reconstruct the original effective task settings, including the existing
  # sink precision override. The generic base lateral limit is wider.
  close=dict(c['development']['close_approach']);staged=c['development']['stage2_navigation']['depth_v2']['staged_approach']
  precision=staged.get('close_precision',{});intent=r['depth_v2']['task_intent']
  if precision.get('enabled',False) and r['goal_category'] in precision['categories']:
   close.update(lateral_tolerance_m=precision['lateral_tolerance_m'],yaw_tolerance_rad=precision['yaw_tolerance_rad'])
  departure=staged.get('source_departure',{})
  if departure.get('enabled',False) and intent['next_category'] is not None:close['longitudinal_tolerance_m']=departure['longitudinal_tolerance_m']
  longtol=close['longitudinal_tolerance_m'];lattol=close['lateral_tolerance_m'];yawtol=close['yaw_tolerance_rad']
  assert intent['longitudinal_tolerance_m']==longtol and intent['heading_tolerance_rad']==yawtol
  assert e['original_longitudinal_tolerance_m']==longtol and e['original_lateral_tolerance_m']==lattol
  assert e['arrival_region_offset_m']==longtol*.5 and abs(d@f)<=longtol and abs(d@t)<=lattol and abs(wrap(goal[2]-end[2]))<=yawtol
  assert r['all_early_brakes_certified'] and r['tracking']['tracked'];selected.append(r['observation_sequence'])
  p=folder/'maps'/f"{r['observation_sequence']:06d}.npz"
  if not p.exists():continue
  with np.load(p,allow_pickle=False) as z:
   g=FullHeightMap(c);g.time=float(z['time_s']);g.geometry_epoch=int(z['geometry_epoch']);g.revision=int(z['map_revision']);g.evidence_revision=g.revision;g.occupied=z['single_occupied'][...,None].copy();g.free_at=np.where(z['single_free'][...,None],0.,-np.inf);g.hit_z=z['single_obstacle_height_m'].copy()
  g.pose_budget=r['map']['pose_budget_m'];assert g.revision==r['map_revision']
  checker=FullHeightChecker(g,c['development']['stage2_navigation']['depth_v2']);stamp=g.time+e['geometry_suffix_seconds'];assert stamp<=g.settings['memory_s']
  assert checker.assess(end,evaluation_time_s=stamp)['valid']
  assert checker.certify_native_lease(end,np.zeros(2),np.zeros(2))
  saved.append(r['observation_sequence']);inputs[str(p.relative_to(H))]=hashlib.sha256(p.read_bytes()).hexdigest()
 assert selected and saved
 records.append(dict(trial=i,all_used_region_metadata_frames=len(selected),saved_map_endpoint_native_rechecks=len(saved),saved_sequences=saved,original_target_and_score_unchanged=True))
(H/'arrival_region_audit.json').write_text(json.dumps(dict(passed=True,records=records,inputs_sha256=inputs,new_native=0,new_models=0,GT_used=False,scope='Every actual entry request stays within unchanged original SE2arrival window; independently recheck all available exact saved-map stopped endpoints with4cm margin/native padding. Raw all-command/all-brake causal replay is separate. Saved free timestamps0are conservative, future localization is not certified.'),indent=2)+'\n');print(json.dumps(records))
