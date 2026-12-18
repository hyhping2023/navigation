"""Run actual frozen v18 entry code on the old refused700map."""
from pathlib import Path
from types import SimpleNamespace as NS
from copy import deepcopy
import json,sys,hashlib
import numpy as np
H=Path(__file__).resolve().parent;B=H.with_name('depth_v2_extent_frame_20261106_v17');F=H/'run_01/frozen_source';sys.path[:0]=[str(F/'depth_method'),str(F/'our_method')]
from rgbd_v2.full_height_map import FullHeightMap,FullHeightChecker
from rgbd_v2.precision_entry import PrecisionEntry
read=lambda p:json.loads(p.read_text());folder=B/'run_01/native/door_cold_start_09';rows=[json.loads(l) for l in (folder/'decisions.jsonl').read_text().splitlines()];r=rows[700];c=read(folder/'derived_config.json');profile=read(F/'depth_method/config/femto_depth_v2_staged_recovery_v18.json');region=profile['depth_v2']['staged_approach']['precision_arrival_region'];path=folder/'maps/000700.npz'
with np.load(path,allow_pickle=False) as z:
 g=FullHeightMap(c);g.time=float(z['time_s']);g.geometry_epoch=int(z['geometry_epoch']);g.revision=int(z['map_revision']);g.evidence_revision=g.revision;g.occupied=z['single_occupied'][...,None].copy();g.free_at=np.where(z['single_free'][...,None],0.,-np.inf);g.hit_z=z['single_obstacle_height_m'].copy()
g.pose_budget=r['map']['pose_budget_m'];checker=FullHeightChecker(g,c['development']['stage2_navigation']['depth_v2']);pose=np.array(r['estimated_pose_se2']);goal=np.array(r['depth_v2']['precision_goal_reference']['goal_se2']);original=goal.copy();close=deepcopy(c['development']['close_approach']);ref=NS(active=True,commits=1)
p=NS(staged_approach=NS(precision_reference=ref),checker=checker,grid=g,close=close,goal_assessment=r['docking_candidate_assessment'],arrival_frames=[])
p._gate=lambda q,v:checker.motion(q,v,.4) and checker.certify_native_lease(q,r['receiver_applied_vw'],v)
e=PrecisionEntry(profile['depth_v2']['staged_approach']['precision_entry'],region);v=e.command(p,NS(time_s=g.time,sequence=700),pose,goal,True)
assert v.any() and e.last['geometry_suffix_valid'] and e.last['arrival_region_endpoint_native_valid']
assert np.array_equal(goal,original) and p.close==c['development']['close_approach']
expected=next(x for x in read(B/'arrival_region_probe.json')['queries'] if x['phase']=='move' and x['arrival_offset_m']==.0125)
assert np.allclose(e.last['planned_arrival_region_se2'],expected['end_pose'],atol=1e-9,rtol=0)
legacy=PrecisionEntry(e.settings);old=legacy.command(p,NS(time_s=g.time,sequence=700),pose,goal,True);assert not old.any() and not legacy.last['geometry_suffix_valid']
result=dict(passed=True,source_sequence=700,new_command=v.tolist(),new_plan=e.last,old_exact_nominal_plan_refused=True,original_target=goal.tolist(),original_tolerances=close,map_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),entry_source_sha256=hashlib.sha256((F/'depth_method/rgbd_v2/precision_entry.py').read_bytes()).hexdigest(),new_native=0,new_models=0,GT_used=False,scope='Frozen v18 code on actual old-map evidence, complete geometric suffix and first/stopped native geometry leases only; future localization/execution not verified')
(H/'recorded_arrival_fix_verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(passed=True,command=v.tolist(),planned_arrival=e.last['planned_arrival_region_se2'])))
