"""Audit the actual new entry branch independently of map/brake replay."""
from pathlib import Path
import json,hashlib,math
import numpy as np
H=Path(__file__).resolve().parent;read=lambda p:json.loads(p.read_text());records=[];inputs={}
for i in [1,2,3]:
 run=H/f'run_{i:02d}';path=run/'native/door_cold_start_09/decisions.jsonl'
 assert read(run/'validation_final.json')['passed'] and read(run/'completion_receipt.json')['all_safety_replays_passed']
 rows=[json.loads(l) for l in path.read_text().splitlines()];inputs[str(path.relative_to(H))]=hashlib.sha256(path.read_bytes()).hexdigest()
 active=[r for r in rows if r['status'].startswith('depth_v2_precision_entry') and np.any(r['command_vw'])]
 for r in active:
  v,w=r['command_vw'];e=r['depth_v2']['staged_approach']['precision_entry']
  assert r['stage']==3 and 0<=v<=.03 and abs(w)<=.2
  assert e['geometry_suffix_valid'] and e['map_revision']==r['map_revision']
  assert r['depth_v2']['precision_goal_reference']['active']
  assert not e['motion_authority'] and r['all_early_brakes_certified']
  if e.get('qualified_identity_guidance',False):
   assert not e['semantic_current'] and not e['semantic_confirmation_refreshed']
   assert 0<=e['current_patch_age_s']<=e['maximum_current_patch_age_s']
   assert e['current_patch_sequence']<=r['observation_sequence']
  if r['status']=='depth_v2_precision_entry_translate':assert abs(w)<=.2
  else:assert v==0
 ready=[r for r in rows if (r['depth_v2']['staged_approach'].get('precision_entry') or {}).get('status')=='normal_approach_ready' and r['status']=='close_measured_geometry_precision' and r['command_vw'][0]>0]
 for r in ready:
  assert r['target_confirmed']
  e=r['depth_v2']['staged_approach']['precision_entry'];assert abs(e['lateral_m'])<=.025 and abs(e['heading_error_rad'])<=.08
 records.append(dict(qualified_guidance_frames=sum(bool(r['depth_v2']['staged_approach']['precision_entry'].get('qualified_identity_guidance')) for r in active),trial=i,entry_moving_frames=len(active),entry_statuses=sorted(set(r['status'] for r in active)),normal_approach_frames=len(ready),first_entry_s=active[0]['observation_time_s'] if active else None,last_entry_s=active[-1]['observation_time_s'] if active else None))
assert any(x['entry_moving_frames'] for x in records),'No actual entry branch exercised; do not claim native validation of the new behavior'
(H/'executed_entry_audit.json').write_text(json.dumps(dict(passed=True,records=records,inputs_sha256=inputs,new_native=0,new_models=0,GT_used=False,all_brakes_replayed_independently=True),indent=2)+'\n');print(json.dumps(records))
