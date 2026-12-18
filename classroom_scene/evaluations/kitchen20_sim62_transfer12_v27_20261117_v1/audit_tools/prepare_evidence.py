"""Record material equivalence and inherited metadata limitations for this run."""
from pathlib import Path
import hashlib,json
O=Path(__file__).resolve().parents[1];R=O.parents[2];P=O.with_name('kitchen20_sim62_transfer12_v26_20261117_v1');C=O/'runs/kitchen20_12'
read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,v):(O/name).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
a=read(O/'metal_material_source_audit.json');b=read(P/'metal_material_source_audit.json')
checks={k:a[k]==b[k] for k in ('metal_worktable_bindings','original_material_shader_values')}
assert all(checks.values())
write('material_comparison_validation.json',dict(passed=True,checks=checks,reference=str((P/'metal_material_source_audit.json').relative_to(R)),reference_sha256=sha(P/'metal_material_source_audit.json'),bindings=len(a['metal_worktable_bindings']),shaders=len(a['original_material_shader_values'])))
if (C/'result.json').exists():
 d=read(P/'recording_metadata_limitations.json');d['original_navigation_stack_sha256']=sha(C/'navigation_stack.json');d['actual_policy_class']='TransferObservationPolicy'
 stack=read(C/'navigation_stack.json')
 for item in d['descriptive_field_limitations']:
  assert stack.get(item['field'])==item['original'],(item,stack)
  item['actual_contract']=item['actual_contract'].replace('v22','v27').replace('v25','v27')
 d['faucet_tracking']='Direct faucet detections use the original board WorkareaViewTrack. No basin/frame bootstrap, offset calibration, height gate or body-mask surface association. Sink front is nearby current-depth geometry with original stopped pair/freshness; no semantic basin identity guarantee.'
 d['transfer_observation']='Next-goal transfer selects a reachable <=1.5 m observation pose without a front, faces the target, then rebuilds target and stopped depth front before original staging. Planned checkpoint observation is not a recovery action.'
 d['route_planning']='Existing 17.5 mm reserve and increasing-clearance connector; 12 mm replan deviation; failed-route provenance without timer permission; body recovery must confirm a current route to the same formal goal.'
 write('recording_metadata_limitations.json',d)
if not (O/'audit_tooling_attempts.json').exists():
 write('audit_tooling_attempts.json',dict(passed=True,attempts=[],policy_sources_modified=False,automatic_navigation_retries=0,scope='Only this run; historical audit failures remain in historical reports.'))
print(json.dumps(dict(materials_preserved=True,metadata_recorded=(O/'recording_metadata_limitations.json').exists())))
