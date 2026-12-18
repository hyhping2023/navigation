"""Match every delivered claim to current source, gate and preserved inputs."""
import json,hashlib,importlib.util,sys
from pathlib import Path
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2];C=ROOT/'depth_method/candidates/rgbd-v4-target-centered-v21';P=C.with_name('rgbd-v4-target-centered-v20')
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def main():
 spec=importlib.util.spec_from_file_location('v21_delivery',C/'run.py');c=importlib.util.module_from_spec(spec);sys.modules[spec.name]=c;spec.loader.exec_module(c)
 release,hashes=c.verify();gate=c.verify_gate(OUT/'engineering_01/engineering_gate.json')
 assert len(hashes)==502 and gate['passed']==gate['total']==2434
 protected=read(OUT/'protected_before.json');changed=[n for n,h in protected.items() if sha(ROOT/n)!=h]
 assert not changed,changed
 assert all(sha(p)==sha(C/'tests'/p.name) for p in (P/'tests').glob('test_*.py'))
 old_cases={tuple(x) for x in read(P/'expected_test_cases.json')};new_cases={tuple(x) for x in read(C/'expected_test_cases.json')}
 assert old_cases<=new_cases and len(new_cases-old_cases)==43
 old=read(P/'source/depth_method/config/femto_depth_v4_target_centered_v20.json')
 cfg=read(C/'source/depth_method/config/femto_depth_v4_target_centered_v21.json')
 from rgbd_v4.unified_config import RETIRED_PROFILE,RETIRED_SETTINGS
 restored=json.loads(json.dumps(cfg).replace('rgbd-v4-target-centered-dev-v21','rgbd-v4-target-centered-dev-v20'))
 for section,keys in [('v4',RETIRED_PROFILE),('operable',RETIRED_SETTINGS)]:
  for k in keys:restored[section][k]=old[section][k]
 assert restored==old
 validations=['failure_replay.json','audit_regression_evidence.json','observation_replay.json','range_observation_replay.json','native_loop_validation.json','integration_validation.json','browser_validation.json','report_media.json','prepared_case12/scene_adaptation.json']
 inputs={}
 for name in validations:
  data=read(OUT/name);assert data['passed'],name
  inputs.update(data.get('inputs_sha256',{}))
  if 'source_manifest_sha256' in data:assert data['source_manifest_sha256']==sha(C/'source_sha256.json')
 assert all(sha(ROOT/n)==h for n,h in inputs.items())
 replay=read(OUT/'failure_replay.json');a=replay['arrival_probe'];r=replay['recovery_probe']
 assert not a['arrived'] and not a['arrival']['eligible'] and a['native_body_and_all_early_brakes']
 assert a['local_reference_source_sequence']==785 and a['complete_view_confirmation_sequences']==[780,785]
 assert a['planning_and_local_reference_identical'] and a['command_vw']==[0.,.15]
 assert r['selected'] and r['native_body_and_all_early_brakes'] and r['endpoint_circle_clear'] and r['attempts']==0
 assert 0<r['path_length_m']<=.24 and r['returned_command_vw']==[.03,0.]
 registry=read(ROOT/'classroom_scene/current_evaluation.json')
 assert registry['navigation_runs']==82 and registry['semantic_model_calls']==19076
 impl=dict(candidate=release['selected_version'],source_files=len(hashes),
  modified_parent_paths=release['modified_parent_paths'],added_parent_paths=release['added_parent_paths'],
  issues_addressed=6,removed_profile_fields=list(RETIRED_PROFILE),removed_operable_fields=list(RETIRED_SETTINGS),
  new_numeric_parameters=0,default_release_changed=False,original_tests_changed=False,
  original_full_height_body_margin_m=.04,all_early_brakes_preserved=True,
  circle_role='route_staging_recovery_destination_selection',recovery_budget_basis='actual_receiver_nonzero_feedback_after_certified_request',
  navigation_runs=0,model_calls=0,closed_loop_accepted=False)
 write(OUT/'implementation.json',impl)
 artifacts=validations+['index.html','implementation.json','engineering_01/engineering_gate.json','audit_tooling_attempts.json']
 receipt=dict(passed=True,candidate=release['selected_version'],source_files=len(hashes),
  engineering_passed=2434,engineering_total=2434,new_tests=43,issues_addressed=6,
  original_tests_changed=False,old_protected_files=len(protected),changed_protected_files=changed,
  causal_input_files=len(inputs),navigation_runs=0,model_calls=0,cumulative_navigation_runs=82,cumulative_semantic_calls=19076,
  default_release_changed=False,closed_loop_accepted=False,real_time_accepted=False,hardware_accepted=False,
  artifacts_sha256={n:sha(OUT/n) for n in artifacts},release_sha256=sha(C/'release.json'),
  source_manifest_sha256=sha(C/'source_sha256.json'),readme_sha256=sha(C/'README.md'),
  tooling_sha256={p.name:sha(p) for p in list(OUT.glob('*.py'))+list(OUT.glob('*.js'))},
  limitations='No actuator or model invoked. Old-state component probes and synthetic regressions do not validate a complete v21 trajectory, real retreat, real-time performance or hardware.')
 write(OUT/'delivery_receipt.json',receipt)
 print(json.dumps({k:v for k,v in receipt.items() if not k.endswith('sha256')},ensure_ascii=False))
if __name__=='__main__':main()
