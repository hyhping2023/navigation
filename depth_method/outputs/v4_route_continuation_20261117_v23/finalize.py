"""Close repair-only delivery; no navigation success inferred from old states."""
import hashlib,importlib.util,json,sys
from pathlib import Path
O=Path(__file__).resolve().parent;R=O.parents[2]
C=R/'depth_method/candidates/rgbd-v4-target-centered-v23';P=C.with_name('rgbd-v4-target-centered-v22')
read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 spec=importlib.util.spec_from_file_location('v23_delivery',C/'run.py');candidate=importlib.util.module_from_spec(spec);sys.modules[spec.name]=candidate;spec.loader.exec_module(candidate)
 release,sources=candidate.verify();gate=candidate.verify_gate(O/'engineering_01/engineering_gate.json')
 assert len(sources)==511 and gate['passed']==gate['total']==2497
 oldtests={tuple(t) for t in read(P/'expected_test_cases.json')};newtests={tuple(t) for t in read(C/'expected_test_cases.json')}
 assert oldtests<=newtests and len(newtests-oldtests)==28
 protected=read(O/'protected_before.json');changed=[n for n,h in protected.items() if sha(R/n)!=h];assert not changed,changed
 validations=['implementation_validation.json','current_state_probes.json','native_loop_validation.json','integration_validation.json','prepared_case12/scene_adaptation.json','report_media.json','browser_validation.json']
 inputs={}
 for name in validations:
  data=read(O/name);assert data['passed'],name;inputs.update(data.get('inputs_sha256',{}))
  if 'source_manifest_sha256' in data:assert data['source_manifest_sha256']==sha(C/'source_sha256.json')
 assert all(sha(R/n)==h for n,h in inputs.items())
 replay=read(O/'current_state_probes.json');probes=replay['probes']
 assert replay['source_frames']==1060 and replay['original_nonzero_commands']==878 and not replay['original_gate_failures']
 for seq in ['799','1028']:
  assert probes[seq]['command']==[0.,0.] and probes[seq]['goal_preserved'] and probes[seq]['attempts']==0
 for seq in ['975','1005']:
  assert probes[seq]['route_proof'] and probes[seq]['planned'] and len(probes[seq]['path'])>=3
  assert probes[seq]['native_body_and_all_early_brakes'] or probes[seq]['pivot_reference_wait']
 assert probes['909']['native_body_and_all_early_brakes'] and probes['909']['whole_recovery_body_path']
 registry=read(R/'classroom_scene/current_evaluation.json');assert registry['navigation_runs']==84 and registry['semantic_model_calls']==19426
 artifacts=validations+['index.html','engineering_01/engineering_gate.json','audit_tooling_attempts.json']
 if (O/'project_notes_update.json').exists():artifacts.append('project_notes_update.json')
 receipt=dict(passed=True,candidate=release['selected_version'],source_files=len(sources),source_manifest_sha256=sha(C/'source_sha256.json'),
  release_sha256=sha(C/'release.json'),engineering_passed=2497,engineering_total=2497,new_tests=28,original_tests_edited=False,
  filters=[],skips=[],old_protected_files=len(protected),changed_protected_files=changed,causal_input_files=len(inputs),
  navigation_runs=0,model_calls=0,cumulative_navigation_runs=84,cumulative_semantic_calls=19426,
  default_release_changed=False,closed_loop_accepted=False,actual_continuation_accepted=False,localization_fixed=False,
  real_time_accepted=False,hardware_accepted=False,artifacts_sha256={n:sha(O/n) for n in artifacts},
  tooling_sha256={p.name:sha(p) for p in list(O.glob('*.py'))+list(O.glob('*.js'))},readme_sha256=sha(C/'README.md'),
  limitations='All alternative requests are unexecuted old-state component probes. Later archived frames do not validate them; original navigation remains failed.')
 (O/'delivery_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps({k:v for k,v in receipt.items() if not k.endswith('sha256')}))
if __name__=='__main__':main()
