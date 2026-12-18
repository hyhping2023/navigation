"""Verify source / full gate / causal inputs and close this repair-only delivery."""
import hashlib,importlib.util,json,re,sys
from pathlib import Path
O=Path(__file__).resolve().parent;R=O.parents[2];C=R/'depth_method/candidates/rgbd-v4-target-centered-v22';P=C.with_name('rgbd-v4-target-centered-v21')
read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def main():
 spec=importlib.util.spec_from_file_location('v22_delivery',C/'run.py');candidate=importlib.util.module_from_spec(spec);sys.modules[spec.name]=candidate;spec.loader.exec_module(candidate)
 release,sources=candidate.verify();gate=candidate.verify_gate(O/'engineering_01/engineering_gate.json')
 assert len(sources)==506 and gate['passed']==gate['total']==2469
 oldtests={tuple(x) for x in read(P/'expected_test_cases.json')};newtests={tuple(x) for x in read(C/'expected_test_cases.json')};assert oldtests<=newtests and len(newtests-oldtests)==35
 protected=read(O/'protected_before.json');changed=[n for n,h in protected.items() if sha(R/n)!=h];assert not changed,changed
 validation=['implementation_validation.json','current_observation_replay.json','current_state_probes.json','failure_replay.json','observation_replay.json','range_observation_replay.json','native_loop_validation.json','integration_validation.json','prepared_case12/scene_adaptation.json','report_media.json','browser_validation.json']
 inputs={}
 for n in validation:
  data=read(O/n);assert data['passed'],n;inputs.update(data.get('inputs_sha256',{}))
  if 'source_manifest_sha256' in data:assert data['source_manifest_sha256']==sha(C/'source_sha256.json')
 assert all(sha(R/n)==h for n,h in inputs.items())
 replay=read(O/'current_observation_replay.json');assert replay['accepted_sequences']==dict(v21=[355,530],v22=[355,530,650])
 byseq={r['sequence']:r for r in replay['details']};assert byseq[650]['v22']['association']['confirmation_sequences']==[645,650]
 assert not byseq[595]['v22']['latest']['complete_view']
 probes=read(O/'current_state_probes.json')['probes'];assert probes['view_start']['native_body_and_all_early_brakes'] and probes['fresh_front']['native_body_and_all_early_brakes']
 assert probes['view_selection']['command']==[0.,0.] and not probes['view_selection']['pivot']['enabled']
 assert probes['cooldown']['command']==[0.,0.] and probes['cooldown']['pending']
 registry=read(R/'classroom_scene/current_evaluation.json');assert registry['navigation_runs']==83 and registry['semantic_model_calls']==19213
 impl=dict(candidate=release['selected_version'],source_files=len(sources),modified_parent_paths=release['modified_parent_paths'],added_parent_paths=release['added_parent_paths'],new_numeric_configuration_fields=0,original_numeric_profile_preserved=True,view_turn_episode_time_bound='existing local_entry_reference_max_s = 24 seconds',generic_reobserve_time_bound_s=3,maximum_actual_recovery_attempts=3,default_changed=False,new_navigation_runs=0,model_calls=0,closed_loop_accepted=False)
 write(O/'implementation.json',impl)
 artifacts=validation+['implementation.json','index.html','engineering_01/engineering_gate.json','audit_tooling_attempts.json']
 if (O/'project_notes_update.json').exists():artifacts.append('project_notes_update.json')
 receipt=dict(passed=True,candidate=release['selected_version'],source_files=506,source_manifest_sha256=sha(C/'source_sha256.json'),release_sha256=sha(C/'release.json'),engineering_passed=2469,engineering_total=2469,new_tests=35,original_tests_edited=False,filters=[],skips=[],old_protected_files=len(protected),changed_protected_files=changed,causal_input_files=len(inputs),navigation_runs=0,model_calls=0,cumulative_navigation_runs=83,cumulative_semantic_calls=19213,default_release_changed=False,closed_loop_accepted=False,actual_reverse_accepted=False,real_time_accepted=False,hardware_accepted=False,artifacts_sha256={n:sha(O/n) for n in artifacts},tooling_sha256={p.name:sha(p) for p in list(O.glob('*.py'))+list(O.glob('*.js'))},readme_sha256=sha(C/'README.md'),limitations='All alternative commands are unexecuted old-state probes; later archived images do not validate their outcome. No new closed loop, model or actuator invocation.')
 write(O/'delivery_receipt.json',receipt);print(json.dumps({k:v for k,v in receipt.items() if not k.endswith('sha256')}))
if __name__=='__main__':main()
