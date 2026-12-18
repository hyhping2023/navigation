"""Verify candidate, reports and original protected results before delivery."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2]
CANDIDATE=ROOT/'depth_method/candidates/rgbd-v4-target-centered-v20'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')

def main():
    spec=importlib.util.spec_from_file_location('v20_delivery',CANDIDATE/'run.py')
    c=importlib.util.module_from_spec(spec);sys.modules[spec.name]=c;spec.loader.exec_module(c)
    release,hashes=c.verify();gate=c.verify_gate(OUT/'engineering_02/engineering_gate.json')
    assert gate['passed']==gate['total']==2391
    replay=read(OUT/'failure_replay.json');integration=read(OUT/'integration_validation.json')
    browser=read(OUT/'browser_validation.json');scene=read(OUT/'prepared_case12_v2/scene_adaptation.json')
    assert all(x['passed'] for x in (replay,integration,browser,scene))
    assert not replay['arrival_probe']['arrived']
    assert replay['arrival_probe']['native_body_and_circle_and_all_early_brakes']
    assert replay['retreat_probe']['native_full_body_and_all_early_brakes']
    assert replay['source_manifest_sha256']==sha(CANDIDATE/'source_sha256.json')
    protected=read(OUT/'protected_before.json')
    changed=[n for n,h in protected.items() if sha(ROOT/n)!=h]
    assert not changed,changed
    assert all(sha(ROOT/n)==h for n,h in replay['inputs_sha256'].items())
    parent=CANDIDATE.with_name('rgbd-v4-target-centered-v19')
    assert all(sha(p)==sha(CANDIDATE/'tests'/p.name) for p in (parent/'tests').glob('test_*.py'))
    cfg=read(CANDIDATE/'source/depth_method/config/femto_depth_v4_target_centered_v20.json')
    old=read(parent/'source/depth_method/config/femto_depth_v4_target_centered_v19.json')
    assert json.loads(json.dumps(cfg).replace('rgbd-v4-target-centered-dev-v20','rgbd-v4-target-centered-dev-v19'))==old
    registry=read(ROOT/'classroom_scene/current_evaluation.json')
    assert registry['navigation_runs']==82 and registry['semantic_model_calls']==19076
    implementation=dict(candidate=release['selected_version'],source_files=len(hashes),
        modified_parent_paths=release['modified_parent_paths'],added_parent_paths=release['added_parent_paths'],
        default_release_changed=False,numeric_parameters_added=0,original_tests_changed=False,
        map_evidence_rules_changed=False,original_body_margin_m=.04,all_early_brakes_preserved=True,
        arrival_requires_current_stopped_surface_edge=True,
        circle_exception_scope='registered short stage2 signed straight recovery; full body and all early brakes still mandatory',
        navigation_runs=0,model_calls=0,closed_loop_accepted=False,
        actual_component_results=dict(arrival_rejected=True,
            alignment_command_vw=replay['arrival_probe']['command_vw'],
            retreat_candidate=replay['retreat_probe']['geometric_candidate_command_vw'],
            retreat_probe_returned_command_vw=replay['retreat_probe']['candidate_returned_command_vw']))
    write(OUT/'implementation.json',implementation)
    artifacts=['index.html','implementation.json','failure_replay.json','integration_validation.json',
        'browser_validation.json','engineering_02/engineering_gate.json','prepared_case12_v2/scene_adaptation.json',
        'audit_tooling_attempts.json','audit_attempts/replay_01/console.log']
    receipt=dict(passed=True,candidate=release['selected_version'],source_files=len(hashes),
        engineering_passed=2391,engineering_total=2391,new_tests=38,original_tests_changed=False,
        old_protected_files=len(protected),changed_protected_files=changed,
        navigation_runs=0,model_calls=0,cumulative_navigation_runs=82,cumulative_semantic_calls=19076,
        default_release_changed=False,closed_loop_accepted=False,real_time_accepted=False,hardware_accepted=False,
        independent_causal_component_probes=2,artifacts_sha256={n:sha(OUT/n) for n in artifacts},
        release_sha256=sha(CANDIDATE/'release.json'),source_manifest_sha256=sha(CANDIDATE/'source_sha256.json'),
        readme_sha256=sha(CANDIDATE/'README.md'),
        tooling_sha256={p.name:sha(p) for p in list(OUT.glob('*.py'))+list(OUT.glob('*.js'))},
        limitations='Recorded-state probes did not execute actions or generate alternative trajectories. Full v20 navigation and actual retreat remain unaccepted.')
    write(OUT/'delivery_receipt.json',receipt)
    print(json.dumps({k:v for k,v in receipt.items() if not k.endswith('sha256')},ensure_ascii=False))

if __name__=='__main__':main()
