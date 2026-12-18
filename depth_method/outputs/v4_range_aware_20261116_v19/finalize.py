"""Verify delivery against actual receipts and preserve historical results."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
RELEASE=ROOT/'depth_method/candidates/rgbd-v4-target-centered-v19'
def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    spec=importlib.util.spec_from_file_location('v19_delivery_candidate',RELEASE/'run.py')
    candidate=importlib.util.module_from_spec(spec);sys.modules[spec.name]=candidate;spec.loader.exec_module(candidate)
    release,hashes=candidate.verify()
    gate=candidate.verify_gate(OUT/'engineering_01/engineering_gate.json')
    protected=read(OUT/'protected_before.json')
    changes=[p for p,h in protected.items() if sha(ROOT/p)!=h]
    assert not changes,changes
    far=read(OUT/'range_observation_replay.json');sink=read(OUT/'observation_replay.json')
    integration=read(OUT/'integration_validation.json');browser=read(OUT/'browser_validation.json')
    probes=read(OUT/'causal_route_probes.json')
    assert all(r['passed'] for r in (far,sink,integration,browser))
    assert probes['observation_override_removed'] and len(probes['probes'])==2
    assert far['complete_stage2_observations']==85 and far['new_observation_overrides']==0
    assert sink['accepted_sequences']['v19_fresh']==sink['accepted_sequences']['v19_legacy_prefix']==[1409]
    inherited=RELEASE.with_name('rgbd-v4-target-centered-v18')/'tests'
    assert all(sha(p)==sha(RELEASE/'tests'/p.name) for p in inherited.glob('test_*.py'))
    artifacts=['index.html','implementation.json','range_observation_replay.json','observation_replay.json',
               'causal_route_probes.json','integration_validation.json','browser_validation.json',
               'engineering_01/engineering_gate.json','prepared_case12/scene_adaptation.json',
               'route_probe_attempt_01/causal_route_probe.json','route_probe_attempt_02/causal_route_probe.json',
               'audit_tooling_attempts.json']
    receipt=dict(passed=True,candidate=release['selected_version'],source_files=len(hashes),
        engineering_passed=gate['passed'],engineering_total=gate['total'],original_tests_changed=False,
        old_protected_files=len(protected),changed_protected_files=changes,new_numeric_parameters=0,
        navigation_runs=0,model_calls=0,closed_loop_navigation_accepted=False,
        candidate_promoted_to_default=False,cumulative_navigation_runs=81,cumulative_semantic_calls=18838,
        range_observations=far['observations'],complete_without_depth=85,
        new_observation_overrides=far['new_observation_overrides'],sink_observations=sink['observations'],
        candidate_sink_commit_sequence=1409,independent_archived_map_probes=2,
        certified_nonzero_map_probes=probes['certified_nonzero_probes'],
        blocked_map_probes=probes['blocked_map_probes'],
        limitations='Engineering and offline components only. The two map probes do not form a new trajectory. Current-map constraints still apply.',
        artifacts_sha256={p:sha(OUT/p) for p in artifacts},
        source_manifest_sha256=sha(RELEASE/'source_sha256.json'),release_manifest_sha256=sha(RELEASE/'release.json'),
        candidate_readme_sha256=sha(RELEASE/'README.md'),
        tooling_sha256={p.name:sha(p) for p in list(OUT.glob('*.py'))+list(OUT.glob('*.js'))})
    (OUT/'delivery_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in receipt.items() if not k.endswith('sha256')},ensure_ascii=False))


if __name__=='__main__':main()
