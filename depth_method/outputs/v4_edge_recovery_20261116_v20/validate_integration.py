"""Read-only admission, source adaptation and preservation checks."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
RELEASE=ROOT/'depth_method/candidates/rgbd-v4-target-centered-v20'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
spec=importlib.util.spec_from_file_location('v20_candidate',RELEASE/'run.py')
candidate=importlib.util.module_from_spec(spec);sys.modules[spec.name]=candidate;spec.loader.exec_module(candidate)
adapter=candidate.load_compat('entry')
checks=[]
def check(name,fn):
    fn();checks.append(dict(name=name,passed=True))
def rejects(fn):
    try:fn()
    except ValueError:return
    raise AssertionError('Invalid admission was accepted')

old=read(ROOT/'depth_method/outputs/v4_view_refresh_20261116_v18/v17_prepare_probe/runs/kitchen20_12/run_config.json')
new=read(OUT/'prepared_case12_v2/runs/kitchen20_12/run_config.json')
check('v17_original_entry_still_admits_v17',lambda:adapter.validate_job(old))
check('v20_explicit_entry_admits_matching_candidate',lambda:adapter.validate_job(new,candidate))
check('v17_default_entry_rejects_v20',lambda:rejects(lambda:adapter.validate_job(new)))
check('v20_entry_rejects_old_gate',lambda:rejects(lambda:adapter.validate_job(old,candidate)))
for name,changes in [('duration',dict(duration_s=120.)),('restore',dict(restore_session='old')),
                     ('profile',dict(goal_profile='rgbd-v4-target-centered-dev-v17')),
                     ('physics',dict(physics_backend='newton'))]:
    job=dict(new,**changes)
    check('reject_changed_'+name,lambda job=job:rejects(lambda:adapter.validate_job(job,candidate)))
gate=OUT/'engineering_02/engineering_gate.json'
for name,changes in [('partial_gate',dict(all_checks_passed=False)),('xml_mismatch',dict(engineering_xml_sha256='0'*64))]:
    with tempfile.TemporaryDirectory(prefix='v18-admission-') as folder:
        folder=Path(folder)
        (folder/'engineering_tests.xml').write_bytes((gate.parent/'engineering_tests.xml').read_bytes())
        modified=folder/'gate.json';modified.write_text(json.dumps(dict(read(gate),**changes)))
        check('reject_'+name,lambda:rejects(lambda:candidate.verify_gate(modified)))
for name,job in [('v17',old),('v20',new)]:
    source=(Path(job['policy_root'])/'scripts/run_femto_nav3d_native.py').read_text()
    adapted=adapter.adapted_source(source,False)
    check(name+'_sim62_adapted_runner_compiles',lambda:compile(adapted,name,'exec'))
new_scene=read(OUT/'prepared_case12_v2/scene_adaptation.json')
old_scene=read(ROOT/'depth_method/outputs/v4_view_refresh_20261116_v18/v17_prepare_probe/scene_adaptation.json')
assert new_scene['passed'] and old_scene['passed']
assert {x['original']:x['original_sha256'] for x in new_scene['layers']}=={x['original']:x['original_sha256'] for x in old_scene['layers']}
checks.append(dict(name='both_preparations_use_identical_26_original_scene_layers',passed=True))
protected=read(OUT/'protected_before.json')
assert all(sha(ROOT/p)==h for p,h in protected.items())
parent=RELEASE.with_name('rgbd-v4-target-centered-v17')
parent_hashes=read(parent/'source_sha256.json')
assert all(sha(parent/'source'/p)==h for p,h in parent_hashes.items())
checks.append(dict(name='protected_artifacts_and_v17_sources_preserved',passed=True))
result=dict(passed=True,checks=checks,checks_count=len(checks),native_execution_started=False,
    navigation_runs=0,model_calls=0,old_protected_files=len(protected),old_source_files=len(parent_hashes),
    compatibility_sha256={str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'depth_method/compat/isaaclab3_sim62/entry.py',ROOT/'depth_method/compat/isaaclab3_sim62/prepare.py']},
    candidate_gate_sha256=sha(gate))
(OUT/'integration_validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k not in ['checks','compatibility_sha256']}))
