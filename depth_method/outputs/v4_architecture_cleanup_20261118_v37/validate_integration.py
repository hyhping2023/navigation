"""Candidate admission, unchanged sensors/tasks and compiled Sim6.2 adapter."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile

O = Path(__file__).resolve().parent
R = O.parents[2]
C = R/'depth_method/candidates/rgbd-v4-target-centered-v37'
read = lambda p: json.loads(p.read_text())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
spec = importlib.util.spec_from_file_location('architecture_candidate', C/'run.py')
candidate = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = candidate
spec.loader.exec_module(candidate)
adapter = candidate.load_compat('entry')
checks = []


def check(name, function):
    function()
    checks.append(dict(name=name, passed=True))


def rejects(function):
    try:
        function()
    except ValueError:
        return
    raise AssertionError('Invalid admission was accepted')


job = read(O/'prepared_case12/runs/kitchen20_12/run_config.json')
gate = O/'engineering_04/engineering_gate.json'
check('exact_registered_candidate_and_sources', candidate.verify)
check('complete_current_engineering_gate', lambda: candidate.verify_gate(gate))
check('explicit_sim62_entry_admits_matching_job', lambda: adapter.validate_job(job, candidate))
check('default_entry_rejects_experimental_v37', lambda: rejects(lambda: adapter.validate_job(job)))
for label, changed in [('duration', dict(duration_s=120.)), ('restore', dict(restore_session='old')),
                       ('profile', dict(goal_profile='rgbd-v4-target-centered-dev-v17')),
                       ('physics', dict(physics_backend='newton')),
                       ('semantic_input', dict(semantic_detector=False))]:
    modified = dict(job, **changed)
    check('reject_changed_' + label, lambda j=modified: rejects(lambda: adapter.validate_job(j, candidate)))
with tempfile.TemporaryDirectory(prefix='v37-gate-admission-') as directory:
    directory = Path(directory)
    (directory/'engineering_tests.xml').write_bytes((gate.parent/'engineering_tests.xml').read_bytes())
    for label, changed in [('source_manifest', dict(source_sha256={})),
                           ('xml_fingerprint', dict(engineering_xml_sha256='0'*64))]:
        changed_gate = directory/(label+'.json')
        changed_gate.write_text(json.dumps(dict(read(gate), **changed)))
        check('reject_forged_'+label, lambda p=changed_gate: rejects(lambda: candidate.verify_gate(p)))
source = (Path(job['policy_root'])/'scripts/run_femto_nav3d_native.py').read_text()
adapted = adapter.adapted_source(source, False)
check('sim62_adapted_runner_compiles', lambda: compile(adapted, 'v37_sim62_adapted', 'exec'))
assert 'policy.record_packet(result)' in adapted and 'FemtoPolicy=NavigationPolicy' in adapted
checks.append(dict(name='adapted_runner_keeps_current_policy_and_lossless_archive', passed=True))
original = read(O/'prepared_case12/cases20_original.json')
prepared = read(Path(job['cases']))
assert len(prepared['cases']) == 1 and prepared['cases'][0] == next(c for c in original['cases'] if c['id']=='kitchen20_12')
checks.append(dict(name='original_case12_condition_unchanged', passed=True))
scene = read(O/'prepared_case12/scene_adaptation.json')
assert scene['passed'] and len(scene['layers']) == 26 and not scene['missing_assets']
def host_path(value):
    prefix='/workspace/navigation/'
    return R/value[len(prefix):] if value.startswith(prefix) else Path(value)
assert all(sha(host_path(layer['original'])) == layer['original_sha256'] for layer in scene['layers'])
checks.append(dict(name='26_original_scene_layers_and_material_inputs_unchanged', passed=True))
result = dict(passed=True, checks=checks, checks_count=len(checks), frozen_source_files=len(read(C/'source_sha256.json')),
    engineering_gate_sha256=sha(gate), navigation_runs=0, model_calls=0,
    sim_or_renderer_started=False, scope='Read-only admission and offline USD composition; no native execution',
    prepared_output_must_be_reprepared_before_actual_navigation=True)
(O/'integration_validation.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k != 'checks'}))
