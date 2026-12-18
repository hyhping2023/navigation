"""Check frozen v38 through the same three-goal Sim 6.2 entry off-line."""
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
CANDIDATE = ROOT/'depth_method/candidates/rgbd-v4-target-centered-v38'
TRIAL = OUT.with_name('v4_three_goal_20261118_v37')
read = lambda p: json.loads(p.read_text())
sha = lambda p: sha256(p.read_bytes()).hexdigest()


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    gate = Path(sys.argv[1])
    folder = OUT/'prepared_case12'
    candidate = load('fridge_v38_candidate', CANDIDATE/'run.py')
    trial = load('existing_three_goal_integration', TRIAL/'run_sim62_three.py')
    adapter, validate = trial.configure_adapter(candidate)
    job = read(folder/'runs/kitchen20_12/run_config.json')
    trial_job = dict(job, continuous_trial=trial.CHAIN)
    receipt = validate(trial_job)
    assert receipt['passed'] and receipt['policy_revision']=='rgbd-v4-target-centered-dev-v38'
    assert receipt['original_engineering_checks']==2671
    assert receipt['acceptance_basis']=='practical_success'
    forbidden = [
        dict(trial_job, duration_s=360.),
        dict(trial_job, restore_session='foreign'),
        dict(trial_job, goal_profile='rgbd-v4-target-centered-dev-v37'),
        dict(trial_job, semantic_detector=False),
        dict(trial_job, continuous_trial=dict(trial.CHAIN, goals=['board','fridge','sink'])),
    ]
    for changed in forbidden:
        try:
            validate(changed)
        except (ValueError, AssertionError):
            continue
        raise AssertionError('Unadmitted case accepted')
    original = (Path(job['policy_root'])/'scripts/run_femto_nav3d_native.py').read_text()
    adapted = adapter.adapted_source(original, False)
    compile(adapted, 'v38_sim62_three_goal', 'exec')
    assert 'FemtoPolicy=NavigationPolicy' in adapted and 'policy.set_goal(next_goal)' in adapted
    assert 'policy.record_packet(result)' in adapted
    scene = read(folder/'scene_adaptation.json')
    assert scene['passed'] and len(scene['layers'])==26 and not scene['missing_assets']
    protected = read(OUT/'protected_before.json')
    assert all(sha(ROOT/name)==h for name,h in protected.items())
    result = dict(passed=True, admission=receipt, invalid_variants_rejected=len(forbidden),
        scene_layers=len(scene['layers']), verified_v37_and_registry_inputs=len(protected),
        engineering_gate_sha256=sha(gate), adapted_runner_sha256=sha256(adapted.encode()).hexdigest(),
        compiled_three_goal_adapter=True, navigation_runs=0, model_calls=0)
    (OUT/'admission_validation.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='admission'}))


if __name__ == '__main__':
    main()
