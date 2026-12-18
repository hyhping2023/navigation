"""Freeze an explicitly labeled original-start startup recovery regression."""
import argparse
import copy
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rgbnav.evaluation import prepare, read_json, sha256, write_json
from rgbnav.rollout import validate_manifest
from scripts.run_r16_test_all import execute


def freeze(folder, ids, policy_gpus, sim_gpus, config_path=None):
    if (not policy_gpus or len(policy_gpus) != len(sim_gpus)
            or len(set(policy_gpus + sim_gpus)) != len(policy_gpus + sim_gpus)
            or len(policy_gpus) > len(ids)):
        raise ValueError('Use disjoint, equally sized policy/simulator GPU lists')
    config_path = config_path or ROOT / 'config/method_r16_startup_reverse.json'
    manifest = prepare(folder, 'test_same_layout', config_path, max_seconds=120.,
                       case_ids=ids, development=True)
    baseline = ROOT / 'outputs/test_v76_r16_full24_20261027_v2'
    prior = read_json(baseline / 'manifest.json')
    old = {case['id']: case for case in prior['cases']}
    for case in manifest['cases']:
        assert case == old[case['id']], 'Original case or initial state changed'
    current = manifest['adapter_config']
    changes = {key: dict(before=prior['adapter_config'].get(key), after=value)
               for key, value in current.items() if prior['adapter_config'].get(key) != value}
    assert set(changes) <= {'method_revision', 'startup_reverse_reobserve', 'startup_active_observation'}
    reverse_enabled = bool(current.get('startup_reverse_reobserve', {}).get('enabled'))
    active_enabled = bool(current.get('startup_active_observation', {}).get('enabled'))
    settings = current['practical_motion']
    manifest.update(baseline_evaluation=str(baseline), parameters_changed_during_test=False,
        automatic_trial_retries=0, fresh_holdout_result=False, config_changes=changes,
        practical_evaluation=dict(
            position_tolerance_m=settings['evaluation_only_position_tolerance_m'],
            heading_tolerance_rad=settings['evaluation_only_heading_tolerance_rad'],
            target_visible_required=True, collision_forbidden=True, settled_stop_required=True,
            reference_endpoint_is_evaluation_only=True, no_policy_failure_required=True,
            original_strict_score_retained=True, thresholds_declared_before_rollout=True),
        scope='Development regression on already inspected original test cases, from unchanged '
              'original starts. ' + ('Current-map joint forward/reverse selection and bounded partial-turn observations; '
                                     if active_enabled else 'New bounded stage-one reverse recovery; ' if reverse_enabled
                                     else 'Reverse-disabled control using original R16 settings; ') + 'full panorama still '
              'required. Same 120s strict/practical protocol and rendering. No world pose '
              'or reference endpoint used for control. Synchronous physics pauses during '
              'inference; not evidence of wall-clock real-time control.')
    validate_manifest(manifest, development=True)
    write_json(folder / 'manifest.json', manifest)
    (folder / 'episodes').mkdir(); (folder / 'policy_outputs').mkdir()
    workers = []
    for index, (policy_gpu, sim_gpu) in enumerate(zip(policy_gpus, sim_gpus)):
        worker = folder / 'workers' / f'worker_{index:02d}'
        (worker / 'episodes').mkdir(parents=True)
        part = copy.deepcopy(manifest)
        part['cases'] = manifest['cases'][index::len(policy_gpus)]
        selected_ids = [case['id'] for case in part['cases']]
        part.update(subset=True, purpose='development_replay', parent_evaluation=str(folder),
                    case_selection=dict(explicit_ids=selected_ids, selected_ids=selected_ids))
        validate_manifest(part, development=True)
        write_json(worker / 'manifest.json', part)
        write_json(worker / 'config.json', current)
        write_json(worker / 'status.json', dict(phase='prepared', expected_episodes=len(selected_ids)))
        for case in part['cases']:
            (folder / 'episodes' / case['id']).symlink_to(
                Path('..') / 'workers' / worker.name / 'episodes' / case['id'])
        workers.append(dict(index=index, folder=str(worker), policy_gpu=policy_gpu, sim_gpu=sim_gpu,
            policy_port=19640+index, kit_port=9170+index, case_ids=selected_ids))
    write_json(folder / 'parallel_plan.json', dict(workers=workers, container='team-gpu7', remote='fyp',
        fresh_simulator_per_case=True, independent_policy_and_map_state=True, automatic_trial_retries=0))
    sources = dict(manifest['evaluation_source_sha256'])
    for name in ['scripts/run_r16_test_all.py', 'scripts/run_startup_reverse_retest.py',
                 'scripts/run_slam_handoff_kit.py', 'scripts/serve_r16_transport.py',
                 str(config_path.relative_to(ROOT))]:
        sources[name] = sha256(ROOT / name)
    for name, digest in sources.items():
        assert sha256(ROOT / name) == digest
        target = folder / 'source_snapshot' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, target)
    baseline_protected = {str(p.relative_to(baseline)): sha256(p)
                          for p in [baseline / 'index.html', baseline / 'manifest.json',
                                    baseline / 'summary.json', baseline / 'full_test_analysis.json']}
    write_json(folder / 'preflight.json', dict(passed=True, cases=ids,
        original_initializations_and_references=True, config_changes=changes,
        changed_runtime_sources=[name for name, digest in manifest['evaluation_source_sha256'].items()
                                 if prior['evaluation_source_sha256'].get(name) != digest],
        baseline_protected_sha256=baseline_protected, source_snapshot_sha256=sources,
        automatic_trial_retries=0))
    if active_enabled:
        previous = ROOT / 'outputs/startup_reverse_regression_20261027_v1'
        names = ['index.html', 'manifest.json', 'summary.json', 'startup_reverse_analysis.json',
                 'reverse_disabled_control_comparison.json', 'final_integrity_validation.json']
        write_json(folder / 'prior_startup_evidence_sha256.json', dict(evaluation=str(previous),
            sha256={name:sha256(previous / name) for name in names}))
    write_json(folder / 'pipeline_status.json', dict(phase='prepared', expected_episodes=len(ids)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--execute-only', action='store_true')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--config', type=Path)
    parser.add_argument('--policy-gpus', type=int, nargs='+', default=[0, 1, 2])
    parser.add_argument('--sim-gpus', type=int, nargs='+', default=[5, 6, 7])
    parser.add_argument('--case-ids', nargs='+', default=[
        'task_000049_a00', 'task_000112_a00', 'task_000127_a00', 'task_000009_a00'])
    args = parser.parse_args(); folder = args.output.resolve()
    if not args.execute_only:
        if not 1 <= len(args.case_ids) <= 4: raise ValueError('Use one to four explicit cases')
        freeze(folder, args.case_ids, args.policy_gpus, args.sim_gpus,
               args.config.resolve() if args.config else None)
    if not args.prepare_only: execute(folder)


if __name__ == '__main__': main()
