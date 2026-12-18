"""Produce completion evidence only after all original tasks and checks finish."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
PRE = ROOT / 'depth_method/outputs/femto_full36_20261029_preflight_v1'
NATIVE = ROOT / 'depth_method/outputs/femto_full36_native_20261029_v1'
REPORT = ROOT / 'depth_method/outputs/femto_full36_review_20261029_v1'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    manifest = read(PRE / 'setup_manifest.json')
    ids = [c['id'] for c in manifest['cases']]
    assert len(ids) == len(set(ids)) == 36
    original = ROOT / 'depth_method/outputs/femto_clear_spin_cases_20261029_v1/setup_manifest.json'
    assert original.read_bytes() == (PRE / 'setup_manifest.json').read_bytes()
    summary = read(REPORT / 'summary.json')
    validation = read(PRE / 'validation_final.json')
    leases = read(PRE / 'lease_batch_receipt.json')
    browser = read(REPORT / 'browser_validation.json')
    display_grid = read(PRE / 'html_grid_aggregation_receipt.json')
    assert validation['passed'] and leases['cases']==36
    assert {c['case'] for c in summary['cases']} == set(ids)
    assert summary['completed'] == 36
    assert browser.get('passed') and browser['case_count'] == len(browser['media']) == 36, browser
    assert set(display_grid['cases_verified']) == set(ids)
    scene_hashes = read(PRE / 'scene_layer_sha256.json')
    frozen_hashes = read(PRE / 'frozen_source_sha256.json')
    scene_changed = [name for name, value in scene_hashes.items() if sha(ROOT / name) != value]
    frozen_changed = [name for name, value in frozen_hashes.items() if sha(PRE / 'frozen_source' / name) != value]
    assert not scene_changed and not frozen_changed, (scene_changed, frozen_changed)
    results = [read(NATIVE / name / 'result.json') for name in ids]
    assert all(read(REPORT / 'media' / name / 'complete.json')['complete'] for name in ids)
    per_case_leases = [read(PRE / 'leases' / (name + '.json')) for name in ids]
    safety_passed_cases=sum(x['passed'] for x in per_case_leases)
    assert sum(len(x['rejected_commands']) for x in per_case_leases)==leases['rejected_commands']
    tests = ET.parse(PRE / 'tests_final.xml').getroot()
    suites = [tests] if tests.tag == 'testsuite' else list(tests)
    test_count = sum(int(s.attrib['tests']) for s in suites)
    assert test_count == 101
    assert not sum(int(s.attrib.get('errors', 0)) + int(s.attrib.get('failures', 0)) for s in suites)
    diagnostics = []
    for setup, result, audit in zip(manifest['cases'], results, per_case_leases):
        decisions = [json.loads(line) for line in (NATIVE / setup['id'] / 'decisions.jsonl').read_text().splitlines()]
        diagnostics.append(dict(
            case=setup['id'], group=setup['group'], requested_target=setup['target'],
            active_target=decisions[-1]['goal_category'], outcome=result['outcome'],
            source_confirmed=bool(result['leg_results']), target_leg_executed=bool(result['leg_results']),
            stage3_entered=any(d['stage'] == 3 for d in decisions),
            stage3_nonzero_commands=sum(d['stage'] == 3 and any(d['command_vw']) for d in decisions),
            estimated_target_seen=any('measured_target' in d for d in decisions),
            image_mask_frames=next(c['mask_frames'] for c in summary['cases'] if c['case'] == setup['id']),
            audited_nonzero_commands=sum(audit['nonzero_commands_by_stage'].values())))
    receipt = dict(
        complete=True, completed_at_utc=datetime.now(timezone.utc).isoformat(),
        scope='36_original_task_units_once_each_under_frozen_full36_close_v3_development_protocol',
        actual_native_executions=36, unique_task_units=36, automatic_policy_retries=0,
        original_manifest_sha256=sha(original), starts_and_target_order_unchanged=True,
        strict=summary['strict'], practical=summary['practical'], collisions=summary['collisions'],
        weighted_strict=summary['weighted_strict'], weighted_practical=summary['weighted_practical'],
        semantic_calls=summary['model_calls'], engineering_tests_passed=test_count,
        estimated_target_cases=summary['any_estimated_target_cases'],
        continuous_target_legs_executed=summary['continuous_target_legs_executed'],
        outcome_counts=dict(Counter(r['outcome'] for r in results)),
        audited_nonzero_commands=leases['nonzero_commands'],
        all_lease_and_early_braking_replays_passed=leases['passed'],
        safety_replay_passed_cases=safety_passed_cases,
        safety_replay_failed_cases=[name for name,audit in zip(ids,per_case_leases)if not audit['passed']],
        rejected_replay_commands=leases['rejected_commands'],
        safety_replay_diagnostic='lease_replay_diagnostic.json; unresolved; quantisation_only_cause_not_proven',
        navigation_acceptance_passed=False,
        all_36_videos_embedded_in_offline_html=True, browser_validation_passed=True,
        display_grid_aggregation='10cm: any_original_cell_occupied; all_original_cells_free',
        frozen_policy_files_verified=len(frozen_hashes), scene_layers_verified=len(scene_hashes),
        original_released_radar_and_depth_sources_unchanged=True,
        initial_prior_radius_m=.5, prior_moved_or_expanded=False,
        sensor='single_fixed_nominal_Femto_RGBD; no_lidar_IMU_or_GT_policy_input',
        real_robot_execution=False, real_time_acceptance=False, independent_heldout=False,
        source_of_target_markers='policy_camera_estimates_only; missing_geometry_never_filled_from_GT',
        historical_scores_rewritten=False, case_diagnostics=diagnostics)
    (PRE / 'completion_receipt.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    (REPORT / 'completion_receipt.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    presentation = [Path(__file__), *(ROOT / 'depth_method/scripts').glob('*full36*'),
                    ROOT / 'depth_method/scripts/build_three_stage_report.py',
                    ROOT / 'depth_method/scripts/replay_three_stage_leases.py']
    script_hashes = {str(p.relative_to(ROOT)): sha(p) for p in presentation if p.is_file()}
    archive = PRE / 'final_reporting_source'
    for name in script_hashes:
        dest = archive / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, dest)
    browser_script = Path('/tmp/femto_full36_browser_qa.js')
    shutil.copy2(browser_script, archive / browser_script.name)
    script_hashes[browser_script.name] = sha(browser_script)
    (PRE / 'final_reporting_source_sha256.json').write_text(json.dumps(script_hashes, indent=2) + '\n')
    inventory = {}
    for path in sorted(REPORT.rglob('*')):
        if path.is_file() and path.name != 'final_artifact_inventory.json':
            inventory[str(path.relative_to(REPORT))] = dict(bytes=path.stat().st_size, sha256=sha(path))
    (REPORT / 'final_artifact_inventory.json').write_text(json.dumps(inventory, indent=2) + '\n')
    print(json.dumps({k: v for k, v in receipt.items() if k != 'case_diagnostics'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
