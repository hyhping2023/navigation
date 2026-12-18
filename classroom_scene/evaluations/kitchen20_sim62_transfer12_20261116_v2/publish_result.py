"""Register the verified single run, preserving all earlier experiment records."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
REL = str(OUT.relative_to(ROOT))


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


assert not (OUT / 'delivery_receipt.json').exists(), 'Already registered; never count twice'
for name in ['verification', 'v4_execution_validation', 'source_preservation',
             'robot_visual_validation', 'continuous_transfer_validation',
             'alignment_validation', 'media_validation', 'browser_validation']:
    assert read(OUT / (name + '.json'))['passed'], name
before = read(OUT / 'registration_before.json')
registration_path = ROOT / 'classroom_scene/current_evaluation.json'
current = read(registration_path)
assert current == before, 'Concurrent registration changes require reconciliation'
result = read(OUT / 'runs/kitchen20_12/result.json')
run = read(OUT / 'summary.json')['run']
scores = read(OUT / 'v4_task_scores.json')
entry = dict(path=REL, report=REL + '/index.html', policy='rgbd-v4-target-centered-dev-v17',
    generation='rgbd-v4', suite='scanned-kitchen20-v2', cases=['kitchen20_12'],
    scene_revision_at_execution='sink-facing-arrival-20261116',
    scores_apply_to_corrected_scene=True, renderer='isaacsim_rtx',
    runtime='Isaac Lab v3.0.0 / Isaac Sim 6.2.0.0 (embedded build rc.14)',
    completed_results=1, distinct_initial_cases=1, new_distinct_initial_cases=0,
    new_arrival_protocol='workarea_front_aligned_v1', v4_successes=scores['successes'],
    strict=int(run['strict_success']), practical=int(run['practical_success']),
    collisions=run['contacts'], frames=result['frames'], semantic_calls=result['semantic_calls'],
    tracking_failed_frames=run['tracking_failed_frames'],
    max_posthoc_position_error_m=run['max_position_error_m'],
    cases_results=[dict(case='kitchen20_12', outcome=result['outcome'],
        sim_seconds=result['sim_seconds'], strict=run['strict_success'],
        practical=run['practical_success'], v4_success=run['front_aligned_success'],
        source_completed=run['source_completed'], second_leg_started=run['second_leg_started'])],
    engineering_checks=2284, engineering_checks_passed=2284, engineering_reexecuted=False,
    frozen_source_files=485, full_source_and_semantic_and_brake_replay_passed=True,
    actual_runtime_contract_passed=True, automatic_retries=0, automatic_parameter_tuning=False,
    real_time_accepted=False, hardware_accepted=False, arm_operation_validated=False,
    old_scores_rewritten=False, sensor_mode='existing nominal WFOV unchanged')
current['before_transfer12_20261116_latest_evaluation'] = before['latest_evaluation']
current['before_transfer12_20261116_latest_navigation_evaluation'] = before['latest_navigation_evaluation']
current.update(navigation_runs=before['navigation_runs'] + 1,
    semantic_model_calls=before['semantic_model_calls'] + result['semantic_calls'],
    latest_evaluation=entry, latest_navigation_evaluation=entry,
    corrected_scene_navigation_runs=1, latest_single_case_report=REL + '/index.html',
    continuous_transfer_20261116=entry)
release = current['final_navigation_release']
release['completed_navigation_results'] += 1
release['latest_runtime_report'] = REL + '/index.html'
release['completed_navigation_results_scope'] = 'V17 Sim 6.2: original 14 pre-correction records plus one corrected-scene case12; not one homogeneous success-rate cohort'
release['scene_revision_execution_counts'] = dict(original_pre_visual_fix=14, sink_facing_arrival_20261116=1)
write(registration_path, current)
manifest_path = ROOT / 'classroom_scene/scene_manifest.json'
manifest = read(manifest_path)
write(OUT / 'scene_manifest_before.json', manifest)
manifest.update(navigation_runs=current['navigation_runs'], semantic_model_calls=current['semantic_model_calls'],
    latest_navigation_report=REL.removeprefix('classroom_scene/') + '/index.html',
    latest_single_case_report=REL.removeprefix('classroom_scene/') + '/index.html',
    corrected_scene_navigation_runs=1, status='corrected_scene_one_continuous_case_evaluated_20261116')
write(manifest_path, manifest)
sources = {str(path.relative_to(ROOT)):sha(path) for path in [
    ROOT / 'depth_method/compat/isaaclab3_sim62' / name for name in [
        'prepare.py', 'entry.py', 'sensor_bridge.txt', 'renderer_service.py', 'scene_adapter.py',
        'verify.py', 'score.py', 'single_report.py', 'side_panel_report.py', 'validate_single_report.js']]}
sources.update({str(path.relative_to(ROOT)):sha(path) for path in [
    OUT / 'run_single.py', OUT / 'finish_checks.py', Path(__file__).resolve()]})
write(OUT / 'integration_source_sha256.json', dict(
    scope='Integration and report tools as published; later archive/selector fixes are not policy changes',
    files=sources,
    actual_runtime_sources={str(path.relative_to(ROOT)):sha(path) for path in [
        OUT / 'runs/kitchen20_12/adapted_native_runner.py',
        OUT / 'runs/kitchen20_12/compatibility_source.json',
        OUT / 'shared_renderer/renderer_service_source.py']},
    frozen_execution_policy_source='frozen_source_sha256.json',
    per_case_post_run_archive_provenance='runs/kitchen20_12/source_archive_receipt.json'))
receipt = dict(completed=True, published_utc=datetime.now(timezone.utc).isoformat(),
    report=REL + '/index.html', html_sha256=sha(OUT / 'index.html'),
    added_navigation_runs=1, unique_case_ids=['kitchen20_12'], automatic_navigation_retries=0,
    result=result['outcome'], simulation_seconds=result['sim_seconds'],
    task_successes=scores['successes'], source_completed=run['source_completed'],
    second_leg_started=run['second_leg_started'], obstacle_contact_count=run['contacts'],
    frames=result['frames'], added_semantic_calls=result['semantic_calls'],
    cumulative_navigation_runs=current['navigation_runs'],
    cumulative_semantic_calls=current['semantic_model_calls'],
    frozen_source_files=485, frozen_source_and_parameters_unchanged=True,
    original_engineering_gate_reused=2284, complete_engineering_suite_reexecuted=False,
    original_scene_and_material_files_unchanged=True, old_reports_results_decisions_preserved=True,
    scene_revision='sink-facing-arrival-20261116', embedded_videos=1,
    video_width=960, video_height=360, fps=5, right_panel_diagnostics_from_current_run=True,
    preflight_navigation_runs=0, preflight_model_calls=0,
    preparation_system_python_failure=dict(output='kitchen20_sim62_transfer12_20261116_v1',
        navigation_frames=0, model_calls=0),
    verification='verification.json', actual_runtime_contract='v4_execution_validation.json',
    source_preservation='source_preservation.json', robot_visuals='robot_visual_validation.json',
    continuous_transfer='continuous_transfer_validation.json', alignment='alignment_validation.json',
    browser='browser_validation.json', real_time_accepted=False, hardware_accepted=False,
    arm_operation_validated=False, single_case_not_broad_stability_acceptance=True)
write(OUT / 'delivery_receipt.json', receipt)
print(json.dumps(receipt, ensure_ascii=False))
