"""Freeze this independently versioned generation before engineering/native runs."""
import ast,hashlib,json,os,subprocess,sys
from pathlib import Path
OUT=Path(__file__).resolve().parents[1];ROOT=OUT.parents[2]
C=ROOT/'depth_method/candidates/rgbd-v4-target-centered-v17'
P=C.with_name('rgbd-v4-target-centered-v16')
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
env=dict(os.environ,TMPDIR='/dev/shm',PYTHONDONTWRITEBYTECODE='1',PYTEST_DISABLE_PLUGIN_AUTOLOAD='1',
    OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONPATH=os.pathsep.join([str(C/'source/depth_method'),str(C/'source/our_method')]))
collection=subprocess.run([str(ROOT/'our_method/.venv/bin/python'),'-m','pytest',
    str(C/'tests/test_v4_committed_staging.py'),'--collect-only','-q'],capture_output=True,text=True,env=env,check=True)
(OUT/'new_test_collection.log').write_text(collection.stdout)
names=[s.split('::',1)[1] for s in collection.stdout.splitlines() if '::test_' in s]
expected=read(P/'expected_test_cases.json')+[['depth_method.tests.test_v4_committed_staging',n] for n in names]
write(C/'expected_test_cases.json',expected)
parent=read(P/'source_sha256.json');paths=set(parent)
paths.update(str(p.relative_to(C/'source')) for p in (C/'source/depth_method/rgbd_v4').glob('*.py'))
paths.update(['depth_method/config/femto_depth_v4_target_centered_v17.json','depth_method/evaluation/target_centered.py','depth_method/evaluation/visible_target.py','depth_method/evaluation/operable.py'])
hashes={n:sha(C/'source'/n) for n in sorted(paths)}
for n in hashes:
    if n.endswith('.py'):ast.parse((C/'source'/n).read_text(),filename=n)
write(C/'source_sha256.json',hashes)
changed=[n for n in parent if hashes[n]!=parent[n]];added=sorted(paths-set(parent))
release=read(P/'release.json');release.update(selected_version='rgbd-v4-target-centered-dev-v17',
    policy_revision='rgbd-v4-target-centered-dev-v17',generation='rgbd-v4',
    source_manifest_sha256=sha(C/'source_sha256.json'),entry_sha256=sha(C/'run.py'),
    parent_source_manifest_sha256=sha(P/'source_sha256.json'),expected_test_cases_sha256=sha(C/'expected_test_cases.json'),
    frozen_source_files=len(hashes),modified_parent_source_files=len(changed),added_parent_source_files=len(added),
    modified_parent_paths=changed,added_parent_paths=added,
    pre_native_revision='committed_staging_goal_and_joint_view_entry',map_temporal_policy_changed=False,sensor_contract_changed=False,
    map_generation_changed=False,map_geometric_rule_changed=False,
    staging_plan_contract=dict(route_reconnect_keeps_goal=True,temporary_view_waypoint_separate=True,complete_mask_extent_is_prediction_only=True,combined_view_move=True,maximum_staging_gap_m=.5),
    controller_arrival_profile_changed=False,new_arrival_protocol='workarea_front_aligned_v1',
    original_scores_preserved=True,multi_goal_budget_user_authorized=True,
    navigation_budget_contract=dict(single_goal_seconds=120.,multi_goal_seconds=240.,startup_seconds=45.),
    identity_refresh_contract_changed=False,
    completed_view_bridge_contract=dict(maximum_source_age_s=24.,maximum_translation_m=.24,minimum_current_depth_sources=2,minimum_interval_s=.2,source_time_restamped=False,original_entry_budget_s=24.,original_entry_translation_m=.35),
    pre_entry_joint_heading_contract=dict(front_tolerance_source='operable.entry_yaw_rad',center_tolerance_source='v4.horizontal_center_tolerance',motion_gate_unchanged=True),
    optional_task_loop_closure=False,tracking_loss_recovery_unchanged=True,tracking_thresholds_unchanged=True,measured_motion_initialization=True,pivot_translation_handover_guard=True,bearing_prefix_origin='current_robot_pose',
    temporal_tile_restore_preserves_original_times=True,
    same_instance_stopped_measurement_consensus=True,
    local_entry_reference_contract=dict(fresh_horizontal_source_before_entry=True,
        maximum_s=24.,maximum_translation_m=.35,source_time_restamped=False,
        current_depth_corroboration_required=True,localization_acceptance_relaxed=False))
write(C/'release.json',release)
plan=read(OUT/'experiment_plan.json');plan.update(source_files=len(hashes),required_test_cases=len(expected),new_tests=len(names),
    current_scene_selection_sha256=sha(ROOT/'classroom_scene/current_evaluation.json'),
    cases_sha256=sha(ROOT/'classroom_scene/tasks/scanned_kitchen_blackboard_v2/cases20.json'),
    gpu_pairs=[dict(native=1,semantic=4)],
    engineering_gate_path='engineering/engineering_gate.json',engineering_reexecuted=True,
    conditional_repeats=dict(after_first_new_protocol_transfer_success=2,automatic_parameter_tuning=False))
write(OUT/'experiment_plan.json',plan)
write(OUT/'candidate_change_scope.json',dict(changed=changed,added=added,source_files=len(hashes),
    original_tests_edited=False,new_tests=len(names),required_checks=len(expected),
    original_scoring_preserved=True,new_arrival_protocol=release['new_arrival_protocol'],
    height_band_unchanged=True,ray_column_map_unchanged=True,body_margin_unchanged=True,
    controller_arrival_changed=False,localization_dense_fallback_added=True,old_results_preserved=True))
write(OUT/'protected_artifact_baseline.json',dict(map_and_suite_sha256=read(ROOT/'classroom_scene/current_evaluation.json')['map_and_suite_sha256'],
    official_depth=sha(ROOT/'depth_method/final_selection.json'),official_radar=sha(ROOT/'our_method/final_selection.json'),
    parent_source_manifest=sha(P/'source_sha256.json')))
print(json.dumps(dict(source_files=len(hashes),new_tests=len(names),total_checks=len(expected))),flush=True)
