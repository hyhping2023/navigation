"""Publish one verified run and register only its actual execution counts."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import subprocess

OUT=Path(__file__).resolve().parents[1]
ROOT=OUT.parents[2]
CASE=OUT/'runs/kitchen20_12'
def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')

def main():
    required=['faucet_measurement_analysis.json','view_conflict_analysis.json','route_behavior_summary.json','route_continuation_validation.json','verification.json','v4_execution_validation.json','v25_behavior_validation.json',
              'range_behavior_validation.json','failure_chain.json','continuous_transfer_validation.json','near_field_analysis.json',
              'robot_visual_validation.json','material_comparison_validation.json',
              'metal_material_source_audit.json','browser_validation.json',
              'alignment_validation.json','media_validation.json','scene_adaptation.json']
    for name in required:assert read(OUT/name)['passed'],name
    result=read(CASE/'result.json');status=read(OUT/'single_status.json')
    assert status['status']=='complete' and status['attempts']==1 and status['automatic_retries']==0
    assert result['frames']>0 and result['complete_navigation_executions']==1
    for proc in status['processes']:assert not Path('/proc',str(proc['pid'])).exists(),proc
    # Check container command lines for this unique output, not unrelated jobs.
    script="from pathlib import Path\nimport os\ntarget="+repr(str(OUT.resolve()))+"\nfor p in Path('/proc').iterdir():\n if not p.name.isdigit() or int(p.name)==os.getpid():continue\n try:args=(p/'cmdline').read_bytes().split(b'\\0')\n except (FileNotFoundError,PermissionError):continue\n if any(a.decode(errors='ignore').startswith(target) for a in args):print(p.name)\n"
    check=subprocess.run(['docker','exec','team-gpu7','python3','-c',script],capture_output=True,text=True,check=True)
    assert not check.stdout.strip(),check.stdout
    source=read(OUT/'frozen_source_sha256.json')
    assert len(source)==518
    for name,digest in source.items():
        assert sha(OUT/'frozen_source'/name)==sha(CASE/'source_snapshot'/name)==digest,name
    protected=read(OUT/'protected_before.json')
    changed_before=[p for p,h in protected.items() if sha(ROOT/p)!=h]
    preceding=OUT.with_name('kitchen20_sim62_transfer12_v24_20261117_v1')
    prior_update=read(preceding/'evaluation_registry_update.json')
    assert read(preceding/'delivery_receipt.json')['passed'] and prior_update['before_sha256']==protected['classroom_scene/current_evaluation.json']
    assert prior_update['after_sha256']==sha(ROOT/'classroom_scene/current_evaluation.json')
    assert changed_before==['classroom_scene/current_evaluation.json'],changed_before
    write(OUT/'preceding_trial_registry_update.json',dict(passed=True,preceding_run='v24',update=prior_update,
        preparation_registry_preserved=str(OUT/'registration_before.json'),both_runs_audited_before_sequential_publication=True))
    summary=read(OUT/'summary.json')['run'];scores=read(OUT/'v4_task_scores.json')
    media=read(OUT/'media_validation.json')['videos'][0]
    gate=read(OUT/'engineering/frozen_policy_gate.json')
    assert gate['passed']==gate['total']==2523 and gate['all_tests_executed'] and gate['all_checks_passed']
    publication=dict(passed=True,formal_executions=1,automatic_retries=0,
        frozen_source_files=518,matching_reused_engineering_checks=2523,
        full_engineering_reexecuted_this_run=False,embedded_full_video=True,
        original_frames=result['frames'],video_frames=media['frames'] if 'frames' in media else None,
        video_fps=5,video_width=960,video_height=360,all_diagnostics_causal=True,
        source_archived_before_run=True,own_processes_exited=True,
        original_result_sha256=sha(CASE/'result.json'),original_decisions_sha256=sha(CASE/'decisions.jsonl'),
        html_sha256=sha(OUT/'index.html'),historical_protected_count_before_registry_update=len(protected),
        GT_used_for_policy=False,new_model_training=False)
    write(OUT/'publication_validation.json',publication)
    registry_path=ROOT/'classroom_scene/current_evaluation.json'
    before=read(registry_path);assert sha(registry_path)==prior_update['after_sha256']
    after=json.loads(json.dumps(before));relative=str(OUT.relative_to(ROOT))
    entry=dict(path=relative,report=relative+'/index.html',policy='rgbd-v4-target-centered-dev-v25',
        generation='rgbd-v4',suite=before['selected_suite'],cases=['kitchen20_12'],
        scene_revision_at_execution='sink-facing-arrival-20261116',scores_apply_to_corrected_scene=True,
        renderer='isaacsim_rtx',runtime='Isaac Lab v3.0.0 / Isaac Sim 6.2.0.0 (embedded build rc.14)',
        completed_results=1,distinct_initial_cases=1,new_distinct_initial_cases=0,
        new_arrival_protocol='workarea_front_aligned_v1',v4_successes=scores['successes'],
        strict=int(summary['strict_success']),practical=int(summary['practical_success']),
        collisions=summary['contacts'],frames=result['frames'],semantic_calls=result['semantic_calls'],
        tracking_failed_frames=summary['tracking_failed_frames'],max_posthoc_position_error_m=summary['max_position_error_m'],
        source_completed=summary['source_completed'],second_leg_started=summary['second_leg_started'],
        outcome=result['outcome'],sim_seconds=result['sim_seconds'],navigation_retries=0,
        engineering_checks=2523,engineering_gate_reused=True,policy_source_files=518,
        default_final_policy_changed=False,real_time_accepted=False,hardware_accepted=False,
        faucet_anchor_enabled=bool(read(OUT/'view_conflict_analysis.json')['calibrations']),prior_current_task_execution='v24_entry_wiring_failure',total_current_task_executions=2,
        cases_results=[dict(case='kitchen20_12',outcome=result['outcome'],success=bool(scores['successes']),
                            source_completed=summary['source_completed'],second_leg_started=summary['second_leg_started'])])
    for key in ['latest_evaluation','latest_navigation_evaluation']:
        after['before_v25_transfer12_20261117_'+key]=before.get(key)
        after[key]=entry
    after.update(navigation_runs=before['navigation_runs']+1,
                 semantic_model_calls=before['semantic_model_calls']+result['semantic_calls'],
                 corrected_scene_navigation_runs=before['corrected_scene_navigation_runs']+1,
                 latest_single_case_report=entry['report'],v25_continuous_transfer_20261117=entry)
    changes=sorted(k for k in before.keys()|after.keys() if before.get(k)!=after.get(k))
    allowed=['before_v25_transfer12_20261117_latest_evaluation','before_v25_transfer12_20261117_latest_navigation_evaluation',
             'latest_evaluation','latest_navigation_evaluation','navigation_runs','semantic_model_calls',
             'corrected_scene_navigation_runs','latest_single_case_report','v25_continuous_transfer_20261117']
    assert changes==sorted(allowed),changes
    old_sha=sha(registry_path);write(registry_path,after)
    update=dict(passed=True,path=str(registry_path.relative_to(ROOT)),before_sha256=old_sha,
                after_sha256=sha(registry_path),changed_top_level_keys=changes,
                before_navigation_runs=before['navigation_runs'],after_navigation_runs=after['navigation_runs'],
                before_semantic_calls=before['semantic_model_calls'],after_semantic_calls=after['semantic_model_calls'],
                default_final_policy_changed=False,scene_or_task_hashes_changed=False,previous_latest_evaluation_archived=True)
    write(OUT/'evaluation_registry_update.json',update)
    unchanged={p:sha(ROOT/p)==h for p,h in protected.items()}
    assert [p for p,v in unchanged.items() if not v]==['classroom_scene/current_evaluation.json']
    required+=['preceding_trial_registry_update.json','publication_validation.json','evaluation_registry_update.json','summary.json','recording_metadata_limitations.json']
    receipt=dict(passed=True,finished_utc=datetime.now(timezone.utc).isoformat(),report=entry['report'],
        candidate=entry['policy'],formal_executions=1,automatic_retries=0,task_success=bool(scores['successes']),
        source_completed=summary['source_completed'],second_leg_started=summary['second_leg_started'],
        outcome=result['outcome'],sim_seconds=result['sim_seconds'],frames=result['frames'],SAM_calls=result['semantic_calls'],
        contacts=summary['contacts'],tracking_failed_frames=summary['tracking_failed_frames'],
        original_result_sha256=sha(CASE/'result.json'),original_decisions_sha256=sha(CASE/'decisions.jsonl'),
        frozen_source_files=518,engineering_checks_reused=2523,engineering_reexecuted_this_run=False,
        own_processes_exited=True,old_protected_files=len(protected),byte_identical_protected_files=sum(unchanged.values()),
        authorized_registry_only_change=update,cumulative_navigation_runs=after['navigation_runs'],
        cumulative_SAM_calls=after['semantic_model_calls'],default_policy_changed=False,
        real_time_accepted=False,hardware_accepted=False,html_sha256=sha(OUT/'index.html'),
        evidence_sha256={name:sha(OUT/name) for name in required},
        audit_tooling_sha256={p.name:sha(p) for p in sorted((OUT/'audit_tools').glob('*.py'))})
    write(OUT/'delivery_receipt.json',receipt)
    print(json.dumps({k:v for k,v in receipt.items() if k not in ('evidence_sha256','audit_tooling_sha256','authorized_registry_only_change')},ensure_ascii=False))

if __name__=='__main__':main()
