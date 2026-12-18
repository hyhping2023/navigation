import json,hashlib
from datetime import datetime,timezone
from pathlib import Path
O=Path(__file__).resolve().parent;R=O.parents[2]
read=lambda p:json.loads(p.read_text())
trials=[]
for name in ['kitchen20_sim62_sink03_v29_local_20261117_r1','kitchen20_sim62_sink03_v30_local_20261118_r1','kitchen20_sim62_sink03_v33_local_20261118_r1','kitchen20_sim62_sink03_v35_local_20261118_r1',*[f'kitchen20_sim62_sink03_v36_local_20261118_r{i}' for i in (1,2,3)],'kitchen20_sim62_transfer12_v36_20261118_v1']:
 e=R/'classroom_scene/evaluations'/name
 for p in (e/'runs').glob('*/result.json'):
  v=read(p);trials.append(dict(case=str(p.parent.relative_to(R)),policy=v['policy_revision'],outcome=v['outcome'],sim_seconds=v['sim_seconds'],frames=v['frames'],navigation_SAM_calls=v['semantic_calls'],contacts=len(v['contacts'])))
s=read(O/'local_suite_status.json')
active=[]
for attempt in s['attempts']:
 case=R/attempt['case']
 if not(case/'result.json').exists():
  active.append(dict(case=attempt['case'],progress=read(case/'progress.json') if (case/'progress.json').exists() else None,actual_completed_semantic_receipts=len(list((case/'inference').glob('*.response.npz')))))
continuous_file=O/'continuous_status.json'
continuous=read(continuous_file) if continuous_file.exists() else None
continuous_case=R/'classroom_scene/evaluations/kitchen20_sim62_transfer12_v36_20261118_v1/runs/kitchen20_12'
if continuous is not None and not(continuous_case/'result.json').exists():
 try:progress=read(continuous_case/'progress.json') if (continuous_case/'progress.json').exists() else None
 except json.JSONDecodeError:progress=dict(observation='write_in_progress_repoll_same_live_job')
 active.append(dict(case=str(continuous_case.relative_to(R)),progress=progress,actual_completed_semantic_receipts=len(list((continuous_case/'inference').glob('*.response.npz')))))
registry=read(R/'classroom_scene/current_evaluation.json')
registry_unchanged=hashlib.sha256((R/'classroom_scene/current_evaluation.json').read_bytes()).hexdigest()=='1bdf9d14292087c1727043bc6d9804c09b9a9dcc5d513625ff436d671802352e'
ledger=dict(status='ongoing_goal_not_published',updated_utc=datetime.now(timezone.utc).isoformat(),baseline_navigation_runs=89,baseline_navigation_SAM_calls=20585,new_completed_navigation_runs=len(trials),new_navigation_SAM_calls=sum(t['navigation_SAM_calls'] for t in trials),cumulative_completed_navigation_runs=89+len(trials),cumulative_completed_navigation_SAM_calls=20585+sum(t['navigation_SAM_calls'] for t in trials),trials=trials,ongoing_attempts=active,local_suite_status=s['status'],continuous_status=None if continuous is None else continuous['status'],registry_unchanged=registry_unchanged,default_policy_unchanged=registry['selected_navigation_policy']=='rgbd-v4-target-centered-dev-v17')
for target in [O/'goal_trial_ledger.json',O.with_name('v4_basin_optimization_20261117_v29')/'goal_trial_ledger.json']:target.write_text(json.dumps(ledger,ensure_ascii=False,indent=2)+'\n')
checkpoint=dict(goal_status='active',completed_trials=trials,current_candidate='v36',next_action='Originalcase03 fixed-config3/3fullyverified. Actualcase12completedwithphysical/visiblequalityPASS; finishfullnativecausal/brakingaudit, completeembeddedHTML/offlineplaybackandguardedpublication, thenfinalcompletionaudit.',local_status=s['status'],frozen_v33_quality='Rejected angle8.056deg; preserve raw controller arrival',quality_thresholds=dict(physical_front_angle_max_deg=5.,physical_gap_m=[.15,.30],visible_center_error_max=.05,stopped_hold_s=.5,distinct_real_identity_sources_min=2),materials_and_body_synchronization_required=True,latest_report=str(O/'local_r1.html'),continuous_status=continuous)
(O/'ongoing_goal_checkpoint.json').write_text(json.dumps(checkpoint,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(dict(completed=len(trials),navigation_SAM_calls=ledger['new_navigation_SAM_calls'],status=s['status'])))
