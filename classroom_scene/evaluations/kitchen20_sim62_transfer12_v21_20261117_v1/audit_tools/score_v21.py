"""Audit actual operable-v4 execution and separately evaluate completed tasks."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
import argparse
parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
OUT=args.output.resolve();ROOT=Path(__file__).resolve().parents[4]
C=OUT/'frozen_source/depth_method'
sys.path.insert(0,str(C))
from evaluation.visible_target import assess
from rgbd_v4.fusion import validate_samples
from rgbd_v4.operable_config import SETTINGS
read=lambda p:json.loads(p.read_text())
def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
original_plan=read(OUT/'experiment_plan.json')
folders={c['case']:OUT/'runs'/c['case'] for c in original_plan['cases']}
folders.update({f'kitchen20_03_{b}':folder for b in ['newton_warp','ovrtx']
    for folder in [OUT/'comparison_closed_loop'/b/'kitchen20_03']
    if (folder/'run_config.json').exists()})
plan=dict(cases=list(folders),revision=original_plan['policy'])
reviews=read(OUT/'visible_target_reviews.json')
assert reviews['complete']
review_by_key={(r['case'],r['observation_sequence']):r for r in reviews['reviews']}
results=[];contracts=[]
for name in plan['cases']:
    f=folders[name]
    if not (f/'result.json').exists():
        results.append(dict(case=name,success=False,not_scored=True,reason='no_complete_native_result'))
        contracts.append(dict(case=name,passed=False,issues=['no_complete_native_result']));continue
    result=read(f/'result.json');geometry=read(f/'operable_geometry_eval_only.json')
    physics_clock=read(f/'physics_clock.json');imu_clock=read(f/'imu_clock_calibration.json')
    owner=read(f/'physics_owner_session.json')
    assert owner['passed'] and owner['session_only'] and owner['active_scenes']==['/World/PhysicsScene']
    rows=[json.loads(l) for l in (f/'decisions.jsonl').open()]
    raw=[json.loads(l) for l in (f/'motion_samples.jsonl').open()]
    issues=[];events=[];entries=[];returns=[];source_keys=set();samples=0;fusion_frames=0
    orientation_since=None;locked_edge_sources={};handoffs=[];bridges=[]
    rows_by_sequence={r['observation_sequence']:r for r in rows}
    if not physics_clock['passed'] or abs(physics_clock['physics_dt_s']-1/120)>1e-9:issues.append('physics_clock')
    if not imu_clock['passed'] or imu_clock['residual_s']>1/480:issues.append('imu_clock')
    previous_sensor=-float('inf');previous_raw=-float('inf')
    for line in raw:
        validate_samples(line['samples'],line['time_s'],SETTINGS);samples+=len(line['samples'])
        for sample in line['samples']:
            if sample['time_s']<=previous_sensor or sample['raw_sensor_time_s']<=previous_raw:issues.append('nonmonotonic_sensor_archive')
            previous_sensor=sample['time_s'];previous_raw=sample['raw_sensor_time_s']
    if len(raw)!=len(rows) or samples<2:issues.append('raw_sensor_archive_missing')
    for r in rows:
        v=r['v4'];stamp=r['observation_time_s']
        if v.get('stage2_orientation') is not None:orientation_since=v['stage2_orientation'].get('observe_since_s')
        if r['status']=='v21_current_geometry_handover':
            live=v['live_target'];fresh_center=bool(orientation_since is not None and live.get('horizontal_complete') and live.get('source_time_s',-1)>=orientation_since)
            if not fresh_center:issues.append('staging_center_not_observed_after_alignment')
            handoffs.append(dict(time_s=stamp,observe_since_s=orientation_since,center_source_time_s=live.get('source_time_s'),fresh_complete_center=fresh_center))
        if v.get('completed_view_bridge'):issues.append('obsolete_bridge_in_unified_contract')
        if v['phase']=='entry' and r['command_vw'][0]>0 and abs(r['command_vw'][1])>1e-9:issues.append('committed_straight_heading_changed')
        if v['phase']=='entry' and r['command_vw'][0]>0 and abs(v['live_target'].get('center_error',1.))>.05+1e-9:issues.append('forward_outside_final_image_window')
        if r['status']=='v4_local_window_pose_adjustment':
            control=v['visual_control']
            if (r['command_vw'][0]!=0 or abs(control['predicted_front_error_rad'])>5*3.141592653589793/180+1e-9 or abs(control['predicted_center_error'])>.05+1e-9):issues.append('invalid_shared_window_adjustment')
        if r['status']=='v4_pre_entry_joint_heading':
            proposal=v['visual_control']['proposal']
            if (r['stage']!=3 or v['phase']!='entry_turn' or r['command_vw'][0]!=0 or
                    abs(r['command_vw'][1])>.15+1e-9 or
                    abs(proposal['front_error_rad'])>3*3.141592653589793/180+1e-9 or
                    abs(proposal['current_center_error'])>.05+1e-9 or
                    abs(proposal['endpoint_center_error'])>.05+1e-9 or
                    not v['range'].get('associated_with_target') or v['range'].get('source_time_s')!=stamp):
                issues.append('invalid_pre_entry_joint_heading')
        local=v['target_track'].get('local_entry_reference')
        if local and v['phase'] in ('entry_turn','entry','docked') and (any(r['command_vw']) or r['status']=='arrived_rgbd_confirmed'):
            if stamp-local['started_s']>24.+1e-7:issues.append('entry_reference_budget')
            if v['live_target'].get('source_time_s')!=local['source_time_s']:issues.append('semantic_entry_source_restamped')
            if v['live_target'].get('control_source')=='map_bound_local_reference_with_current_pose' and v['live_target'].get('semantic_time_restamped') is not False:issues.append('entry_semantic_provenance')
        edge=v['workarea_edge']
        key=str(r['leg']);version=v.get('geometry_version',0)
        if version<locked_edge_sources.get(key,0):issues.append('geometry_version_regressed')
        locked_edge_sources[key]=version
        if v['revision']!=plan['revision']:issues.append('revision')
        if not r['tracking']['tracked'] and any(r['command_vw']):issues.append('motion_without_tracking')
        reverse=v.get('stage2_reverse',{})
        stage2_reverse=bool(plan['revision']=='rgbd-v4-target-centered-dev-v21' and r['stage']==2 and
            reverse.get('active') is True and np.isfinite(reverse.get('path_length_m',np.inf)) and
            0<reverse.get('path_length_m',np.inf)<=.35 and abs(r['command_vw'][0])<=.06 and
            abs(r['command_vw'][1])<=.4 and r['all_early_brakes_certified'] is True)
        if r['command_vw'][0]<0 and not(stage2_reverse or (r['stage']==3 and v['phase']=='exit' and v['exit_authorized'])):issues.append('unscoped_reverse')
        if r['map'].get('backend') and r['map'].get('decay_creates_free') is not False:issues.append('temporal_map_contract')
        if v.get('arm_workspace_verified') is not False:issues.append('unverified_arm_workspace_claim')
        if v['sensor_fusion'].get('fused') and v['sensor_fusion'].get('observation_time_s')==stamp:fusion_frames+=1
        key=v.get('entry_reference_id')
        if v['phase']=='entry' and key and key not in source_keys:
            path=np.array(v['entry_reference_path']);length=float(np.linalg.norm(np.diff(path[:,:2],axis=0),axis=1).sum())
            if length>.35+1e-8:issues.append('entry_length')
            entries.append(dict(time_s=stamp,length_m=length,trajectory_id=key));source_keys.add(key)
        ret=v.get('return_completed')
        if ret and (not returns or ret['time_s']!=returns[-1]['time_s']):returns.append(ret)
        if r['terminal'] and r['status']=='arrived_rgbd_confirmed':
            stopped=np.max(np.abs(r['receiver_applied_vw']))<.005
            held=v['confirmation_since_s'] is not None and stamp-v['confirmation_since_s']>=.5-1e-7
            fresh=bool(v['workarea_edge'].get('map_reference_valid') and v['range'].get('source_time_s')==stamp and v.get('local_surface_edge',{}).get('ready') and 0<=stamp-v['workarea_edge']['time_s']<=2.+1e-7)
            if not(stopped and held and fresh and len(v['confirmation_sources'])>=2 and v['arrival']['eligible']):issues.append('arrival_confirmation')
            review=review_by_key[(name,r['observation_sequence'])]
            image=f/'rgb'/f"{r['observation_sequence']:06d}.png"
            assert hashlib.sha256(image.read_bytes()).hexdigest()==review['rgb_sha256']
            independent=next((g for g in geometry['source_scores'] if abs(g['sim_s']-stamp)<1e-7),geometry['final_score'])
            score=assess(review,independent['physical_body_to_workarea_gap_m'],True,bool(result['contacts']))
            score.update(scoring_protocol='workarea_front_aligned_v1',front_aligned=independent['front_aligned'],
                independent_front_yaw_error_rad=independent['independent_front_yaw_error_rad'])
            score['success']=bool(score['success'] and score['front_aligned'])
            events.append(dict(category=r['goal_category'],time_s=stamp,observation_sequence=r['observation_sequence'],
                stopped=bool(stopped),held_half_second=held,source_fresh=fresh,independent_sources=v['confirmation_sources'],
                measured_gap_m=v['range']['front_gap_m'],center_error=v['live_target']['center_error'],
                independent_review=score,geometry_audit=independent,review_annotation=review))
    job=read(f/'run_config.json')
    source_required=bool(next(c for c in read(OUT/'setup_manifest.json')['cases'] if c['id']==job['case_id']).get('warmup_category'))
    final_arrived=rows[-1]['status']=='arrived_rgbd_confirmed' and rows[-1]['terminal'] and (not source_required or rows[-1]['leg']>0)
    complete=bool(not source_required or result['leg_results'])
    success=bool(final_arrived and complete and len(events)>=(2 if source_required else 1) and all(e['independent_review']['success'] for e in events))
    results.append(dict(case=name,scoring_protocol='workarea_front_aligned_v1',success=success,
        final_controller_arrived=final_arrived,source_completed=complete,reviewed_arrivals=events,
        original_scores_rewritten=False,GT_policy_input=False,arm_operation_validated=False))
    contracts.append(dict(case=name,passed=not issues,issues=sorted(set(issues)),actual_controller_arrivals=events,
        actual_entry_commits=entries,actual_returns=returns,raw_motion_samples=samples,
        posterior_depth_checked_fusion_frames=fusion_frames,tracking_loss_frames=sum(not r['tracking']['tracked'] for r in rows),
        final_status=result['outcome'],contacts=len(result['contacts']),frames=len(rows),SAM_calls=result['semantic_calls']))
    contracts[-1].update(physics_clock=physics_clock,imu_clock_calibration=imu_clock,physics_owner_session=owner,
        actual_staging_handoffs=handoffs,final_geometry_version_by_leg=locked_edge_sources,
        actual_bounded_complete_view_handovers=bridges)
scores=dict(scoring_protocol='workarea_front_aligned_v1',successes=sum(r['success'] for r in results),
    completed=sum(not r.get('not_scored',False) for r in results),cases=results,original_scores_rewritten=False,GT_policy_input=False)
write(OUT/'v4_task_scores.json',scores)
validation=dict(passed=all(r['passed'] for r in contracts),scope='actual_runtime_contract_not_task_success',cases=contracts,
    new_task_successes=scores['successes'],summary_zh=f"实际控制器确认到达{sum(len(r.get('actual_controller_arrivals',[])) for r in contracts)}次；独立前缘对正接近合同整例通过{scores['successes']}/{scores['completed']}。惯性融合、退出及地图清除仅按实际触发记录。")
write(OUT/'v4_execution_validation.json',validation)
print(json.dumps({k:v for k,v in validation.items() if k!='cases'},ensure_ascii=False))
assert validation['passed'],contracts
