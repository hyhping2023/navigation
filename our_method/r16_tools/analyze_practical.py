"""Posthoc practical-task metrics; original strict results are never rewritten.

Ground-truth endpoints/visibility appear only in this offline scorer. The
20cm/0.30rad task tolerances must already be frozen in the manifest. A policy
error, collision, missing visible target or unsettled stop cannot pass.
"""
import argparse
import json
from pathlib import Path
import numpy as np

from r16_tools.diagnostic_folders import resolve,matches
from rgbnav.evaluation import read_json,write_json,sha256
from rgbnav.geometry import base_from_camera


def score(result,states,settings,*,policy_failed):
    speed=float(np.linalg.norm(states[-1,9:11]));angular=float(abs(states[-1,14]))
    failed=[]
    if result['position_error_m']>settings['position_tolerance_m']:failed.append('position')
    if result['heading_error_rad']>settings['heading_tolerance_rad']:failed.append('heading')
    if not result['final_target_visible_oracle']:failed.append('target_not_visible')
    if result.get('obstacle_contacts') or result.get('obstacle_overlap_paths') or result['outcome']=='collision':failed.append('collision')
    if result.get('policy_stop_time_s') is None or result['duration_sim_s']-result['policy_stop_time_s']<.6-1e-8:
        failed.append('no_settled_stop')
    if speed>=.02 or angular>=.05:failed.append('moving_at_end')
    if policy_failed or result['outcome'] in ('unstable','policy_error','policy_unavailable'):failed.append('policy_or_physics_failure')
    return dict(passed=not failed,failed_requirements=failed,final_speed_m_s=speed,final_yaw_rate_rad_s=angular)


def classified_seed_source(rows,folder,config,stamp,seed_time,arrival):
    """Bind a track to its captured classified mask, including merged rows.

    A background classification can be consumed just before a synchronous
    station track overwrites the public detection counts in the same row.
    In that case require the original capture, first seed transition, matching
    bounded worker receipt, and identical stored mask/camera at consumption.
    """
    source=next((r for r in rows if r['time_s']==seed_time),None)
    seed=next((r for r in rows if seed_time<=r['time_s']<=stamp
        and r['target_state'].get('semantic_tracking_seed_time_s')==seed_time),None)
    if source is None or seed is None:return None
    state=seed['target_state'];job=seed.get('background_perception') or {}
    direct=(seed.get('semantic_detection_count',0)>0
        and state.get('visual_association')!='causal_visual_prompt_track'
        and state.get('visual_last_seen_s')==seed_time)
    merged=(seed.get('perception_capture_mode')=='synchronous_station'
        and state.get('visual_association')=='causal_visual_prompt_track'
        and source.get('perception_capture_mode')=='background'
        and source.get('perception_capture_time_s')==seed_time
        and source.get('perception_capture_trigger') in ('period','angular_coverage')
        and job.get('detection_ran') is True and job.get('source_time_s')==seed_time
        and job.get('dropped_stale_result') is False
        and abs(job.get('age_s',-1.)-(seed['time_s']-seed_time))<1e-8
        and 0.<=seed['time_s']-seed_time<=config['curvature']['maximum_perception_age_s'])
    if not state.get('confirmed') or not (direct or merged):return None
    prefix='source_tracking_seed' if merged else 'source_visual'
    required=[prefix+'_mask',prefix+'_camera',prefix+'_time_s']
    arrival_required=['source_tracking_seed_mask','source_tracking_seed_camera','source_tracking_seed_time_s']
    with np.load(folder/f"frame_{source['frame']:06d}.npz") as raw, \
            np.load(folder/f"frame_{seed['frame']:06d}.npz") as consumed:
        if any(k not in consumed for k in required) or any(k not in arrival for k in arrival_required):return None
        mask=consumed[prefix+'_mask'];camera=consumed[prefix+'_camera'];_,columns=np.nonzero(mask)
        valid=(float(consumed[prefix+'_time_s'])==seed_time
            and mask.sum()>=config['perception']['min_mask_pixels'] and len(columns)>0
            and columns.min()>3 and columns.max()<mask.shape[1]-4
            and np.allclose(camera,raw['map_from_base']@base_from_camera(config['camera']),rtol=0.,atol=1e-8)
            and float(arrival['source_tracking_seed_time_s'])==seed_time
            and np.array_equal(mask,arrival['source_tracking_seed_mask'])
            and np.array_equal(camera,arrival['source_tracking_seed_camera']))
        if not valid:return None
    return dict(capture_time_s=seed_time,capture_frame=source['frame'],
        consumption_time_s=seed['time_s'],consumption_frame=seed['frame'],
        merged_background_classification_and_station_track=bool(merged))


def source_views(rows,folder,config):
    terminal=next((r for r in rows if r.get('terminal') and not r.get('failure')),None)
    if terminal is None:return dict(arrival_emitted=False,records=[],passed=None)
    state=terminal['controller_state'];times=[t for t,n in zip(state.get('station_detection_times_s',[]),
        state.get('station_detection_counts',[])) if n]
    by_time={r['time_s']:r for r in rows};records=[]
    for stamp in sorted(set(times))[-2:]:
        row=by_time.get(stamp);bad=[]
        if row is None:
            records.append(dict(time_s=stamp,violations=['missing_original_policy_packet']));continue
        target=row['target_state'];s=row['controller_state'];seed_record=None
        if (not row.get('detection_ran') or not target.get('confirmed')
                or target.get('visual_last_seen_s')!=stamp or row.get('detection_count',0)<1):bad.append('not_current_accepted_target')
        if np.max(abs(np.asarray(s['safety_previous_velocity_vw'])))>.005 or np.max(abs(np.asarray(row['command_vw'])))>1e-9:
            bad.append('not_stopped')
        with np.load(folder/f"frame_{row['frame']:06d}.npz") as z:
            fresh=(bool(z.get('source_visual_valid',False)) and float(z['source_visual_time_s'])==stamp
                and np.array_equal(z['mask'],z['source_visual_mask'])
                and z['mask'].sum()>=config['perception']['min_mask_pixels']
                and np.allclose(z['source_visual_camera'],z['map_from_base']@base_from_camera(config['camera']),rtol=0.,atol=1e-8))
            if not fresh:bad.append('source_mask_or_camera_mismatch')
            if target.get('visual_association')=='causal_visual_prompt_track':
                seed_time=target.get('semantic_tracking_seed_time_s',-1e6)
                seed_record=classified_seed_source(rows,folder,config,stamp,seed_time,z)
                if (seed_record is None or row.get('tracked_target_mask_count',0)<1
                        or not 0.<=stamp-seed_time<=config['axis_docking']['tracking_seed_memory_s']):bad.append('classified_seed_not_supported')
                if 'source_tracking_seed_mask' not in z:bad.append('tracking_seed_packet_missing')
        records.append(dict(time_s=stamp,frame=row['frame'],association=target.get('visual_association'),
            classified_seed_source=seed_record,violations=bad))
    passed=len(records)>=2 and all(not r['violations'] for r in records)
    return dict(arrival_emitted=True,time_s=terminal['time_s'],records=records,passed=passed,
        scope='Current stopped images and semantic identity provenance; endpoint quality is scored separately')


def lease_execution(observations,commands):
    times=np.asarray([o['time_s'] for o in observations]);indices=np.searchsorted(times,commands[:,1]+1e-9,side='right')-1
    epochs=set();bad=[];expired=0;matched=0
    for index,row in zip(indices,commands):
        obs=observations[max(0,int(index))];prediction=obs['policy_prediction'];packet=prediction.get('command_lease')
        if packet is None:
            if np.max(abs(row[4:6]))>1e-9:bad.append(dict(time_s=row[1],reason='motion_without_source_packet'))
            continue
        epochs.add(packet['epoch'])
        if packet['observation_time_s']!=obs['time_s'] or packet['command_vw']!=prediction['command_vw']:
            bad.append(dict(time_s=row[1],reason='source_packet_mismatch'))
        if row[1]>=packet['observation_time_s']+packet['valid_for_s']:
            expired+=1
            if np.max(abs(row[4:6]))>1e-9:bad.append(dict(time_s=row[1],reason='nonzero_after_source_expiry'))
        # Conservative zero is allowed for startup hold or measured reversal
        # braking; nonzero native desired motion must match the fresh packet.
        elif np.max(abs(row[4:6]))>1e-9:
            if not np.allclose(row[4:6],packet['command_vw'],rtol=0.,atol=1e-12):
                bad.append(dict(time_s=row[1],reason='native_desired_differs_from_fresh_packet'))
            else:matched+=1
    if len(epochs)!=1:bad.append(dict(reason='missing_or_changed_episode_epoch',epochs=len(epochs)))
    return dict(passed=not bad,native_control_ticks=len(commands),nonzero_source_matches=matched,
        expired_control_ticks=expired,expiry_branch_physically_exercised=bool(expired),violations=bad)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--evaluation',type=Path,required=True)
    p.add_argument('--allow-partial',action='store_true');a=p.parse_args();root=a.evaluation.resolve()
    m=read_json(root/'manifest.json');settings=m['practical_evaluation'];records=[]
    assert settings['thresholds_declared_before_rollout'] and settings['original_strict_score_retained']
    for case in m['cases']:
        episode=root/'episodes'/case['id']
        if not (episode/'complete.json').exists():
            if not a.allow_partial:raise RuntimeError('Wait for original committed trials')
            continue
        result=read_json(episode/'result.json');folder=resolve(root,case)
        observations=[json.loads(s) for s in (episode/'observations.jsonl').read_text().splitlines()]
        assert matches(folder,observations)
        rows=[json.loads(s) for s in (folder/'predictions.jsonl').read_text().splitlines()]
        for file,digest in read_json(episode/'complete.json')['sha256'].items():assert sha256(episode/file)==digest
        with np.load(episode/'trajectory.npz') as z:states=z['states'].copy();commands=z['commands'].copy()
        failure=any(o['policy_prediction'].get('failure') for o in observations)
        metrics=score(result,states,settings,policy_failed=failure)
        plans={}
        for row in rows:
            state=row['controller_state'];key=state['plan_id']
            if key and key not in plans:plans[key]=state.get('planning_total_wall_s',0.)
        latency=np.asarray([r['latency_wall_s'] for r in rows]);latest=rows[-1]['controller_state']
        first_detection=next((r for r in rows if r.get('semantic_detection_count',0)),None)
        jobs=[r['background_perception'] for r in rows if r.get('background_perception') is not None]
        record=dict(case=case['id'],target=case['task']['target']['name'],original_outcome=result['outcome'],
            practical=metrics,position_error_m=result['position_error_m'],heading_error_rad=result['heading_error_rad'],
            duration_sim_s=result['duration_sim_s'],policy_latency_median_p95_max_s=np.quantile(latency,[.5,.95,1.]).tolist(),
            planner_calls=len(plans),planner_wall_s=list(plans.values()),near_geometry_updates=latest.get('near_geometry_updates',0),
            geometry_triggered_replans=latest.get('geometry_triggered_replans',0),stop_transactions=latest.get('practical_stop_count',0),
            current_scan_controlled_stops=latest.get('current_scan_controlled_stops',0),
            bearing_viewpoints_observed=latest.get('bearing_viewpoints_observed',0),
            retired_support_hypotheses=latest.get('retired_support_hypotheses',0),
            first_verified_object_position_s=next((r['time_s'] for r in rows if r['target_state'].get('object_position_verified')),None),
            first_semantic_detection_row_s=first_detection['time_s'] if first_detection else None,
            first_semantic_detection_source_s=first_detection['target_state'].get('visual_last_seen_s') if first_detection else None,
            angular_capture_queries=sum(r.get('perception_capture_trigger')=='angular_coverage' for r in rows),
            asynchronous_capture_queries=sum(r.get('perception_capture_mode')=='background' for r in rows),
            background_job_wall_median_p95_max_s=np.quantile([j['wall_s'] for j in jobs],[.5,.95,1.]).tolist() if jobs else None,
            dropped_stale_jobs=sum(j['dropped_stale_result'] for j in jobs),
            first_verified_support_s=next((r['time_s'] for r in rows if
                (r['controller_state'].get('support_boundary_front') or {}).get('support_position_verified')),None),
            cached_selected_parking_frames=sum(bool(r['controller_state'].get('reused_selected_parking_geometry')) for r in rows),
            visual_heading_frames=sum(r['controller_state'].get('final_heading_source')=='RGB_target_bearing' for r in rows),
            target_depth_model_calls=rows[-1].get('target_depth_model_calls',0),
            stationary_rotation_s=result.get('stationary_rotation_s'),path_length_m=result['path_length_m'],
            native_lease=lease_execution(observations,commands),arrival_source_views=source_views(rows,folder,m['adapter_config']),
            original_result_sha256=sha256(episode/'result.json'))
        records.append(record)
    report=dict(scope=__doc__,phase='completed' if len(records)==len(m['cases']) else 'partial',
        thresholds=settings,completed_cases=len(records),expected_cases=len(m['cases']),
        practical_successes=sum(r['practical']['passed'] for r in records),
        original_strict_successes=sum(r['original_outcome']=='success' for r in records),
        collisions=sum(r['original_outcome']=='collision' for r in records),records=records,
        reused_development_cases=True,original_results_unchanged=True,
        aggregate_claim='Small reused-case development evidence; no full-test or holdout improvement claim')
    write_json(root/'practical_analysis.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('scope','thresholds','records')}))


if __name__=='__main__':main()
