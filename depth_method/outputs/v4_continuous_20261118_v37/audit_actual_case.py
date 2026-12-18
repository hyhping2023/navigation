"""Runtime provenance and stopped-arrival audit, independent of lease replay."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--case',type=Path,required=True)
    args=parser.parse_args();case=args.case.resolve();evaluation=case.parents[1]
    read=lambda p:json.loads(p.read_text())
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    result=read(case/'result.json');cfg=read(case/'derived_config.json')
    manifest=read(evaluation/'frozen_source_sha256.json')
    sys.path[:0]=[str(evaluation/'frozen_source/depth_method'),str(evaluation/'frozen_source/our_method')]
    from rgbd_v4.fusion import validate_samples
    from rgbd_v4.basin_arrival import basin_arrival
    from rgbd_v4.navigation_diagnostics import read_decisions
    rows=list(read_decisions(case/'decisions.jsonl'))
    from validate_depth_sources import validate_depth_sources
    depth_proof=validate_depth_sources(case,cfg,rows)
    depth_ids={w['source_sequence'] for w in depth_proof['witnesses']}
    raw=[json.loads(s) for s in (case/'motion_samples.jsonl').open()]
    by={r['observation_sequence']:r for r in rows}
    states=np.load(case/'states_eval_only.npy')
    geometry=read(case/'operable_geometry_eval_only.json')
    issues=[];events=[];seen=set();arrivals=[];sensor_samples=0
    def require(condition,reason,seq=None):
        if not condition:issues.append(dict(reason=reason,sequence=seq))
    require(result['frames']==len(rows)==len(raw),'archive_frame_counts')
    require(len(states)>len(rows) and np.all(np.diff(states[:,0])>0),'native_30hz_pose_archive')
    require(result['GT_pose_or_scene_geometry_input_to_policy'] is False,'no_privileged_policy_input')
    for name,digest in manifest.items():require(sha(evaluation/'frozen_source'/name)==digest,'frozen_source:'+name)
    owner=read(case/'physics_owner_session.json')
    require(owner['passed'] and owner['active_scenes']==['/World/PhysicsScene'],'single_physics_owner')
    require(read(case/'physics_clock.json')['passed'],'physics_clock')
    require(read(case/'imu_clock_calibration.json')['passed'],'imu_clock')
    last_t=-np.inf;last_raw=-np.inf
    op=cfg['development']['stage2_navigation']['operable'];v4=cfg['development']['stage2_navigation']['v4']
    for sample_frame in raw:
        validate_samples(sample_frame['samples'],sample_frame['time_s'],op)
        for sample in sample_frame['samples']:
            require(sample['time_s']>last_t and sample['raw_sensor_time_s']>last_raw,'sensor_monotonic')
            last_t,last_raw=sample['time_s'],sample['raw_sensor_time_s'];sensor_samples+=1
    for r in rows:
        seq=r['observation_sequence'];stamp=r['observation_time_s'];v=r['v4'];sink=r['goal_category']=='sink'
        require(r['policy_revision']==result['policy_revision'],'runtime_revision',seq)
        require(r['observation_time_s']==seq/10,'sensor_sequence_time',seq)
        if any(r['command_vw']):
            require(r['tracking']['tracked'] and r['all_early_brakes_certified'],'motion_tracking_and_brakes',seq)
        require(v['map_layers']['decay_creates_free'] is False,'no_decay_free',seq)
        if sink:
            require(v['workarea_edge'].get('required') is False and not v['workarea_edge'].get('valid'),'basin_front_not_required',seq)
            track=v['target_track'];identity=track.get('current_identity_measurement',{})
            require(identity.get('geometry_timestamp_restamped',False) is False,'no_geometry_restamp',seq)
            for key in ('aim_source_time_s','latest_identity_time_s','region_source_time_s'):
                if track.get(key) is not None:require(track[key]<=stamp,'causal_target_'+key,seq)
        for event in v['transfer_observation']['events']:
            key=(r['leg'],event['sequence'],event['event'])
            if key not in seen:
                require(event['sequence']<=seq,'causal_transfer_event',seq)
                seen.add(key);events.append(dict(leg=r['leg'],**event))
        if not(r['terminal'] and r['status']=='arrived_rgbd_confirmed'):continue
        sources=v['confirmation_sources'];since=v['confirmation_since_s']
        require(since is not None and stamp-since>=.5-1e-7,'arrival_hold',seq)
        require(len(set(sources))>=2,'two_arrival_sources',seq)
        require(np.max(abs(np.asarray(r['receiver_applied_vw'])))<=.005,'receiver_stopped',seq)
        window=states[(states[:,0]>=stamp-.5-1e-7)&(states[:,0]<=stamp+1e-7)]
        if len(window) and window[-1,0]<stamp-1e-7:
            # Native states stop one physics tick before a terminal break.
            # The actual camera capture still archives that terminal body pose.
            with (case/'camera_states_eval_only.jsonl').open() as stream:
                for line in stream:
                    capture=json.loads(line)
                    if capture['sequence']==seq:
                        matrix=np.asarray(capture['bodies']['/World/L1Air/DemoPhysics/Base'])
                        endpoint=np.array([stamp,*matrix[3,:3],np.arctan2(matrix[0,1],matrix[0,0]),0.,0.])
                        window=np.vstack([window,endpoint]);break
        require(len(window) and window[-1,0]-window[0,0]>=.5-1e-7,'physical_stop_complete_span',seq)
        # Last two stored columns are APPLIED COMMANDS, not measured velocities.
        # Derive physical motion only from the independently logged native poses.
        dt=np.diff(window[:,0])
        physical_v=np.linalg.norm(np.diff(window[:,1:3],axis=0),axis=1)/dt
        physical_w=np.arctan2(np.sin(np.diff(window[:,4])),np.cos(np.diff(window[:,4])))/dt
        require(len(window)>=12 and np.max(abs(physical_v))<=.005 and np.max(abs(physical_w))<=.005,'physical_stop_half_second',seq)
        if sink:
            check=basin_arrival(v['live_target'],v['range'],v4,v4['transit_memory_s'])
            live=v['live_target'];geometry_sequence=live['source_sequence'];identity_sequence=live['identity_source_sequence']
            require(live['source_time_s']==by[geometry_sequence]['observation_time_s'],'original_geometry_time',seq)
            require(abs(live['source_age_s']-(stamp-by[geometry_sequence]['observation_time_s']))<1e-7,'true_geometry_age',seq)
            require(abs(live['identity_age_s']-(stamp-by[identity_sequence]['observation_time_s']))<1e-7,'true_identity_age',seq)
            require(live.get('geometry_timestamp_restamped') is False,'geometry_not_restamped_at_arrival',seq)
            for source_sequence in sources:
                require(source_sequence<=seq and by[source_sequence]['goal_category']=='sink','actual_same_goal_identity_source',seq)
                if source_sequence in depth_ids:
                    require((case/'depth_f32'/f'{source_sequence:06d}.npy').exists(),'archived_actual_depth_identity',seq)
                else:
                    require((case/'inference'/f'{source_sequence:06d}.response.npz').exists(),'archived_identity_observation',seq)
                    observed=[q['v4']['target_track'].get('current_identity_measurement',{}) for q in rows if q['observation_sequence']<=seq and q['goal_category']=='sink']
                    require(any(m.get('sequence')==source_sequence and m.get('valid') and (m.get('complete') or (m.get('partial') and m.get('partial_associated_depth_points',0)>=20)) for m in observed),'depth_supported_actual_identity',seq)
            require(check['eligible'] and v['arrival']['eligible'],'independent_basin_arrival_recalculation',seq)
            require(v['arrival'].get('surface_normal_checked') is False,'basin_score_not_front_score',seq)
            require(v['range']['source_time_s']==stamp,'current_arrival_depth',seq)
        independent=next((g for g in geometry['source_scores'] if abs(g['sim_s']-stamp)<1e-7),geometry['final_score'])
        image=case/'rgb'/f'{seq:06d}.png'
        arrivals.append(dict(category=r['goal_category'],leg=r['leg'],time_s=stamp,sequence=seq,
            rgb_sha256=sha(image),current_target=v['live_target'],current_depth=v['range'],
            actual_confirmation_sources=sources,physical_stop_max_v_m_s=float(np.max(abs(physical_v))),
            physical_stop_max_w_rad_s=float(np.max(abs(physical_w))),
            independent_unchanged_station_geometry=independent,
            visible_basin_or_working_region_review_required=True))
    sink_rows=[r for r in rows if r['goal_category']=='sink']
    cutoff=next((e['time_s'] for e in events if e['event']=='near_basin_ready'),np.inf)
    complete=bool(result['outcome']=='arrived_rgbd_confirmed' and arrivals and not result['contacts'])
    first=states[0];c,s=np.cos(first[4]),np.sin(first[4])
    initial_rotation=np.array([[c,-s],[s,c]])
    indices=np.clip(np.searchsorted(states[:,0],[r['observation_time_s'] for r in rows],side='right')-1,0,len(states)-1)
    true_map_xy=(states[indices,1:3]-first[1:3])@initial_rotation
    estimates=np.array([r['estimated_pose_se2'][:2] for r in rows])
    position_errors=np.linalg.norm(estimates-true_map_xy,axis=1)
    checks=dict(passed=not issues,scope='Actual provenance and runtime contract; task needs independent visual/physical review',
        issues=issues,outcome=result['outcome'],controller_completed=complete,contact_count=len(result['contacts']),
        frames=len(rows),navigation_SAM_calls=result['semantic_calls'],raw_sensor_samples=sensor_samples,
        frozen_source_files=len(manifest),arrivals=arrivals,transfer_events=events,
        posthoc_position_error_max_m=float(position_errors.max()),
        posthoc_position_error_final_m=float(position_errors[-1]),
        posthoc_position_error_is_not_policy_input=True,
        sink_stage2_forward_after_checkpoint=sum(r['observation_time_s']>cutoff and r['stage']==2 and r['command_vw'][0]>0 for r in sink_rows),
        sink_stage3_forward_frames=sum(r['stage']==3 and r['command_vw'][0]>0 for r in sink_rows),
        stopped_observation_checkpoint_completed=bool(np.isfinite(cutoff)),
        no_task_success_claim_from_runtime_checks=True,GT_used_only_for_posthoc_physical_review=True)
    (case/'actual_runtime_validation.json').write_text(json.dumps(checks,indent=2)+'\n')
    print(json.dumps({k:v for k,v in checks.items() if k not in ('arrivals','transfer_events','issues')}))
    assert checks['passed'],issues[:30]


if __name__=='__main__':main()
