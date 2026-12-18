"""Check new-condition evidence without changing historical navigation scores."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0,str(ROOT/'depth_method'))
def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--round',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--expected-cases',type=int,default=36);p.add_argument('--historical',action='store_true');p.add_argument('--allow-partial',action='store_true');a=p.parse_args()
    baseline=load(ROOT/'our_method/docs/v8final_registration_20261029/before_manifest.json')
    frozen=load(ROOT/'depth_method/outputs/release_validation_20261029.json')['source_sha256']
    changed_radar=[k for k,v in baseline['frozen_runtime_source_sha256'].items() if sha(ROOT/'our_method'/k)!=v]
    changed_history=[k for k,v in baseline['protected_sha256'].items() if sha(ROOT/k)!=v]
    changed_depth=[k for k,v in frozen.items() if sha(ROOT/'depth_method'/k)!=v]
    cases=[];errors=[];hash_count=0
    for folder in sorted(a.round.iterdir()):
        if not (folder/'result.json').exists():continue
        r=load(folder/'result.json');ds=[json.loads(s) for s in (folder/'decisions.jsonl').read_text().splitlines()];score=load(folder/'scoring_eval_only.json')
        for name,value in load(folder/'source_sha256.json').items():
            hash_count+=1
            if sha(folder/'source_snapshot'/name)!=value:errors.append(f'{folder.name}: corrupted snapshot {name}')
            if not a.historical and name in ['depth_method/femto_dev/three_stage.py','depth_method/femto_dev/close_approach.py','depth_method/femto_dev/aligned_close.py','depth_method/femto_dev/semantics.py','depth_method/femto_dev/full36.py','depth_method/femto_dev/inference.py','depth_method/evaluation/full36.py','depth_method/scripts/run_femto_full36_native.py','depth_method/config/femto_three_stage_v1.json','depth_method/scripts/run_femto_three_stage_native.py'] and sha(ROOT/name)!=value:
                errors.append(f'{folder.name}: active policy differs from native execution {name}')
        bad=[]
        for i,d in enumerate(ds):
            if abs(d['observation_time_s']-i*.1)>1e-6:bad.append(f'nonmonotonic_frame_{i}')
            if d['lidar_used'] or d['oracle_used'] or d['start_prior_written_to_map'] or d['map'].get('start_prior_in_map'):bad.append(f'information_boundary_{i}')
            if d['prior_scope']!='fixed_start_radius_0p50m_turn_and_departure_not_free_map':bad.append(f'prior_scope_{i}')
            command=np.asarray(d['command_vw'])
            if np.any(command) and not d['tracking']['tracked']:bad.append(f'motion_without_tracking_{i}')
            if d['stage']!=1 and (command[0]<0 or abs(command[0])>.150001 or abs(command[1])>.400001):bad.append(f'travel_speed_{i}')
        receipts=list((folder/'inference').glob('*.receipt.json'));request_keys={'sequence','time_s','category','rgb_name'}
        for request in (folder/'inference').glob('*.request.json'):
            j=load(request);seq=j['sequence'];stem=request.name.removesuffix('.request.json')
            if set(j)!=request_keys or abs(j['time_s']-ds[seq]['observation_time_s'])>1e-7:bad.append('semantic_information_boundary_'+stem)
            if sha(request.parent/j['rgb_name'])!=sha(folder/'rgb'/f'{seq:06d}.png'):bad.append('semantic_RGB_mismatch_'+stem)
        if len(receipts)!=r['semantic_calls']:bad.append('semantic_count')
        if len(ds)!=r['frames'] or len(list((folder/'rgb').glob('*.png')))!=len(ds) or len(list((folder/'depth_mm').glob('*.png')))!=len(ds):bad.append('frame_count')
        for sequence in [0,len(ds)-1]:
            if Image.open(folder/'rgb'/f'{sequence:06d}.png').size!=(1280,720) or Image.open(folder/'depth_mm'/f'{sequence:06d}.png').size!=(512,512):bad.append('native_stream_dimensions')
        if not r['semantic_detector_executed'] or r['GT_pose_or_scene_geometry_input_to_policy'] or r['prior_written_to_camera_map'] or not r['user_authorized_cleared_start_departure_prior_used']:bad.append('experiment_condition')
        cert=load(folder/'start_clear_volume_certification_eval_only.json')
        if cert['hits'] or not cert['GT_certificate_not_sent_to_policy']:bad.append('initial_clear_region_QA')
        from evaluation.full36 import score_surface,task_score
        cfg=load(folder/'run_config.json');manifest=load(Path(cfg['cases']));setup=next(c for c in manifest['cases']if c['id']==cfg['case_id'])
        definitions=load(folder/'station_goal_definitions_eval_only.json')['definitions'];derived=load(folder/'derived_config.json')
        q=[*score['GT_end_xy'],score['reference_yaw']+score['GT_yaw_error_rad']]
        independent=score_surface(q,definitions[setup['target']],derived['robot']['collision_boxes_base'],r['outcome'],r['contacts'])
        if ds[-1]['goal_category']!=setup['target']:independent['strict_success']=False;independent['practical_success']=False
        independent=task_score(independent,r['leg_results'],bool(setup.get('warmup_category')))
        strict=independent['strict_success'];practical=independent['practical_success']
        if strict!=score['strict_success']or practical!=score['practical_success']:bad.append('independent_scoring')
        for key in ['GT_nearest_body_front_gap_m','GT_lateral_error_m','GT_position_error_m']:
            if abs(independent[key]-score[key])>1e-6:bad.append('independent_'+key)
        anchors=[d['prior_anchor_se2'] for d in ds if d.get('prior_anchor_se2') is not None]
        if anchors and not np.allclose(anchors,np.asarray(anchors[0])[None],atol=1e-9):bad.append('prior_anchor_moved')
        for mapfile in (folder/'maps').glob('*.npz'):
            with np.load(mapfile) as m:
                sequence=int(m['sequence']);d=ds[sequence]
                if str(m['target_category'].item())!=d['goal_category']:bad.append('map_marker_category')
                if 'measured_target'in d:
                    if not np.allclose(m['target_center'],d['measured_target']['center'],atol=1e-9):bad.append('map_marker_not_camera_estimate')
                    if not np.allclose(m['goal'],d['measured_goal_se2'],atol=1e-9):bad.append('map_parking_marker_mismatch')
                elif m['target_center'].size:bad.append('unobserved_target_marker')
                # The inherited action packet reports confirmation before
                # this frame's deferred semantic geometry update. Snapshot
                # confidence belongs to the updated target, so compare its
                # actual source age and identity rather than the prior flag.
                if bool(m['target_confirmed']):
                    age=float(m['time_s'])-float(m['target_time_s'])
                    if not d['target_identity_anchor']or not 0<=age<=derived['perception']['max_age_s']+1e-8:bad.append('map_marker_confidence_or_age')
        stages={str(k):int(sum(d['stage']==k and np.any(d['command_vw']) for d in ds)) for k in [1,2,3]}
        status_start=len(ds)-1
        while status_start>0 and ds[status_start-1]['status']==ds[-1]['status']:status_start-=1
        stop_start=len(ds)-1
        while stop_start>0 and ds[stop_start-1]['status']==ds[-1]['status']and not np.any(ds[stop_start-1]['command_vw']):stop_start-=1
        status_duration=ds[-1]['observation_time_s']-ds[status_start]['observation_time_s']
        zero_streak=ds[-1]['observation_time_s']-ds[stop_start]['observation_time_s']if not np.any(ds[-1]['command_vw'])else 0.
        if r['outcome'].startswith('navigation_safe_stop_')and(status_duration<8.-1e-8 or np.any(ds[-1]['command_vw'])):bad.append('terminal_status_budget')
        case=dict(case=folder.name,frames=len(ds),model_calls=len(receipts),mask_frames=sum(load(f)['targets']>0 for f in receipts),
            nonzero_commands_by_stage=stages,entered_stage3=any(d['stage']==3 for d in ds),outcome=r['outcome'],strict=strict,practical=practical,
            contacts=len(r['contacts']),collision=bool(r['contacts']) or r['outcome']=='collision',warm_legs=r['leg_results'],
            terminal_status_duration_s=status_duration,terminal_zero_command_streak_s=zero_streak,errors=bad)
        cases.append(case);errors.extend(f'{folder.name}: {e}' for e in bad)
    expected=load(ROOT/'depth_method/outputs/femto_full36_20261029_preflight_v1/setup_manifest.json')
    ids={c['id']for c in expected['cases']}
    if (not {c['case']for c in cases}<=ids)or(not a.allow_partial and {c['case']for c in cases}!=ids):errors.append('original_36_case_coverage')
    frozen_source=load(ROOT/'depth_method/outputs/femto_full36_20261029_preflight_v1/frozen_source_sha256.json')
    amendment=load(ROOT/'depth_method/outputs/femto_full36_20261029_preflight_v1/infrastructure_amendment.json')
    frozen_source.update(amendment['extra_source_sha256'])
    for folder in a.round.iterdir():
        if not (folder/'result.json').exists():continue
        for name,value in load(folder/'source_sha256.json').items():
            if frozen_source.get(name)!=value:errors.append(folder.name+': source_changed_within_batch '+name)
    models=[load(f) for f in a.round.glob('semantic_worker_*_ready.json')]
    if not models:errors.append('missing_model_receipt')
    if any(m['detector_tensors_loaded']!=1166 or not m['strict_load'] or m['future_frames_used'] for m in models):errors.append('model_identity_or_loading')
    if not a.allow_partial and len(cases)!=a.expected_cases:errors.append(f'expected_{a.expected_cases}_completed_cases_got_{len(cases)}')
    radar_default_matches=(ROOT/'our_method/config/method.json').read_bytes()==(ROOT/'our_method/config/method_v8final.json').read_bytes() and load(ROOT/'our_method/config/method.json')['method_revision']=='v8final'
    if not radar_default_matches:errors.append('radar_default_registration')
    report=dict(passed=not(errors or changed_radar or changed_history or changed_depth),round=str(a.round.resolve()),cases=cases,
        radar_sources_verified=len(baseline['frozen_runtime_source_sha256']),protected_history_verified=len(baseline['protected_sha256']),
        released_depth_sources_verified=len(frozen),radar_default_matches_v8final=radar_default_matches,native_source_snapshot_files_verified=hash_count,changed_radar=changed_radar,
        changed_protected_history=changed_history,changed_released_depth=changed_depth,errors=errors,model_receipts=models,
        scope='full36_close_v3_original_task_units; development_not_independent_heldout_or_released_scores',active_revision_required=not a.historical)
    a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='model_receipts'},ensure_ascii=False))
    if not report['passed']:raise SystemExit(1)


if __name__=='__main__':main()
