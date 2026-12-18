"""Check new-condition evidence without changing historical navigation scores."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--round',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--expected-cases',type=int,default=3);p.add_argument('--historical',action='store_true');a=p.parse_args()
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
            if not a.historical and name in ['depth_method/femto_dev/three_stage.py','depth_method/femto_dev/close_approach.py','depth_method/femto_dev/aligned_close.py','depth_method/femto_dev/semantics.py','depth_method/config/femto_three_stage_v1.json','depth_method/scripts/run_femto_three_stage_native.py'] and sha(ROOT/name)!=value:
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
        strict=r['outcome']=='arrived_rgbd_confirmed' and score['GT_position_error_m']<=.08 and score['GT_yaw_error_rad']<=.12 and not r['contacts']
        practical=r['outcome']=='arrived_rgbd_confirmed' and score['GT_position_error_m']<=.15 and score['GT_yaw_error_rad']<=.2 and not r['contacts']
        if score.get('scoring_protocol') in ['new_close_surface_goal_v1_not_old_8cm_reference_score','aligned_close_v2_3deg_heading']:
            gap=score['GT_nearest_body_front_gap_m'];lateral=score['GT_lateral_error_m'];yaw=score['GT_yaw_error_rad']
            strict=r['outcome']=='arrived_rgbd_confirmed' and .075<=gap<=.18 and lateral<=.08 and yaw<=(np.deg2rad(3) if score.get('scoring_protocol')=='aligned_close_v2_3deg_heading' else .12) and not r['contacts']
            practical=r['outcome']=='arrived_rgbd_confirmed' and .05<=gap<=.25 and lateral<=.15 and yaw<=.2 and not r['contacts']
        if strict!=score['strict_success'] or practical!=score['practical_success']:bad.append('independent_scoring')
        stages={str(k):int(sum(d['stage']==k and np.any(d['command_vw']) for d in ds)) for k in [1,2,3]}
        case=dict(case=folder.name,frames=len(ds),model_calls=len(receipts),mask_frames=sum(load(f)['targets']>0 for f in receipts),
            nonzero_commands_by_stage=stages,entered_stage3=any(d['stage']==3 for d in ds),outcome=r['outcome'],strict=strict,practical=practical,
            contacts=len(r['contacts']),collision=bool(r['contacts']) or r['outcome']=='collision',warm_legs=r['leg_results'],errors=bad)
        cases.append(case);errors.extend(f'{folder.name}: {e}' for e in bad)
    models=[load(f) for f in a.round.glob('semantic_worker_*_ready.json')]
    if not models:errors.append('missing_model_receipt')
    if any(m['detector_tensors_loaded']!=1166 or not m['strict_load'] or m['future_frames_used'] for m in models):errors.append('model_identity_or_loading')
    if len(cases)!=a.expected_cases:errors.append(f'expected_{a.expected_cases}_completed_cases_got_{len(cases)}')
    radar_default_matches=(ROOT/'our_method/config/method.json').read_bytes()==(ROOT/'our_method/config/method_v8final.json').read_bytes() and load(ROOT/'our_method/config/method.json')['method_revision']=='v8final'
    if not radar_default_matches:errors.append('radar_default_registration')
    report=dict(passed=not(errors or changed_radar or changed_history or changed_depth),round=str(a.round.resolve()),cases=cases,
        radar_sources_verified=len(baseline['frozen_runtime_source_sha256']),protected_history_verified=len(baseline['protected_sha256']),
        released_depth_sources_verified=len(frozen),radar_default_matches_v8final=radar_default_matches,native_source_snapshot_files_verified=hash_count,changed_radar=changed_radar,
        changed_protected_history=changed_history,changed_released_depth=changed_depth,errors=errors,model_receipts=models,
        scope='development_only_new_authorized_prior; not_36_task_or_heldout_or_released_baseline_scores',active_revision_required=not a.historical)
    a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='model_receipts'},ensure_ascii=False))
    if not report['passed']:raise SystemExit(1)


if __name__=='__main__':main()
