"""Validate targeted stage-2 evidence without rewriting any historical score."""
from pathlib import Path
import argparse, hashlib, json, math
import numpy as np

ROOT=Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--round',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    experiment=read(ROOT/'depth_method/stage2_incremental_experiment.json');experiment['cases']=[experiment['case']['id']];pre=ROOT/experiment['preflight']
    frozen=read(pre/'frozen_source_sha256.json');errors=[];cases=[]
    protected=read(ROOT/'our_method/docs/v8final_registration_20261029/before_manifest.json')
    depth=read(ROOT/'depth_method/outputs/release_validation_20261029.json')['source_sha256']
    for name,value in protected['frozen_runtime_source_sha256'].items():
        if sha(ROOT/'our_method'/name)!=value:errors.append('radar_changed:'+name)
    for name,value in protected['protected_sha256'].items():
        if sha(ROOT/name)!=value:errors.append('history_changed:'+name)
    for name,value in depth.items():
        if sha(ROOT/'depth_method'/name)!=value:errors.append('released_depth_changed:'+name)
    for name,value in frozen.items():
        if sha(pre/'frozen_source'/name)!=value:errors.append('frozen_changed:'+name)
    original=read(ROOT/'depth_method/outputs/femto_full36_20261029_preflight_v1/setup_manifest.json')
    original={x['id']:x for x in original['cases']}
    selected=read(pre/'setup_manifest.json')
    if any(original[x['id']]!=x for x in selected['cases']):errors.append('initial_conditions_changed')
    import sys
    sys.path.insert(0,str(ROOT/'depth_method'))
    from evaluation.full36 import score_surface, task_score
    for name in experiment['cases']:
        folder=a.round/name
        if not (folder/'result.json').exists():
            errors.append(name+':missing_result');continue
        local=[];result=read(folder/'result.json');score=read(folder/'scoring_eval_only.json')
        decisions=[json.loads(x)for x in (folder/'decisions.jsonl').read_text().splitlines()]
        for path,value in read(folder/'source_sha256.json').items():
            if sha(folder/'source_snapshot'/path)!=value or frozen.get(path)!=value:
                local.append('source_snapshot_mismatch:'+path)
        anchors=[]
        for i,d in enumerate(decisions):
            if abs(d['observation_time_s']-i*.1)>1e-6:local.append('frame_order')
            if d['lidar_used'] or d['oracle_used'] or d['start_prior_written_to_map']:local.append('information_boundary')
            if d['prior_anchor_se2'] is not None:anchors.append(d['prior_anchor_se2'])
            command=np.array(d['command_vw'])
            if np.any(command) and not d['tracking']['tracked']:local.append('motion_without_tracking')
            if d['stage']!=1 and (command[0]<0 or command[0]>.120001 or abs(command[1])>.400001):local.append('travel_command_bound')
            if d['status']=='stage2_station_approach_on_measured_route' and d['action_goal_assessment']['status']!='certified_endpoint':
                local.append('approach_to_uncertified_endpoint')
            if d['policy_revision']!='rgbd-stage2-v2':local.append('policy_revision')
            z=np.load(folder/'depth_f32'/f'{i:06d}.npy',mmap_mode='r')
            if z.shape!=(512,512)or z.dtype!=np.float32:local.append('float_depth_shape')
        if anchors and not np.allclose(anchors,anchors[0],atol=1e-9):local.append('moving_prior')
        for request in (folder/'inference').glob('*.request.json'):
            r=read(request);stem=request.name.removesuffix('.request.json')
            if set(r)!={'sequence','time_s','category','rgb_name'}:local.append('semantic_input_contract')
            if sha(request.parent/r['rgb_name'])!=sha(folder/'rgb'/f"{r['sequence']:06d}.png"):local.append('semantic_frame_mismatch')
            if not (request.parent/(stem+'.receipt.json')).exists():local.append('missing_model_receipt')
        if len(list((folder/'inference').glob('*.receipt.json')))!=result['semantic_calls']:local.append('semantic_call_count')
        for path in (folder/'maps').glob('*.npz'):
            with np.load(path)as m:
                d=decisions[int(m['sequence'])]
                if bool(m['goal_route_certified']):local.append('map_claims_whole_route_certification')
                status=str(m['goal_certification_state'].item())
                if bool(m['goal_endpoint_certified'])!=(status=='certified_endpoint'):local.append('map_endpoint_state')
                if 'measured_target'in d and not np.allclose(m['target_center'],d['measured_target']['center']):local.append('map_target_not_estimate')
        config=read(folder/'derived_config.json');definitions=read(folder/'station_goal_definitions_eval_only.json')['definitions']
        pose=[*score['GT_end_xy'],score['reference_yaw']+score['GT_yaw_error_rad']]
        independent=score_surface(pose,definitions[original[name]['target']],config['robot']['collision_boxes_base'],result['outcome'],result['contacts'])
        if decisions[-1]['goal_category']!=original[name]['target']:
            independent.update(strict_success=False,practical_success=False)
        independent=task_score(independent,result['leg_results'],bool(original[name].get('warmup_category')))
        if any(independent[k]!=score[k] for k in ['strict_success','practical_success']):local.append('independent_scoring')
        lease=read(pre/'leases'/f'{name}.json')
        if not lease['passed']:local.append('safety_replay_rejected')
        case=dict(case=name,outcome=result['outcome'],strict=score['strict_success'],practical=score['practical_success'],
            collisions=len(result['contacts']),semantic_calls=result['semantic_calls'],
            active_view_turn_frames=sum(d['status']=='stage2_certified_active_view_turn'for d in decisions),
            observation_views=max(d['stage2_observation_count']for d in decisions),
            final_candidate=decisions[-1]['docking_candidate_assessment'],
            frames=len(decisions),lease_commands=sum(lease['nonzero_commands_by_stage'].values()),errors=sorted(set(local)))
        cases.append(case);errors.extend(name+':'+s for s in case['errors'])
    ready=read(a.round/'semantic_worker_0_ready.json')
    if ready['detector_tensors_loaded']!=1166 or not ready['strict_load']or ready['future_frames_used']:errors.append('semantic_model_identity')
    if len(cases)!=len(experiment['cases']):errors.append('case_count')
    report=dict(passed=not errors,scope='targeted_stage2_development_not_full36_or_heldout',cases=cases,errors=errors,
        radar_sources_verified=len(protected['frozen_runtime_source_sha256']),protected_history_verified=len(protected['protected_sha256']),
        released_depth_sources_verified=len(depth),preflight_source_files_verified=len(frozen),
        original_initial_conditions_preserved=True,old_full36_scores_rewritten=False,SLAM_backend_replaced=False)
    a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False))
    if errors:raise SystemExit(1)


if __name__=='__main__':main()
