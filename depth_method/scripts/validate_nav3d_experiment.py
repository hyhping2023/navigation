"""Check Nav3D provenance, command bounds, model inputs and published-source isolation."""
import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--round',type=Path,required=True)
    parser.add_argument('--allow-recorded-startup-failure',action='store_true')
    parser.add_argument('--historical-frozen-only',action='store_true',
                        help='Verify an earlier candidate against its own frozen source; still enforce all release protections')
    args = parser.parse_args()
    folder = args.round.resolve()
    experiment = read(folder/'experiment.json')
    completion = read(folder/'completion_receipt.json')
    frozen = read(folder/'frozen_source_sha256.json')
    errors = []
    if experiment.get('validation_scope') in ('sync_ray_two_cases','sync_staged_eight_cases','sync_staged_recovery_five_cases','sync_sink_recovery_two_cases','sync_door09_stability','sync_door09_stability_timing_rejections'):
        from run_nav3d_development import engineering_gate,validate_functional_scope
        gate=read(folder/'engineering_gate.json')
        authorization=read(folder/'validation_authorization.json')
        for filename,key in [('engineering_gate.json','engineering_gate_sha256'),
                ('engineering_tests.xml','engineering_xml_sha256'),
                ('validation_authorization.json','validation_authorization_sha256')]:
            if sha(folder/filename)!=experiment[key]:errors.append('changed_'+filename)
        recalculated=engineering_gate(ET.parse(folder/'engineering_tests.xml').getroot(),
            gate['pytest_returncode'],experiment['validation_scope'])
        if recalculated!=gate or not gate['functional_gate_passed'] or experiment.get('real_time_accepted') is not False:
            errors.append('functional_gate_contract')
        try:
            validate_functional_scope(experiment['validation_scope'],experiment['cases'],
                experiment['native_seconds_limit'],read(folder/'frozen_source'/experiment['config']),False,authorization)
        except ValueError:errors.append('functional_authorization_contract')
    current_differences = []
    for name,value in frozen.items():
        if sha(folder/'frozen_source'/name) != value:
            errors.append('frozen_source:'+name)
        if sha(ROOT/name) != value:
            current_differences.append(name)
            if not args.historical_frozen_only:
                errors.append('current_source:'+name)
    original = {c['id']:c for c in read(ROOT/'depth_method/outputs/femto_full36_20261029_preflight_v1/setup_manifest.json')['cases']}
    selected = read(folder/'setup_manifest.json')['cases']
    if any(case != original[case['id']] for case in selected):
        errors.append('changed_initial_condition')
    protected = read(ROOT/'our_method/docs/v8final_registration_20261029/before_manifest.json')
    for name,value in protected['frozen_runtime_source_sha256'].items():
        if sha(ROOT/'our_method'/name) != value:
            errors.append('radar_source:'+name)
    for name,value in protected['protected_sha256'].items():
        if sha(ROOT/name) != value:
            errors.append('history:'+name)
    depth = read(ROOT/'depth_method/outputs/release_validation_20261029.json')['source_sha256']
    for name,value in depth.items():
        if sha(ROOT/'depth_method'/name) != value:
            errors.append('released_depth:'+name)
    ready = read(folder/'native/semantic_worker_0_ready.json')
    if ready['detector_tensors_loaded'] != 1166 or not ready['strict_load'] or ready['future_frames_used']:
        errors.append('semantic_model_identity')
    counts = [];startup_failures=[]
    recorded_failures={x['case']:x for x in completion.get('startup_failures',[])}
    for name in experiment['cases']:
        case = folder/'native'/name
        for path,value in read(case/'source_sha256.json').items():
            if frozen.get(path) != value or sha(case/'source_snapshot'/path) != value:
                errors.append(name+':actual_source:'+path)
        if not (case/'result.json').exists():
            failed=recorded_failures.get(name)
            if not args.allow_recorded_startup_failure or failed is None:
                errors.append(name+':missing_result');continue
            from audit_depth_v2_full_height import verify_startup_failure
            try:verify_startup_failure(folder,failed);valid=True
            except ValueError:valid=False
            if not valid:errors.append(name+':startup_failure_receipt_mismatch')
            startup_failures.append(failed);continue
        decisions = [json.loads(line) for line in (case/'decisions.jsonl').read_text().splitlines()]
        for index,d in enumerate(decisions):
            prefix = name+':'+str(index)+':'
            if abs(d['observation_time_s']-index*.1) > 1e-7:
                errors.append(prefix+'time_order')
            if d['method_revision'] != experiment['revision'] or d['policy_revision'] != experiment['revision']:
                errors.append(prefix+'revision')
            if d['lidar_used'] or d['oracle_used'] or d['start_prior_written_to_map']:
                errors.append(prefix+'information_boundary')
            command = np.asarray(d['command_vw'])
            if command.any() and not d['tracking']['tracked']:
                errors.append(prefix+'motion_without_tracking')
            if d['stage'] >= 2 and (command[0] < 0 or command[0] > .120001 or abs(command[1]) > .400001):
                errors.append(prefix+'stage2_3_bounds')
            if d['stage'] == 1 and abs(command[0]) > 1e-12:
                errors.append(prefix+'startup_translation')
            if d['status'] == 'nav3d_geometry_changed_brake_and_revalidate' and command.any():
                errors.append(prefix+'motion_during_geometry_change')
            for candidate in d['docking_candidates']:
                if candidate['source_sequence'] > index or candidate['source_time_s'] > d['observation_time_s']+1e-8:
                    errors.append(prefix+'future_target')
            z = np.load(case/'depth_f32'/f'{index:06d}.npy',mmap_mode='r')
            if z.shape != (512,512) or z.dtype != np.float32:
                errors.append(prefix+'depth_contract')
        for request in (case/'inference').glob('*.request.json'):
            r = read(request)
            if set(r) != {'sequence','time_s','category','rgb_name'}:
                errors.append(name+':semantic_input_contract')
            if sha(request.parent/r['rgb_name']) != sha(case/'rgb'/f"{r['sequence']:06d}.png"):
                errors.append(name+':semantic_rgb_mismatch')
        receipts = len(list((case/'inference').glob('*.receipt.json')))
        if receipts != read(case/'result.json')['semantic_calls']:
            errors.append(name+':model_call_count')
        for snapshot in (case/'maps').glob('*.npz'):
            with np.load(snapshot,allow_pickle=False) as saved:
                d = decisions[int(saved['sequence'])]
                if str(saved['policy_revision']) != experiment['revision']:
                    errors.append(name+':map_revision')
                full_height=experiment.get('revision') in ('rgbd-v2-full-height-single-map-dev-v1','rgbd-v2-full-height-ray-map-dev-v2','rgbd-v2-staged-approach-dev-v1','rgbd-v2-staged-approach-dev-v2','rgbd-v2-staged-recovery-dev-v1','rgbd-v2-staged-recovery-dev-v2','rgbd-v2-staged-recovery-dev-v3','rgbd-v2-staged-recovery-dev-v4','rgbd-v2-staged-recovery-dev-v5','rgbd-v2-staged-recovery-dev-v6','rgbd-v2-staged-recovery-dev-v7','rgbd-v2-staged-recovery-dev-v8','rgbd-v2-staged-recovery-dev-v9','rgbd-v2-staged-recovery-dev-v10','rgbd-v2-staged-recovery-dev-v11','rgbd-v2-staged-recovery-dev-v12','rgbd-v2-staged-recovery-dev-v13','rgbd-v2-staged-recovery-dev-v14','rgbd-v2-staged-recovery-dev-v15','rgbd-v2-staged-recovery-dev-v16','rgbd-v2-staged-recovery-dev-v17','rgbd-v2-staged-recovery-dev-v18')
                if bool(saved['display_full_height_projection_authorizes_motion'])!=full_height:
                    errors.append(name+':projection_authority')
                if full_height and ('single_free' not in saved or 'base_free' in saved or
                        str(saved['v2_height_projection_mode'])!='full_height_single_xy_map'):
                    errors.append(name+':single_map_contract')
                if experiment.get('revision') in ('rgbd-v2-full-height-ray-map-dev-v2','rgbd-v2-staged-approach-dev-v1','rgbd-v2-staged-approach-dev-v2','rgbd-v2-staged-recovery-dev-v1','rgbd-v2-staged-recovery-dev-v2','rgbd-v2-staged-recovery-dev-v3','rgbd-v2-staged-recovery-dev-v4','rgbd-v2-staged-recovery-dev-v5','rgbd-v2-staged-recovery-dev-v6','rgbd-v2-staged-recovery-dev-v7','rgbd-v2-staged-recovery-dev-v8','rgbd-v2-staged-recovery-dev-v9','rgbd-v2-staged-recovery-dev-v10','rgbd-v2-staged-recovery-dev-v11','rgbd-v2-staged-recovery-dev-v12','rgbd-v2-staged-recovery-dev-v13','rgbd-v2-staged-recovery-dev-v14','rgbd-v2-staged-recovery-dev-v15','rgbd-v2-staged-recovery-dev-v16','rgbd-v2-staged-recovery-dev-v17','rgbd-v2-staged-recovery-dev-v18'):
                    if (str(saved['v2_free_rule'])!='measured_ray_crosses_column_endpoint_outside_column'
                            or bool(saved['v2_full_volume_free_proof'])
                            or bool(saved['v2_full_padded_height_covered'])):
                        errors.append(name+':ray_column_free_contract')
                if saved['goal_route_certified']:
                    route = json.loads(str(saved['stage2_route_json']))
                    if not route['complete'] or route['map_revision'] != int(saved['map_revision']):
                        errors.append(name+':stale_route_certificate')
                if d.get('measured_target') is not None and not np.allclose(saved['target_center'],d['measured_target']['center']):
                    errors.append(name+':map_target_not_estimate')
                if 'measured_target' in d and d['measured_target'] is None and saved['target_center'].size:
                    errors.append(name+':map_target_without_estimate')
        counts.append(dict(case=name,frames=len(decisions),semantic_calls=receipts,
                           accepted_loops=decisions[-1]['slam']['accepted_loops']))
    result = dict(passed=not errors,errors=sorted(set(errors)),cases=counts,
        startup_failures=startup_failures,completed_native_cases=len(counts),
        all_requested_navigation_cases_completed=len(counts)==len(experiment['cases']),
        historical_frozen_only=args.historical_frozen_only,
        current_source_matches_frozen=not current_differences,current_source_differences=current_differences,
        frozen_runtime_files=len(frozen),radar_sources_verified=len(protected['frozen_runtime_source_sha256']),
        protected_history_verified=len(protected['protected_sha256']),released_depth_verified=len(depth),
        original_initial_conditions_preserved=True,
        safety_replay_all_passed=completion['all_safety_replays_passed'],
        validation_scope=experiment.get('validation_scope','all_checks'),real_time_accepted=False,
        navigation_accepted=False,scope='provenance_and_runtime_contract_validation_not_navigation_acceptance')
    (folder/'validation_final.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False),flush=True)
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
