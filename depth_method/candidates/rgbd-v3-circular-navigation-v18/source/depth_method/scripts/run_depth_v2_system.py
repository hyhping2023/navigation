"""Freeze, run and audit the complete opt-in depth-v2 navigation system."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'depth_method'),str(ROOT/'our_method'),str(Path(__file__).resolve().parent)]
from run_nav3d_development import prepare,native,read,write,sha
from rgbd_v2.validation import protected_assets,geometry_preflight
from femto_dev.stage2_nav3d import load_nav3d
from rgbd_v2.system_audit import replay_nonzero_commands


def audit_system(output):
    experiment=read(output/'experiment.json');cases=[]
    frozen=read(output/'frozen_source_sha256.json')
    frozen_errors=[p for p,h in frozen.items() if sha(output/'frozen_source'/p)!=h]
    for name in experiment['cases']:
        folder=output/'native'/name
        if not (folder/'result.json').exists():
            cases.append(dict(case=name,infrastructure_failure=True));continue
        result=read(folder/'result.json');score=read(folder/'scoring_eval_only.json')
        decisions=[json.loads(line) for line in (folder/'decisions.jsonl').read_text().splitlines()]
        controls=[json.loads(line) for line in (folder/'control.jsonl').read_text().splitlines()]
        errors=[];last_sequence=-1;last_time=-1.
        case_sources=read(folder/'source_sha256.json')
        errors.extend('case_source:'+p for p,h in case_sources.items() if sha(folder/'source_snapshot'/p)!=h or p in frozen and frozen[p]!=h)
        for row in decisions:
            seq=row['observation_sequence'];capture=row['observation_wall_monotonic_s'];finish=row['decision_wall_monotonic_s']
            if seq<=last_sequence or row['observation_time_s']<=last_time or finish<capture:errors.append('causal_clock_or_sequence')
            last_sequence=seq;last_time=row['observation_time_s']
            for sub,key in [('rgb','source_rgb_sha256'),('depth_f32','source_depth_sha256')]:
                suffix='.png' if sub=='rgb' else '.npy'
                path=folder/sub/f'{seq:06d}{suffix}'
                if row.get('source_artifact_hash_scope')=='canonical_numpy_array_bytes':
                    from PIL import Image
                    value=np.asarray(Image.open(path).convert('RGB')) if sub=='rgb' else np.load(path)
                    digest=hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
                else:digest=sha(path)
                if digest!=row[key]:errors.append('source_hash')
            if row.get('system_receiver_accepted') and any(row['command_vw']):
                admission=row.get('control_admission_wall_s',row['native_received_wall_monotonic_s'])
                if not row['all_early_brakes_certified'] or not 0<=admission-capture<row['valid_for_s']:
                    errors.append('accepted_expired_or_uncertified_nonzero')
        times=np.asarray([c['wall_monotonic_s'] for c in controls]);sim=np.asarray([c['sim_time_s'] for c in controls])
        if len(times)>1 and (np.diff(times)<=0).any():errors.append('nonmonotonic_control')
        # The native loop deliberately never runs physics faster than the
        # capture lease clock. Inspect elapsed intervals, not total wall time.
        if len(times)>1 and (np.diff(sim)>np.diff(times)+1e-3).any():errors.append('physics_faster_than_lease_clock')
        external=[]
        for actuator in sorted(folder.glob('control_process_*')):
            ticks=[json.loads(line) for line in (actuator/'ticks.jsonl').read_text().splitlines()]
            job=read(actuator/'config.json');completion=read(actuator/'completion.json')
            actuator_errors=[];stamps=np.asarray([r['wall_monotonic_s'] for r in ticks])
            if len(stamps)>1 and (np.diff(stamps)<=0).any():actuator_errors.append('nonmonotonic_tick')
            for r in ticks:
                if r['epoch']!=job['epoch'] or r['clock_domain']!=job['clock_domain']:actuator_errors.append('epoch_or_clock')
                if r['lease_active'] and (not r['feedback_current'] or not
                        0<=r['wall_monotonic_s']-r['lease_capture_wall_s']<r['lease_valid_for_s']):
                    actuator_errors.append('expired_lease_or_feedback')
            if any(completion['final_applied_vw']):actuator_errors.append('shutdown_not_zero')
            gaps=np.diff(stamps)
            external.append(dict(folder=actuator.name,ticks=len(ticks),errors=actuator_errors,
                control_interval_p99_ms=None if not len(gaps) else float(np.percentile(gaps,99)*1000),
                final_requested_zero=not any(completion['final_applied_vw']),
                native_wheel_transport_remains_render_bound=True))
            errors.extend(actuator.name+':'+e for e in actuator_errors)
        captured=len(list((folder/'depth_f32').glob('*.npy')))
        accepted_nonzero=sum(bool(row.get('system_receiver_accepted')) and any(row['command_vw']) for row in decisions)
        brake_replay=replay_nonzero_commands(folder,decisions)
        write(folder/'system_brake_replay.json',brake_replay)
        semantic_replies=len(list((folder/'inference').glob('*.response.npz')))
        item=dict(case=name,outcome=result['outcome'],score=score,captured_frames=captured,processed_frames=len(decisions),
            dropped_source_frames=0 if not decisions else decisions[-1].get('dropped_source_frames',0),
            accepted_nonzero_packets=accepted_nonzero,nonzero_control_ticks=sum(any(c['applied_vw']) for c in controls),
            source_clock_and_artifact_audit_passed=not errors,errors=errors,
            nonzero_full_body_replay_accepted=bool(brake_replay['passed'] and accepted_nonzero>0),
            brake_replay=brake_replay,zero_motion_is_not_navigation_acceptance=True,
            control=result['control'],independent_control_audit=external,semantic_calls=semantic_replies,
            semantic_calls_observed_before_worker_shutdown=result.get('semantic_calls',0))
        cases.append(item)
    assets=protected_assets()
    receipt=dict(scope='complete_depth_v2_system_original_two_case_development',cases=cases,
        expected_cases=experiment['cases'],frozen_source_errors=frozen_errors,protected_assets=assets,
        navigation_acceptance=bool(len(cases)==2 and all(c.get('score',{}).get('strict_success',False) and
            c.get('source_clock_and_artifact_audit_passed',False) and c.get('nonzero_full_body_replay_accepted',False) for c in cases)),
        six_repeats_started=False,original36_started=False)
    write(output/'system_audit.json',receipt)
    print(json.dumps(receipt,ensure_ascii=False,indent=2));return receipt


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=['prepare','native','audit'],required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--config',type=Path,default=ROOT/'depth_method/config/femto_depth_v2_system_20mm_v2.json')
    parser.add_argument('--duration',type=float,default=120.);parser.add_argument('--gpus',default='0,5')
    parser.add_argument('--semantic-gpu',type=int,default=7);args=parser.parse_args();output=args.output.resolve()
    if args.mode=='prepare':
        config=load_nav3d(args.config)
        if not config['development']['stage2_navigation']['depth_v2'].get('system',{}).get('enabled'):
            raise ValueError('Select a complete-system configuration')
        prepare(output,['door_cold_start_05','workarea_random_cold_start_06'],args.duration,args.config.resolve(),register_experiment=False)
        record=read(output/'experiment.json');record.update(scope='complete_depth_v2_system_original_conditions_development',
            entry='depth_method/scripts/run_depth_v2_system.py',
            system_revision=config['development']['stage2_navigation']['depth_v2']['system']['revision'],
            real_capture_clock=True,physics_paused_for_inference=False,default_selection_changed=False)
        v2=config['development']['stage2_navigation']['depth_v2']
        if v2.get('verified_start',{}).get('enabled',False):
            record.update(scope='independent_user_authorized_verified_20mm_start_development',
                information_condition='fixed_verified_0p50m_start_20mm_to_1150mm_and_support',
                additional_setup_information=True,original_start_prior_z_preserved=True,
                verified_start_contract=v2['verified_start'],original_conditions_navigation_comparison=False)
        if v2.get('simulation_measurement_contract'):
            record.update(simulation_measurement_contract=v2['simulation_measurement_contract'],
                          original_measurement_error_model_preserved=False,physical_sensor_calibration_accepted=False)
        write(output/'experiment.json',record);write(output/'geometry_preflight.json',geometry_preflight(config))
    elif args.mode=='native':
        experiment=read(output/'experiment.json')
        preflight=geometry_preflight(load_nav3d(output/'frozen_source'/experiment['config']))
        if not preflight['passed']:
            write(output/'native_preflight_rejection.json',preflight)
            raise SystemExit('Complete-system geometry preflight rejected; no native process was started')
        native(output,[int(g) for g in args.gpus.split(',')],args.semantic_gpu)
    else:audit_system(output)


if __name__=='__main__':main()
