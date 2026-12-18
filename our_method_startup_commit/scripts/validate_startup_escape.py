"""Replay all startup commands, including source-bound zero-only brake recovery."""
import argparse
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rgbnav.evaluation import read_json,sha256,write_json
from rgbnav.lidar_map import LidarMap
from rgbnav.motion_lease import leased_motion_safe
from rgbnav.startup_egress import StartupEgressChecker
from rgbnav.startup_brake import StartupBrake
from scripts.replay_ray_refinement import RayReplay
from scripts.report_startup_escape import check_protected


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation',type=Path,required=True)
    args=parser.parse_args();folder=args.evaluation.resolve();manifest=read_json(folder/'manifest.json')
    config=manifest['adapter_config'];check_protected(folder)
    records=[]
    for number,case in enumerate(manifest['cases'],1):
        source=folder/'policy_outputs'/f'episode_{number:03d}_{case["task"]["target"]["name"]}'
        rows=[json.loads(s) for s in (source/'predictions.jsonl').read_text().splitlines()]
        ray=RayReplay(source,rows,config);brake=StartupBrake(config)
        counts=dict(nonzero_current_native=0,reverse_owned=0,retained_zero_brakes=0)
        retained=[]
        model_velocity=np.zeros(2);model_command=np.zeros(2);model_time=0.
        model_distance=model_reverse=0.;model_max_error=0.
        for row in rows:
            state=row.get('controller_state',{});command=np.asarray(row['command_vw'],float)
            elapsed=row['time_s']-model_time;ticks=round(elapsed*config['execution']['control_hz'])
            assert abs(ticks/config['execution']['control_hz']-elapsed)<1e-7
            for tick in range(ticks):
                stamp=model_time+tick/config['execution']['control_hz']
                desired=model_command if stamp<model_time+config['execution']['command_lease_s']-1e-9 else np.zeros(2)
                delta=np.asarray(config['execution']['max_command_delta_per_control'])
                model_velocity+=np.clip(desired-model_velocity,-delta,delta)
                model_distance+=abs(float(model_velocity[0]))/config['execution']['control_hz']
                model_reverse+=max(0.,-float(model_velocity[0]))/config['execution']['control_hz']
            odometry=state.get('startup_execution_odometry')
            if odometry and config['startup_active_observation'].get('command_odometry_budget'):
                error=max(abs(odometry['distance_m']-model_distance),abs(odometry['reverse_m']-model_reverse))
                model_max_error=max(model_max_error,error)
                assert error<1e-7,(case['id'],row['time_s'],error)
            model_command=command.copy();model_time=row['time_s']
            stage=state.get('task_stage',{}).get('index')
            if command[0]<0.:assert stage==1 and state.get('bounded_startup_reverse_authorized')
            if stage!=1:continue
            adaptive=state.get('adaptive_startup',{});active=adaptive.get('active_observation',{})
            assert adaptive.get('egress_distance_m',0.)<=config['startup_egress']['maximum_total_distance_m']+1e-7
            assert active.get('reverse_distance_m',0.)<=config['startup_active_observation']['maximum_reverse_m']+1e-7
            assert active.get('turn_actions',0)<=6 and active.get('translation_actions',0)<=4
            assert active.get('reverse_actions',0)<=2 and active.get('exploration_actions',0)<=2
            recovery=state.get('startup_retained_brake_certificate')
            if not command.any() and not recovery:continue
            grid=LidarMap(config)
            with np.load(source/f'frame_{row["frame"]:06d}.npz') as data:
                for name in grid.FIELDS:setattr(grid,name,data[name].copy())
                grid.origin=data['origin'].copy();grid.time=row['time_s'];grid.uncertainty_m=float(data['pose_uncertainty_m'])
                grid.ray_refinement=ray.context(row,data);base=data['map_from_base'].copy()
            pose=np.r_[base[:2,3],np.arctan2(base[1,0],base[0,0])]
            previous=np.asarray(state['safety_previous_velocity_vw'],float)
            checker=StartupEgressChecker(grid,state['adaptive_startup']['egress_anchor_xy'])
            checker.margin=state['final_command_gate']['margin_m']
            if command.any():
                assert abs(checker.margin-grid.motion_margin)<1e-9
                assert leased_motion_safe(checker,pose,previous,command),(case['id'],row['time_s'])
                counts['nonzero_current_native']+=1
                brake.remember(pose,previous,command,row['time_s'])
                if command[0]<0.:
                    assert command[0]>=-.06-1e-9 and abs(command[1])<=.30+1e-9
                    counts['reverse_owned']+=1
            else:
                assert recovery['zero_command_only'] and recovery['ordinary_margin_unchanged']
                assert brake.allows(grid,pose,previous,row['time_s'],row['time_s'],grid.ray_refinement.current is not None)
                assert abs(brake.info['source_time_s']-recovery['source_time_s'])<1e-8
                counts['retained_zero_brakes']+=1;retained.append(dict(time_s=row['time_s'],**recovery))
        records.append(dict(id=case['id'],**counts,retained_brakes=retained,
                            command_odometry_max_replay_error_m=model_max_error))
    for name,digest in manifest['evaluation_source_sha256'].items():assert sha256(ROOT/name)==digest
    for name,digest in read_json(folder/'preflight.json')['source_snapshot_sha256'].items():
        assert sha256(folder/'source_snapshot'/name)==digest
    check_protected(folder)
    for name,digest in read_json(folder/'preflight.json')['baseline_protected_sha256'].items():
        assert sha256(Path(manifest['baseline_evaluation'])/name)==digest
    if (folder/'engineering_iteration_v2.json').exists():
        old=read_json(folder/'engineering_iteration_v2.json')
        for name,digest in old['sha256'].items():assert sha256(Path(old['evaluation'])/name)==digest
    tests=ET.parse(folder/'tests.xml').getroot();suites=list(tests.iter('testsuite'))
    assert all(int(s.attrib.get('failures',0))==0 and int(s.attrib.get('errors',0))==0 for s in suites)
    result=dict(passed=True,test_count=sum(int(s.attrib['tests']) for s in suites),records=records,
        all_nonzero_stage_one_commands_pass_current_native_and_all_early_brakes=True,
        retained_zero_brakes_reconstructed_from_original_source_and_current_obstacles=True,
        no_reverse_in_later_stages=True,previous_results_and_reports_unchanged=True,
        frozen_runtime_and_default_config_verified=True)
    assert config==read_json(ROOT/'config/method.json')
    write_json(folder/'final_integrity_validation.json',result)
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
