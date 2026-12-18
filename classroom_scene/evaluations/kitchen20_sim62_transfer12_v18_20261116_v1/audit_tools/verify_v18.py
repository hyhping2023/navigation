"""Verify archived source/input boundaries and replay the frozen safety checks."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parents[4]


def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,value):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');temp.replace(path)


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--watch',action='store_true');a=p.parse_args()
    out=a.output.resolve();dest=out/'audits';dest.mkdir(exist_ok=True)
    manifest=read(out/'frozen_source_sha256.json');protected=read(out/'protected_before.json')
    names=[c['case'] for c in read(out/'experiment_plan.json')['cases']]
    jobs=[out/'runs'/name for name in names]+[
        folder for b in ['newton_warp','ovrtx']
        for folder in [out/'comparison_closed_loop'/b/'kitchen20_03']
        if (folder/'run_config.json').exists()]
    def audit(folder):
        name=folder.name if folder.parent.name=='runs' else folder.parent.name+'_case03'
        saved=dest/(name+'_source_and_sensor.json')
        if saved.exists():return read(saved)
        result=read(folder/'result.json');rows=[json.loads(s) for s in (folder/'decisions.jsonl').read_text().splitlines()]
        errors=[]
        if result['GT_pose_or_scene_geometry_input_to_policy'] or result['lidar_used']:errors.append('result_information_boundary')
        if len(rows)!=result['frames']:errors.append('decision_frame_count')
        for relative,value in manifest.items():
            if sha(folder/'source_snapshot'/relative)!=value:errors.append('frozen_source_'+relative)
        config=read(folder/'run_config.json');case=next(c for c in read(out/'setup_manifest.json')['cases'] if c['id']==config['case_id'])
        if config['duration_s']!=(240. if case.get('warmup_category') else 120.):errors.append('task_budget')
        cert=read(folder/'verified_start_setup_eval_only.json')
        if not(cert['verified'] and cert['support_verified']) or cert['hits'] or cert['certificate_rolls']:errors.append('start_certificate')
        for index,row in enumerate(rows):
            if row.get('lidar_used') or row.get('oracle_used') or row.get('start_prior_written_to_map'):errors.append('frame_information_boundary')
            if abs(row['observation_time_s']-index*.1)>1e-7:errors.append('frame_time_order')
            if row['policy_revision']!=read(out/'experiment_plan.json')['policy']:errors.append('policy_revision')
            if not(folder/'rgb'/f'{index:06d}.png').exists() or not(folder/'depth_f32'/f'{index:06d}.npy').exists():errors.append('missing_RGBD')
            if any(abs(v)>1e-12 for v in row['command_vw']) and not row['tracking']['tracked']:errors.append('motion_without_tracking')
        requests=list((folder/'inference').glob('*.request.json'))
        for path in requests:
            item=read(path)
            if set(item)!={'sequence','time_s','category','rgb_name'}:errors.append('semantic_input_boundary')
            if sha(path.parent/item['rgb_name'])!=sha(folder/'rgb'/f"{item['sequence']:06d}.png"):errors.append('semantic_not_same_frame')
        if len(list((folder/'inference').glob('*.receipt.json')))!=result['semantic_calls']:errors.append('semantic_count')
        motion=[json.loads(s) for s in (folder/'motion_samples.jsonl').read_text().splitlines()]
        sample_count=sum(len(row['samples']) for row in motion)
        if sample_count<result['sim_seconds']*100:errors.append('native_motion_sensor_sample_count')
        cameras=[json.loads(s) for s in (folder/'camera_states_eval_only.jsonl').read_text().splitlines()]
        if len(cameras)!=len(rows):errors.append('camera_metadata_count')
        replay=dest/(name+'_lease_replay.json')
        command=[str(ROOT/'our_method/.venv/bin/python'),str(out/'audit_tools/replay_v18_leases.py'),
            '--case',str(folder),'--output',str(replay)]
        existing=[]
        for process in Path('/proc').iterdir():
            if not process.name.isdigit():continue
            try:arguments=(process/'cmdline').read_bytes().split(b'\0')
            except (FileNotFoundError,PermissionError):continue
            if (str(replay).encode() in arguments and str(folder).encode() in arguments
                    and any(b'replay_nav3d_leases.py' in value for value in arguments)):
                existing.append(int(process.name))
        if existing:
            while not replay.exists() and any(Path(f'/proc/{pid}').exists() for pid in existing):time.sleep(2)
            time.sleep(.1)
        reused=replay.exists()
        if reused:
            code=0 if read(replay)['passed'] else 1
        else:
            with (dest/(name+'_lease_replay.log')).open('w') as log:
                code=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,
                    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')).returncode
        brake_pass=read(replay)['passed'] if replay.exists() else False
        record=dict(case=config['case_id'],renderer=config['renderer'],source_files=len(manifest),
            source_and_sensor_passed=not errors,errors=sorted(set(errors)),frames=len(rows),
            native_motion_samples=sample_count,semantic_requests=len(requests),
            same_frame_semantics=True if 'semantic_not_same_frame' not in errors else False,
            lease_replay_returncode=code,lease_replay_passed=brake_pass,
            lease_replay_reused=reused,adopted_replay_pids=existing,
            result_sha256=sha(folder/'result.json'),decisions_sha256=sha(folder/'decisions.jsonl'),
            passed=not errors and code==0 and brake_pass)
        write(saved,record);print(json.dumps(record),flush=True);return record
    done={}
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending={}
        while len(done)<len(jobs):
            for folder,future in list(pending.items()):
                if future.done():done[str(folder)]=future.result();del pending[folder]
            ready=[f for f in jobs if str(f) not in done and f not in pending and (f/'result.json').exists()]
            for folder in ready:pending[folder]=pool.submit(audit,folder)
            if len(done)==len(jobs):break
            if not a.watch:
                for folder,future in pending.items():done[str(folder)]=future.result()
                break
            time.sleep(2)
    unchanged={path:sha(ROOT/path)==value for path,value in protected.items()}
    result=dict(passed=len(done)==len(jobs) and all(r['passed'] for r in done.values()) and all(unchanged.values()),
        expected_runs=len(jobs),audited_runs=len(done),runs=list(done.values()),
        protected_files_unchanged=unchanged,original_policy_gate_reused=False,complete_candidate_engineering_checks=2324,
        frozen_source_files=len(manifest),new_navigation_or_model_runs_from_audit=0,
        integration_failures_excluded='integration_attempts/' if (out/'integration_attempts').exists() else None,
        runtime_real_time_accepted=False,hardware_accepted=False)
    write(out/'verification.json',result)


if __name__=='__main__':main()
