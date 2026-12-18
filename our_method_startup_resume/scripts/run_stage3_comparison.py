"""Freeze and execute the original/servo/servo+MPC third-stage comparison."""
import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback
from rgbnav.evaluation import sha256
from rgbnav.stage3_comparison_runtime import write

ROOT=Path(__file__).resolve().parents[1]


def prepare(folder):
    folder.mkdir(parents=True,exist_ok=False)
    parent=ROOT/'outputs/test_v76_r16_three_stage_10_20261024'
    manifest=copy.deepcopy(json.loads((parent/'manifest.json').read_text()))
    cases=[next(c for c in manifest['cases'] if c['id']==f'task_{n:06d}_a00') for n in [20,47,9,58,63,96]]
    protocol=dict(variants=['original','servo','servo_mpc'],
        purpose='Compare control inside original R16 stage 3, without taught stations or benchmark-goal control.',
        initialization='Run unmodified R16 stages 1/2 once per case; fork complete controller/SLAM/target state and actual dynamic physical state at the first stage-3 packet.',
        information='All modes use the same original current RGB, C1, SAM3.1, MoGe target-only depth and BLIP2 pipeline; no new teaching or world coordinates.',
        paired_path='The two new modes share the exact committed C1/RGB-derived route, including any no-route fallback; baseline retains original stage-3 behavior.',
        goal='Nearest checked candidate along locked original C1/RGB centerline, from unchanged minimum standoff in 2.5 cm increments (five candidates); no claim of globally closest pose.',
        scope='Six repeatedly observed development cases. New stages 1/2 supply common forks; variants are terminal branches, not 18 independent full-navigation tasks.',
        physics_hz=120,control_hz=30,observation_hz=10,stage3_max_sim_s=16.,
        physics_paused_during_inference=True,real_time_demonstrated=False,
        thresholds_declared_before_rollout=True,
        task_acceptance=dict(centerline_m=.03,facade_heading_rad=.05,object_center_distance_regression_m=.01,
            autonomous_stop=True,target_visible=True,settled=True,no_collision=True),
        comparison_metrics=['object-center distance','geometric centerline lateral error','facade heading error',
            'old GT score (separate)','sim time to terminal decision','full stage including braking tail',
            'endpoint path length','sustained gear changes','end-to-end decision p50/p95/max',
            'controller/solver time','reference setup time','MPC deadline/fallback rate'],
        speed_targets=dict(end_to_end_p95_s=.1,mpc_solve_budget_s=.025),
        no_automatic_policy_retries=True,default_R16_changed=False)
    manifest.update(cases=cases,purpose='stage3_controller_comparison_development',stage3_protocol=protocol,
                    source_original_evaluation=str(parent),fresh_holdout_result=False)
    write(folder/'manifest.json',manifest);write(folder/'protocol.json',protocol)
    write(folder/'config.json',manifest['adapter_config'])
    for name,digest in manifest['evaluation_source_sha256'].items():
        if sha256(ROOT/name)!=digest:raise ValueError('Original R16 runtime changed: '+name)
    write(folder/'original_R16_validation.json',dict(unchanged=True,hashes=manifest['evaluation_source_sha256']))
    sources=[*(ROOT/'rgbnav').glob('*.py'),*(ROOT/'scripts').glob('*stage3*.py'),
        ROOT/'scripts/run_slam_handoff_kit.py',ROOT/'tests/test_stage3_control.py',
        ROOT.parent/'wam_nav/wamnav/isaac_runtime.py',ROOT.parent/'wam_nav/wamnav/client.py']
    frozen={}
    for source in sources:
        dest=folder/'source_snapshot'/source.relative_to(ROOT.parent)
        dest.parent.mkdir(exist_ok=True,parents=True);shutil.copy2(source,dest);frozen[str(source)]=sha256(source)
    write(folder/'frozen_sources.json',frozen)


def execute(folder):
    base_env=dict(os.environ,PYTHONPATH=str(ROOT)+':'+str(ROOT.parent/'wam_nav'),
                  OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1')
    began=time.monotonic();owned=[];ports=[]
    def start(name,cmd,env=None):
        log=(folder/(name+'.log')).open('w')
        p=subprocess.Popen(cmd,cwd='/tmp',env=env or base_env,stdout=log,stderr=subprocess.STDOUT,
                           stdin=subprocess.DEVNULL,start_new_session=True)
        owned.append((p,log));write(folder/(name+'_launch.json'),dict(pid=p.pid,command=cmd));return p
    try:
        for batch in [range(3),range(3,6)]:
            active=[];services=[];tunnels=[];load_began=time.monotonic()
            for i in batch:
                port=20020+i;kit_port=9120+i;slot=i%3;ports.append((i,kit_port))
                ep=folder/f'eval_{i}';ep.mkdir(exist_ok=True)
                env=dict(base_env,CUDA_VISIBLE_DEVICES=str(slot+4))
                services.append(start(f'service_{i}',[sys.executable,str(ROOT/'scripts/serve_stage3_comparison.py'),
                    '--folder',str(ep),'--port',str(port)],env))
            while not all((folder/f'eval_{i}/service_ready.json').exists() for i in batch):
                if any(p.poll() is not None for p in services):raise RuntimeError('Stage3 model service failed')
                if time.monotonic()-load_began>600:raise TimeoutError('Stage3 model startup timeout')
                write(folder/'pipeline_status.json',dict(phase='loading_models',batch=list(batch),wall_s=time.monotonic()-began))
                time.sleep(2)
            for i in batch:
                port=20020+i;kit_port=9120+i;slot=i%3
                tunnels.append(start(f'tunnel_{i}',['ssh','-N','-o','BatchMode=yes','-o','ExitOnForwardFailure=yes',
                     '-R',f'127.0.0.1:{port}:127.0.0.1:{port}','fyp']))
                time.sleep(.5)
                active.append(start(f'kit_{i}',['docker','exec','-u','ubuntu','team-gpu7',
                    '/tmp/kitchen-nav-tools/bin/python',str(ROOT/'scripts/run_stage3_comparison_kit.py'),
                    '--folder',str(folder),'--case-index',str(i),'--gpu',str(slot),
                    '--port',str(kit_port),'--policy-port',str(port)]))
            batch_began=time.monotonic()
            while any(p.poll() is None for p in active):
                if any(p.poll() is not None for p in services+tunnels) or any(p.poll() not in (None,0) for p in active):
                    raise RuntimeError('Stage3 comparison process failed; see owned logs')
                if time.monotonic()-batch_began>5400:raise TimeoutError('Stage3 comparison batch time bound')
                write(folder/'pipeline_status.json',dict(phase='running',batch=list(batch),wall_s=time.monotonic()-began))
                time.sleep(3)
            for p in services+tunnels:
                if p.poll() is None:os.killpg(p.pid,signal.SIGTERM)
                p.wait(timeout=30)
        for name,digest in json.loads((folder/'frozen_sources.json').read_text()).items():
            if sha256(Path(name))!=digest:raise ValueError('Frozen source changed during comparison: '+name)
        results=[json.loads((folder/f'eval_{i}/result.json').read_text()) for i in range(6)]
        write(folder/'result.json',dict(status='completed',cases=results,wall_s=time.monotonic()-began))
        write(folder/'pipeline_status.json',dict(phase='completed',wall_s=time.monotonic()-began))
    except BaseException:
        write(folder/'pipeline_error.json',dict(traceback=traceback.format_exc()));raise
    finally:
        sys.path.insert(0,str(ROOT.parent/'wam_nav/scripts'))
        from run_test3 import stop_actor
        for i,port in ports:
            launch=folder/f'eval_{i}/kit/launch.json'
            if launch.exists():stop_actor(json.loads(launch.read_text()),port)
        for p,_ in owned:
            if p.poll() is None:os.killpg(p.pid,signal.SIGTERM)
        for p,log in owned:
            try:p.wait(timeout=20)
            except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait(timeout=20)
            log.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--prepare-only',action='store_true');p.add_argument('--execute-only',action='store_true')
    args=p.parse_args();folder=args.output.resolve()
    if args.execute_only:execute(folder)
    else:
        prepare(folder)
        if not args.prepare_only:
            cmd=[sys.executable,str(Path(__file__).resolve()),'--output',str(folder),'--execute-only']
            with (folder/'supervisor.log').open('w') as log:
                child=subprocess.Popen(cmd,cwd=ROOT,env=dict(os.environ,PYTHONPATH=str(ROOT)+':'+str(ROOT.parent/'wam_nav')),
                    stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            write(folder/'supervisor_launch.json',dict(pid=child.pid,command=cmd));print(json.dumps(dict(pid=child.pid,folder=str(folder))))
