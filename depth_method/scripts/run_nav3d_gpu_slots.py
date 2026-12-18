"""Run an already frozen experiment using the launcher's registered second ports.

Policy and per-case source snapshots come from the prepared directory. The
optional original36 mode restores the registered 180/300 second case limits.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time


def original36_case_limits(experiment,manifest,registration):
    cases=manifest['cases']
    if (len(cases)!=36 or len(experiment['cases'])!=36 or
            set(experiment['cases'])!={c['id'] for c in cases} or
            experiment['original_manifest_sha256']!=registration['manifest_sha256']):
        raise ValueError('Original36 time limits require the complete original task manifest')
    counts={group:sum(c['group']==group for c in cases) for group in registration['groups']}
    if counts!=registration['groups'] or sum(counts.values())!=36:
        raise ValueError('Original36 task groups changed')
    return {c['id']:registration['continuous_sim_limit_s'] if
        c['group']=='station_transfer_continuous_session' else registration['cold_sim_limit_s'] for c in cases}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--round',type=Path,required=True)
    parser.add_argument('--slot',action='append',required=True,help='physical GPU:port offset (0 or 20)')
    parser.add_argument('--semantic-gpu',type=int,required=True)
    parser.add_argument('--original36-time-limits',action='store_true')
    args=parser.parse_args()
    folder=args.round.resolve()
    slots=[tuple(map(int,value.split(':'))) for value in args.slot]
    if len(set(slots))!=len(slots) or any(offset not in (0,20) for _,offset in slots):
        raise ValueError('Distinct supported GPU/port slots required')
    if args.semantic_gpu in [gpu for gpu,_ in slots]:raise ValueError('Semantic GPU must differ from native slots')
    read=lambda path:json.loads(path.read_text())
    write=lambda path,value:path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    experiment=read(folder/'experiment.json')
    root=Path(__file__).resolve().parents[2]
    limits={name:experiment['native_seconds_limit'] for name in experiment['cases']}
    timing_source=None
    if args.original36_time_limits:
        timing_source=root/'depth_method/full36_experiment.json'
        limits=original36_case_limits(experiment,read(folder/'setup_manifest.json'),read(timing_source))
        if max(limits.values())>experiment['native_seconds_limit']:
            raise ValueError('Preparation must register at least the largest per-case time limit')
    for name,value in read(folder/'frozen_source_sha256.json').items():
        if sha(folder/'frozen_source'/name)!=value:raise RuntimeError('Frozen source integrity failure: '+name)
    native=folder/'native';native.mkdir(exist_ok=False)
    scheduler=native/'scheduler_source.py';shutil.copy2(__file__,scheduler)
    write(native/'scheduler_configuration.json',dict(slots=slots,semantic_gpu=args.semantic_gpu,
        scheduler_sha256=sha(scheduler),policy_source='unchanged prepared frozen_source',
        slot_allocation_only=not args.original36_time_limits,auto_policy_retries=0,
        case_simulation_limits_s=limits,original36_timing_restored=args.original36_time_limits,
        timing_registration_sha256=None if timing_source is None else sha(timing_source)))
    spec=importlib.util.spec_from_file_location('frozen_executor',folder/'frozen_source/depth_method/scripts/run_nav3d_development.py')
    executor=importlib.util.module_from_spec(spec);spec.loader.exec_module(executor)
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    command=[sys.executable,str(folder/'frozen_source/depth_method/scripts/serve_femto_three_stage_semantics.py'),
        '--round',str(native),'--gpu',str(args.semantic_gpu)]
    settings=read(folder/'frozen_source'/experiment['config'])
    if settings.get('semantic_search',{}).get('enabled'):command.append('--context-surfaces')
    with (native/'semantic_worker.log').open('w') as log:
        service=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        write(native/'semantic_service_launch.json',dict(pid=service.pid,gpu=args.semantic_gpu,command=command))
        try:
            began=time.monotonic()
            while not (native/'semantic_worker_0_ready.json').exists():
                if service.poll() is not None:raise RuntimeError('Semantic service exited; logs retained')
                if time.monotonic()-began>240:raise TimeoutError('Semantic readiness timeout')
                time.sleep(.5)
            def worker(item):
                name,slot=item;gpu,offset=slot
                launch=['env','FEMTO_WORKSPACE='+str(root),'/tmp/kitchen-nav-tools/bin/python',
                    str(folder/'frozen_source/depth_method/scripts/launch_femto_nav3d.py'),
                    '--output',str(native/name),'--cases',str(folder/'setup_manifest.json'),
                    '--case-id',name,'--gpu',str(gpu),'--port-offset',str(offset),
                    '--duration',str(limits[name]),'--detector','--goal-profile',experiment['revision']]
                launch += ['--nav3d-config-name',Path(experiment['config']).name]
                result=subprocess.run(['ssh','-o','BatchMode=yes','fyp',shlex.join(launch)],capture_output=True,text=True,timeout=240)
                write(native/(name+'_scheduler_launch.json'),dict(returncode=result.returncode,stdout=result.stdout,stderr=result.stderr,slot=slot))
                if result.returncode:return dict(case=name,infrastructure_failure=True,returncode=result.returncode)
                began=time.monotonic()
                while time.monotonic()-began<7200:
                    if (native/name/'result.json').exists():return dict(case=name,outcome=read(native/name/'result.json')['outcome'])
                    if (native/name/'failure.json').exists():return dict(case=name,infrastructure_failure=read(native/name/'failure.json'))
                    time.sleep(2)
                return dict(case=name,infrastructure_failure='native_wall_watchdog_no_auto_retry')
            def record(events):
                write(native/'scheduler_events.json',events);print(json.dumps(events[-1]),flush=True)
            events=executor.run_case_queue(experiment['cases'],slots,worker,record)
            write(native/'scheduler_completion.json',dict(expected=len(experiment['cases']),events=events,
                completed=sum((native/name/'result.json').exists() for name in experiment['cases'])))
        finally:
            (native/'STOP_SEMANTICS').touch();service.wait(timeout=30)


if __name__=='__main__':main()
