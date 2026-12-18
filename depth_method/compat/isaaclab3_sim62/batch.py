"""Run twelve isolated Sim 6.2 jobs, with one frozen semantic service."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import threading
import time

ROOT=Path(__file__).resolve().parents[3]


def read(path):return json.loads(Path(path).read_text())
def write(path,value):
    path=Path(path);temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');temporary.replace(path)


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--gpus',default='0,1,3,4,5,6');p.add_argument('--per-gpu',type=int,default=2)
    p.add_argument('--semantic-gpu',type=int,default=7);a=p.parse_args();out=a.output.resolve()
    if not read(out/'preflight/native_preflight.json')['passed']:raise ValueError('Native sensor/policy preflight required')
    if not read(out/'scene_adaptation.json')['passed']:raise ValueError('Resolved scene preflight required')
    plan=read(out/'experiment_plan.json');names=[c['case'] for c in plan['cases']]
    gate_path=out/'engineering/frozen_policy_gate.json'
    gate=read(gate_path)
    expected_count=2284
    if plan.get('selected_version')=='rgbd-v4final':
        sys.path.insert(0,str(ROOT/'depth_method/scripts'))
        from run_v4final import verified_entry
        release,_=verified_entry()
        engineering=release['engineering']
        if (hashlib.sha256(gate_path.read_bytes()).hexdigest()!=engineering['sha256']
                or hashlib.sha256(gate_path.with_name('engineering_tests.xml').read_bytes()).hexdigest()!=engineering['xml_sha256']):
            raise ValueError('Batch engineering receipt differs from the selected final release')
        expected_count=engineering['total']
    if not(gate['all_checks_passed'] and gate['all_tests_executed'] and gate['passed']==gate['total']==expected_count):
        raise ValueError('Complete matching policy engineering receipt required')
    hashes=read(out/'frozen_source_sha256.json')
    if gate['source_sha256']!=hashes or any(hashlib.sha256((out/'frozen_source'/s).read_bytes()).hexdigest()!=h for s,h in hashes.items()):
        raise ValueError('Policy/gate source mismatch')
    gpus=[int(v) for v in a.gpus.split(',')]
    if a.semantic_gpu in gpus or len(set(gpus))!=len(gpus):raise ValueError('Separate GPU roles required')
    state=dict(started_utc=datetime.now(timezone.utc).isoformat(),status='starting_semantics',
        native_gpus=gpus,semantic_gpu=a.semantic_gpu,per_gpu=a.per_gpu,requested_cases=names,
        automatic_retries=0,attempts=[])
    write(out/'batch_status.json',state)
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    command=[str(ROOT/'our_method/.venv/bin/python'),str(out/'frozen_source/depth_method/scripts/serve_femto_three_stage_semantics.py'),
        '--round',str(out/'runs'),'--gpu',str(a.semantic_gpu),'--context-surfaces','--config-per-case']
    semantic_log=(out/'semantic_worker.log').open('w')
    service=subprocess.Popen(command,env=env,stdout=semantic_log,stderr=subprocess.STDOUT,start_new_session=True)
    write(out/'semantic_service_launch.json',dict(pid=service.pid,command=command))
    lock=threading.Lock();startup_lock=threading.Lock();processes={}
    def worker(item):
        name,gpu,slot=item;folder=out/'runs'/name
        with lock:
            state['attempts'].append(dict(case=name,gpu=gpu,slot=slot,status='starting',started_utc=datetime.now(timezone.utc).isoformat()))
            write(out/'batch_status.json',state)
        internal='/workspace/navigation/'+str(folder.relative_to(ROOT))
        kit_args=f'--/renderer/activeGpu={gpu} --/renderer/multiGpu/enabled=false --/plugins/carb.tasking.plugin/threadCount=6 --/plugins/omni.tbb.globalcontrol/maxThreadCount=6 --/app/settings/persistent=false'
        shell='source /home/ubuntu/isaaclab3-sim62.env\nexec '+shlex.join([
            '/home/ubuntu/envs/isaaclab3-sim6.2/bin/python',
            '/workspace/navigation/depth_method/compat/isaaclab3_sim62/entry.py','--output',internal,
            '--device','cuda:0','--kit_args='+kit_args])
        cmd=['docker','exec','--user','ubuntu','-e',f'CUDA_VISIBLE_DEVICES={gpu}',
            '-e','OMP_NUM_THREADS=1','-e','OPENBLAS_NUM_THREADS=1','-e','MKL_NUM_THREADS=1',
            '-e','PYTHONDONTWRITEBYTECODE=1','team-gpu7','bash','-c',shell]
        job=read(folder/'run_config.json');job['gpu']=gpu;write(folder/'run_config.json',job)
        began=time.monotonic()
        startup_lock.acquire()
        with (folder/'isaac.log').open('w') as log:
            proc=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            with lock:
                processes[name]=proc
                row=next(r for r in state['attempts'] if r['case']==name)
                row.update(pid=proc.pid,status='running');write(out/'batch_status.json',state)
            # Serialize Kit/extension initialization, then overlap full navigation.
            try:
                while proc.poll() is None and not(folder/'lab3_camera/ready.json').exists():
                    time.sleep(.25)
            finally:startup_lock.release()
            returncode=proc.wait()
        result=read(folder/'result.json') if (folder/'result.json').exists() else None
        with lock:
            row.update(returncode=returncode,status='complete' if result else 'infrastructure_failure',
                wall_s=time.monotonic()-began,outcome=None if result is None else result['outcome'],
                frames=0 if result is None else result['frames'])
            write(out/'batch_status.json',state)
            print(json.dumps(row),flush=True)
        return row
    try:
        began=time.monotonic()
        while not(out/'runs/semantic_worker_0_ready.json').exists():
            if service.poll() is not None:raise RuntimeError('Semantic model initialization failed; see semantic_worker.log')
            if time.monotonic()-began>300:raise TimeoutError('Semantic initialization timeout')
            time.sleep(.5)
        state['status']='running';write(out/'batch_status.json',state)
        slots=[(g,s) for s in range(a.per_gpu) for g in gpus]
        # Each submitted job has a fixed GPU/slot; twelve requested cases are launched once.
        if len(slots)<len(names):raise ValueError('This batch requires one isolated slot per case')
        with ThreadPoolExecutor(max_workers=len(names)) as pool:
            futures=[pool.submit(worker,(name,*slots[i])) for i,name in enumerate(names)]
            for f in as_completed(futures):f.result()
        state['status']='complete' if all(r['status']=='complete' for r in state['attempts']) else 'incomplete'
        state['finished_utc']=datetime.now(timezone.utc).isoformat();write(out/'batch_status.json',state)
    finally:
        # The service is stopped only after every owned native subprocess has exited.
        if any(p.poll() is None for p in processes.values()):
            raise RuntimeError('Native clients still active; semantic service preserved')
        (out/'runs/STOP_SEMANTICS').touch()
        try:service.wait(timeout=30)
        except subprocess.TimeoutExpired:
            service.terminate();service.wait(timeout=15)
        semantic_log.close()


if __name__=='__main__':main()
