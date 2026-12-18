"""Six native Isaac processes; one execution per original frozen task."""
import concurrent.futures
import json
import os
from pathlib import Path
import queue
import shlex
import socket
import subprocess
import threading
import time

ROOT=Path(__file__).resolve().parents[2]
PRE=ROOT/'depth_method/outputs/femto_full36_20261029_preflight_v1'
ROUND=ROOT/'depth_method/outputs/femto_full36_native_20261029_v1'
SOURCE=PRE/'frozen_source'


def read(path):
    try:return json.loads(path.read_text())
    except (OSError,json.JSONDecodeError):return None


def main():
    ROUND.mkdir(exist_ok=False)
    manifest=read(PRE/'setup_manifest.json');pending=queue.Queue();groups={}
    for c in manifest['cases']:groups.setdefault(c['group'],[]).append(c)
    order=[]
    while any(groups.values()):
        for group,items in groups.items():
            if items:case=items.pop(0);pending.put(case);order.append(case['id'])
    (ROUND/'execution_order.json').write_text(json.dumps(order,indent=2)+'\n')
    # This service receives only current RGB, category, sequence and time.
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1')
    log=(ROUND/'semantic_worker.log').open('w')
    semantic=subprocess.Popen([str(ROOT/'our_method/.venv/bin/python'),str(SOURCE/'depth_method/scripts/serve_femto_three_stage_semantics.py'),
        '--round',str(ROUND),'--gpu','7'],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
    (ROUND/'semantic_service_launch.json').write_text(json.dumps({'pid':semantic.pid,'gpu':7},indent=2))
    lock=threading.Lock();events=[]
    def record(event):
        with lock:
            events.append(event)
            (ROUND/'scheduler_events.json').write_text(json.dumps(events,ensure_ascii=False,indent=2)+'\n')
            print(json.dumps(event,ensure_ascii=False),flush=True)
    def worker(gpu):
        while True:
            try:case=pending.get_nowait()
            except queue.Empty:return
            out=ROUND/case['id'];began=time.time()
            try:
                # Do not reuse a GPU/port until our preceding native instance
                # has closed its server during normal post_quit cleanup.
                for _ in range(30):
                    try:
                        with socket.create_connection(('127.0.0.1',19680+gpu),timeout=.2):pass
                    except OSError:break
                    time.sleep(1.)
                duration=300 if case.get('warmup_category') else 180
                command=['env','FEMTO_WORKSPACE='+str(ROOT),'/tmp/kitchen-nav-tools/bin/python',str(SOURCE/'depth_method/scripts/launch_femto_full36.py'),
                    '--output',str(out),'--cases',str(PRE/'setup_manifest.json'),'--case-id',case['id'],
                    '--gpu',str(gpu),'--speed','.6','--scope','navigation','--duration',str(duration),'--detector']
                record({'case':case['id'],'gpu':gpu,'event':'launch','time':time.time()})
                launch=subprocess.run(['ssh','-o','BatchMode=yes','fyp',shlex.join(command)],capture_output=True,text=True,timeout=240)
                (out/'scheduler_launch_receipt.json').write_text(json.dumps({'returncode':launch.returncode,'stdout':launch.stdout,'stderr':launch.stderr},indent=2))
                while True:
                    result=read(out/'result.json');failure=read(out/'failure.json')
                    if result or failure:
                        record({'case':case['id'],'gpu':gpu,'event':'completed' if result else 'infrastructure_failure',
                            'outcome':result['outcome'] if result else failure,'wall_s':time.time()-began,'time':time.time()});break
                    if time.time()-began>7200:raise TimeoutError('Native task exceeded 7200 s wall watchdog')
                    time.sleep(3.)
            except Exception as e:
                record({'case':case['id'],'gpu':gpu,'event':'scheduler_error','error':repr(e),'time':time.time()})
                # Leave the native process and its evidence available to the
                # operator; do not silently retry policy failures.
                return
            finally:pending.task_done()
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(worker,[0,1,3,4,5,6]))
    completed=sum((ROUND/c['id']/'result.json').exists() for c in manifest['cases'])
    (ROUND/'scheduler_completion.json').write_text(json.dumps({'completed':completed,'expected':36,'remaining_unlaunched':pending.qsize(),'events':len(events)},indent=2))
    if completed==36:(ROUND/'STOP_SEMANTICS').touch()
    print(json.dumps({'completed':completed,'expected':36}),flush=True)


if __name__=='__main__':main()
