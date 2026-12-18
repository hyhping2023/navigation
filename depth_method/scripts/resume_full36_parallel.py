"""Attach to ongoing native instances and fill a second port slot per GPU."""
import concurrent.futures
import json
import os
from pathlib import Path
import queue
import shlex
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
    manifest=read(PRE/'setup_manifest.json');order=read(ROUND/'execution_order.json');setups={c['id']:c for c in manifest['cases']}
    pending=queue.Queue();active={};finished=[];errors=[];lock=threading.Lock()
    for name in order:
        out=ROUND/name
        if (out/'result.json').exists():finished.append(name);continue
        if (out/'failure.json').exists():errors.append(name);continue
        cfg=read(out/'run_config.json');launch=read(out/'launch.json')
        if cfg and launch:active[(launch['gpu'],cfg.get('port_offset',0))]=name
        elif out.exists():raise RuntimeError('Incomplete launch needs review: '+name)
        else:pending.put(name)
    events=[]
    def record(event):
        with lock:
            events.append(event);(ROUND/'scheduler_events_v2.json').write_text(json.dumps(events,ensure_ascii=False,indent=2)+'\n')
            print(json.dumps(event,ensure_ascii=False),flush=True)
    def monitor(name,gpu,offset,began):
        out=ROUND/name
        while True:
            result=read(out/'result.json');failure=read(out/'failure.json')
            if result or failure:
                record({'case':name,'gpu':gpu,'offset':offset,'event':'completed'if result else'infrastructure_failure',
                    'outcome':result['outcome']if result else failure,'monitor_wall_s':time.time()-began,'time':time.time()})
                return bool(result)
            if time.time()-began>7200:raise TimeoutError('Wall watchdog: '+name)
            time.sleep(3.)
    def worker(slot):
        gpu,offset=slot
        if slot in active:
            name=active[slot];record({'case':name,'gpu':gpu,'offset':offset,'event':'attached_without_native_interruption','time':time.time()})
            if not monitor(name,gpu,offset,time.time()):return
        while True:
            try:name=pending.get_nowait()
            except queue.Empty:return
            try:
                # Let the preceding native post_quit release its Vulkan/port.
                time.sleep(2.)
                case=setups[name];out=ROUND/name;began=time.time();duration=300 if case.get('warmup_category')else 180
                record({'case':name,'gpu':gpu,'offset':offset,'event':'launch','time':time.time()})
                command=['env','FEMTO_WORKSPACE='+str(ROOT),'/tmp/kitchen-nav-tools/bin/python',str(SOURCE/'depth_method/scripts/launch_femto_full36_multi.py'),
                    '--output',str(out),'--cases',str(PRE/'setup_manifest.json'),'--case-id',name,'--gpu',str(gpu),'--port-offset',str(offset),
                    '--speed','.6','--scope','navigation','--duration',str(duration),'--detector']
                launch=subprocess.run(['ssh','-o','BatchMode=yes','fyp',shlex.join(command)],capture_output=True,text=True,timeout=240)
                (out/'scheduler_launch_receipt_v2.json').write_text(json.dumps({'returncode':launch.returncode,'stdout':launch.stdout,'stderr':launch.stderr},indent=2))
                if not monitor(name,gpu,offset,began):return
            except Exception as e:
                record({'case':name,'gpu':gpu,'offset':offset,'event':'scheduler_error','error':repr(e),'time':time.time()});return
            finally:pending.task_done()
    slots=[(gpu,offset)for gpu in [0,1,3,4,5,6]for offset in [0,20]]
    with concurrent.futures.ThreadPoolExecutor(max_workers=12)as pool:list(pool.map(worker,slots))
    completed=sum((ROUND/c['id']/'result.json').exists()for c in manifest['cases'])
    (ROUND/'scheduler_completion_v2.json').write_text(json.dumps({'completed':completed,'expected':36,'unlaunched':pending.qsize(),'infrastructure_failures_present':errors},indent=2)+'\n')
    if completed==36:(ROUND/'STOP_SEMANTICS').touch()
    print(json.dumps({'completed':completed,'expected':36}),flush=True)


if __name__=='__main__':main()
