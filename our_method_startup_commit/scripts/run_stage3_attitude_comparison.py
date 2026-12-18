"""Final warmed-model attitude-control comparison on unchanged native stage-3 forks."""
import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import signal
import time
import traceback
import subprocess
import sys
import numpy as np
from rgbnav.evaluation import sha256
from rgbnav.stage3_comparison_runtime import write

ROOT=Path(__file__).resolve().parents[1]


def prepare(folder,parent):
    from scripts.run_stage3_fast_comparison import prepare as prepare_parent_forks
    prepare_parent_forks(folder,parent)
    manifest=json.loads((folder/'manifest.json').read_text())
    for i,case in enumerate(manifest['cases']):
        source=parent/f'eval_{i}'/'approach'
        packet=json.loads((source/'observations.jsonl').read_text().splitlines()[-1])
        rgb=source/packet['rgb'];destination=folder/f'eval_{i}/common_entry_rgb.png'
        shutil.copy2(rgb,destination)
        write(folder/f'eval_{i}/warmup_source.json',dict(source=str(rgb),sha256=sha256(destination),future_frame_used=False))
    manifest['stage3_protocol'].update(
        focus='Attitude-control ablation at the original R16 stopping position, with identical original perception and uniformly prewarmed models.',
        goal='Keep original R16 reserved position and arrival rules; new trackers follow a checked pure-turn trajectory toward the locked C1 facade heading. Original bounded visual correction remains inherited.',
        positional_route_search=False,original_reserved_position_preserved=True,
        paired_path='Both new modes use the same committed in-place turning reference; no new translational trajectory is requested.',
        model_warmup='Two detector/target-depth/semantic passes on the already available common entry RGB, discarded before all three variants; no future observations.',
        warmup_excluded_from_steady_state_latency=True,
        additional_engineering_parent=str(ROOT/'outputs/stage3_fast_controller_comparison_20261026_v1'),
        no_claim_of_closest_position_optimization=True)
    manifest['purpose']='stage3_attitude_control_warm_model_comparison'
    write(folder/'manifest.json',manifest);write(folder/'protocol.json',manifest['stage3_protocol'])
    source=ROOT/'tests/test_stage3_attitude.py'
    dest=folder/'source_snapshot/our_method/tests/test_stage3_attitude.py'
    shutil.copy2(source,dest)
    frozen=json.loads((folder/'frozen_sources.json').read_text());frozen[str(source)]=sha256(source)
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
                services.append(start(f'service_{i}',[sys.executable,str(ROOT/'scripts/serve_stage3_attitude_comparison.py'),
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
                    '/tmp/kitchen-nav-tools/bin/python',str(ROOT/'scripts/run_stage3_fast_comparison_kit.py'),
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
    p.add_argument('--parent',type=Path,required=True);p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--execute-only',action='store_true');args=p.parse_args();folder=args.output.resolve()
    if args.execute_only:execute(folder)
    else:
        prepare(folder,args.parent.resolve())
        if not args.prepare_only:
            cmd=[sys.executable,str(Path(__file__).resolve()),'--output',str(folder),'--parent',str(args.parent.resolve()),'--execute-only']
            with (folder/'supervisor.log').open('w') as log:
                child=subprocess.Popen(cmd,cwd=ROOT,env=dict(os.environ,PYTHONPATH=str(ROOT)+':'+str(ROOT.parent/'wam_nav')),
                    stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            write(folder/'supervisor_launch.json',dict(pid=child.pid,command=cmd));print(json.dumps(dict(pid=child.pid,folder=str(folder))))
