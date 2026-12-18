"""Run remaining zero-frame cases through one RTX camera service per GPU."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import shlex
import subprocess
import time

ROOT=Path(__file__).resolve().parents[3]


def read(p):return json.loads(p.read_text())
def write(p,x):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n');tmp.replace(p)


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=a.output.resolve()
    state=read(out/'batch_status.json');state['status']='initializing_shared_renderers';state['configured_parallel_cases']=12
    state.pop('peak_active_native_clients',None);write(out/'batch_status.json',state)
    began=time.monotonic()
    while not all((out/'shared_renderers'/f'gpu{g}/ready.json').exists() for g in [0,5,6]):
        if time.monotonic()-began>900:raise TimeoutError('Shared renderer warmup >900 seconds')
        time.sleep(.5)
    processes={};logs=[]
    for i in range(5,13):
        name=f'kitchen20_{i:02d}';folder=out/'runs'/name
        assert not(folder/'result.json').exists() and not(folder/'failure.json').exists()
        gpu=[5,6,0][(i-5)%3]
        shared=out/'shared_renderers'/f'gpu{gpu}'
        shared_internal='/workspace/navigation/'+str(shared.relative_to(ROOT))
        job=read(folder/'run_config.json');job.update(gpu=gpu,shared_renderer=shared_internal,
            renderer_process_ownership='shared camera service; case owns only its PhysX scene and policy')
        write(folder/'run_config.json',job)
        internal='/workspace/navigation/'+str(folder.relative_to(ROOT))
        cmd=['/home/ubuntu/envs/isaaclab3-sim6.2/bin/python',
            '/workspace/navigation/depth_method/compat/isaaclab3_sim62/entry.py','--output',internal,
            '--device','cpu','--kit_args='+f'--/renderer/activeGpu={gpu} --/renderer/multiGpu/enabled=false --/plugins/carb.tasking.plugin/threadCount=8 --/plugins/omni.tbb.globalcontrol/maxThreadCount=8 --/app/settings/persistent=false']
        log=(folder/'isaac.log').open('w');logs.append(log)
        proc=subprocess.Popen(['docker','exec','--user','ubuntu','-e',f'CUDA_VISIBLE_DEVICES={gpu}',
            '-e','OMP_NUM_THREADS=1','-e','OPENBLAS_NUM_THREADS=1','-e','PYTHONDONTWRITEBYTECODE=1',
            'team-gpu7','bash','-c','source /home/ubuntu/isaaclab3-sim62.env\nexec '+shlex.join(cmd)],
            stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        processes[name]=proc
        row=next(r for r in state['attempts'] if r['case']==name)
        row.update(pid=proc.pid,gpu=gpu,status='running',infrastructure_restarts=1,
            prior_attempt_navigation_frames=0,shared_renderer=str(shared),
            latest_launch_utc=datetime.now(timezone.utc).isoformat())
        write(out/'batch_status.json',state)
        time.sleep(.5)
    state['status']='running';write(out/'batch_status.json',state)
    while True:
        active=0
        for row in state['attempts']:
            folder=out/'runs'/row['case']
            if (folder/'result.json').exists():
                result=read(folder/'result.json');row.update(status='complete',outcome=result['outcome'],frames=result['frames'],wall_s=result['wall_seconds'])
            elif (folder/'failure.json').exists():row.update(status='infrastructure_failure',failure=read(folder/'failure.json'))
            elif row['case'] in processes and processes[row['case']].poll() is not None:row.update(status='infrastructure_failure',returncode=processes[row['case']].returncode)
            else:active+=1
        comparison=list((out/'comparison_closed_loop').glob('*/kitchen20_03/run_config.json'))
        comparison_active=sum(not((f.parent/'result.json').exists() or (f.parent/'failure.json').exists()) for f in comparison)
        state['active_native_clients']=active;state['comparison_active']=comparison_active;write(out/'batch_status.json',state)
        if active==0 and comparison_active==0:break
        time.sleep(2)
    for g in [0,5,6]:(out/'shared_renderers'/f'gpu{g}/STOP').touch()
    (out/'runs/STOP_SEMANTICS').touch()
    state['status']='complete' if all(row['status']=='complete' for row in state['attempts']) else 'incomplete'
    state['finished_utc']=datetime.now(timezone.utc).isoformat();write(out/'batch_status.json',state)
    for proc in processes.values():proc.wait(timeout=60)
    for log in logs:log.close()
    print(json.dumps(dict(status=state['status'],attempts=state['attempts'])),flush=True)


if __name__=='__main__':main()
