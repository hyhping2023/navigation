"""Continue the same batch without restarting clients or the semantic worker."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import time

ROOT=Path(__file__).resolve().parents[3]


def read(p):return json.loads(p.read_text())
def write(p,x):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n');t.replace(p)


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--previous-controller',type=int,required=True);a=p.parse_args();out=a.output.resolve()
    command=Path(f'/proc/{a.previous_controller}/cmdline').read_bytes().replace(b'\0',b' ').decode()
    assert 'isaaclab3_sim62/batch.py --output' in command
    os.kill(a.previous_controller,signal.SIGSTOP)
    state=read(out/'batch_status.json');write(out/'serialized_controller_before.json',state)
    os.kill(a.previous_controller,signal.SIGTERM);os.kill(a.previous_controller,signal.SIGCONT)
    running={row['case']:row for row in state['attempts'] if row['status']!='starting'}
    processes={};logs=[];names=[x['case'] for x in read(out/'experiment_plan.json')['cases']]
    slots=[(g,s) for s in range(2) for g in [0,1,3,4,5,6]]
    state['controller_transition']=dict(previous_pid=a.previous_controller,pid=os.getpid(),
        unchanged_existing_clients=list(running),reason='Overlap all remaining initialized headless physics jobs; avoid serial cold renderer startup')
    state['peak_active_native_clients']=len(running)
    for i,name in enumerate(names):
        if name in running:continue
        folder=out/'runs'/name;gpu,slot=slots[i];job=read(folder/'run_config.json');job['gpu']=gpu;write(folder/'run_config.json',job)
        internal='/workspace/navigation/'+str(folder.relative_to(ROOT))
        cmd=['/home/ubuntu/envs/isaaclab3-sim6.2/bin/python','/workspace/navigation/depth_method/compat/isaaclab3_sim62/entry.py',
            '--output',internal,'--device','cuda:0','--kit_args='+f'--/renderer/activeGpu={gpu} --/renderer/multiGpu/enabled=false --/plugins/carb.tasking.plugin/threadCount=6 --/plugins/omni.tbb.globalcontrol/maxThreadCount=6 --/app/settings/persistent=false']
        shell='source /home/ubuntu/isaaclab3-sim62.env\nexec '+shlex.join(cmd)
        log=(folder/'isaac.log').open('w');logs.append(log)
        proc=subprocess.Popen(['docker','exec','--user','ubuntu','-e',f'CUDA_VISIBLE_DEVICES={gpu}',
            '-e','OMP_NUM_THREADS=1','-e','OPENBLAS_NUM_THREADS=1','-e','MKL_NUM_THREADS=1',
            '-e','PYTHONDONTWRITEBYTECODE=1','team-gpu7','bash','-c',shell],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        processes[name]=proc;row=next(r for r in state['attempts'] if r['case']==name)
        row.update(pid=proc.pid,status='running',launched_utc=datetime.now(timezone.utc).isoformat())
        write(out/'batch_status.json',state)
        time.sleep(1)
    state['peak_active_native_clients']=12;write(out/'batch_status.json',state)
    while True:
        active=0
        for row in state['attempts']:
            folder=out/'runs'/row['case']
            result=read(folder/'result.json') if (folder/'result.json').exists() else None
            failure=read(folder/'failure.json') if (folder/'failure.json').exists() else None
            if result is not None:row.update(status='complete',outcome=result['outcome'],frames=result['frames'],wall_s=result['wall_seconds'])
            elif failure is not None:row.update(status='infrastructure_failure',failure=failure)
            elif row['case'] in processes and processes[row['case']].poll() is not None:row.update(status='infrastructure_failure',returncode=processes[row['case']].returncode)
            else:active+=1
        comparison=list((out/'comparison_closed_loop').glob('*/kitchen20_03/run_config.json'))
        comparison_active=sum(not((f.parent/'result.json').exists() or (f.parent/'failure.json').exists()) for f in comparison)
        state['active_native_clients']=active;state['comparison_active']=comparison_active;write(out/'batch_status.json',state)
        if active==0 and comparison_active==0:break
        time.sleep(2)
    state['status']='complete' if all(r['status']=='complete' for r in state['attempts']) else 'incomplete'
    state['finished_utc']=datetime.now(timezone.utc).isoformat();write(out/'batch_status.json',state)
    (out/'runs/STOP_SEMANTICS').touch()
    for proc in processes.values():proc.wait(timeout=60)
    for log in logs:log.close()
    print(json.dumps(dict(status=state['status'],attempts=state['attempts'])),flush=True)


if __name__=='__main__':main()
