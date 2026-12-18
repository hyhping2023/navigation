"""Reassign only never-started cases to released GPU pairs, without retries."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import time


def write(path,value):
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output.resolve();candidate=Path(__file__).resolve().parent;root=candidate.parents[2]
    assert not (out/'runs/kitchen20_03/native').exists() and not (out/'runs/kitchen20_12/native').exists()
    # The original coordinator checks this before each subsequent case. The
    # already-running 01 continues to its own terminal condition.
    (out/'STOP_QUEUE').touch()
    write(out/'scheduler_reallocation.json',dict(reason='reuse_pair_released_after_02_and_09',
        never_started_cases=['kitchen20_03','kitchen20_12'],assignments={'kitchen20_03':[0,1],'kitchen20_12':[4,6]},
        original_01_not_interrupted=True,automatic_retry=False,source_or_case_changes=False))
    def worker(name,predecessor,gpu,semantic):
        receipt=out/(predecessor+'_execution_receipt.json')
        while not receipt.exists():time.sleep(2)
        original=json.loads(receipt.read_text());assert original['returncode']==0 and original['result_available']
        cleanup=json.loads((out/'runs'/predecessor/'native/owned_process_cleanup.json').read_text())
        assert all(r['confirmed_quiescent'] for r in cleanup)
        usage=subprocess.check_output(['ssh','-o','BatchMode=yes','fyp',
            'nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits'],text=True)
        memory={int(r.split(',')[0]):int(r.split(',')[1]) for r in usage.splitlines()}
        assert all(memory[i]<=1024 for i in [gpu,semantic]),'Released pair became busy; do not stop unrelated tasks'
        folder=out/'runs'/name;assert not (folder/'native').exists()
        command=[str(root/'our_method/.venv/bin/python'),str(candidate/'run.py'),'--mode','native',
            '--output',str(folder),'--gate-receipt',str(out/'engineering/engineering_gate.json'),
            '--gpu',str(gpu),'--semantic-gpu',str(semantic)]
        write(out/(name+'_launch.json'),dict(command=command,native_gpu=gpu,semantic_gpu=semantic,attempt=1,automatic_retry=False))
        with (out/(name+'_execution.log')).open('w') as log:
            proc=subprocess.Popen(command,cwd=root,env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',
                OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            write(out/(name+'_process.json'),dict(pid=proc.pid,command=command,started_wall_s=time.time()))
            code=proc.wait()
        result=dict(case=name,returncode=code,result_available=(folder/'native'/name/'result.json').exists(),automatic_retry=False)
        write(out/(name+'_execution_receipt.json'),result);print(json.dumps(result),flush=True)
        return result
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs=[pool.submit(worker,'kitchen20_03','kitchen20_09',0,1),
              pool.submit(worker,'kitchen20_12','kitchen20_01',4,6)]
        for job in jobs:job.result()
    expected=json.loads((out/'experiment_plan.json').read_text())['cases']
    rows=[json.loads((out/(name+'_execution_receipt.json')).read_text()) for name in expected]
    # Preserve the original coordinator's three-case completion before the
    # combined completion replaces the live aggregate status.
    if (out/'execution_status.json').exists():
        write(out/'scheduler_original_completion.json',json.loads((out/'execution_status.json').read_text()))
    write(out/'execution_status.json',dict(status='finished',cases=rows,
        completed_results=sum(r['result_available'] for r in rows),automatic_retry=False,
        scheduler_reallocation='scheduler_reallocation.json'))


if __name__=='__main__':main()
