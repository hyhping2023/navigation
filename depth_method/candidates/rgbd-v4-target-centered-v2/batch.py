"""Preregistered speed regression using an explicit frozen development entry.

Two independent simulation/semantic GPU pairs; no retries, teleports between
task legs, source patches, changed map conditions or engineering-gate waiver.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def write(path,value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--mode',choices=['prepare','native'],required=True)
    args=parser.parse_args();out=args.output.resolve();root=Path(__file__).resolve().parents[3]
    plan=json.loads((out/'experiment_plan.json').read_text())
    python=root/'our_method/.venv/bin/python';entry=Path(__file__).resolve().with_name('run.py')
    sys.path.insert(0,str(entry.parent))
    import run as final
    import current_scene_evaluation as current
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    if args.mode=='prepare':
        cases=[]
        for name in plan['cases']:
            folder=out/'runs'/name
            result=final.prepare(folder,name);cases.append(result)
            write(out/'preparation_progress.json',dict(prepared=cases,expected=len(plan['cases']),navigation_runs=0))
        write(out/'preparation_receipt.json',dict(passed=True,cases=cases,expected=len(plan['cases']),
            canonical_entry=str(entry),frozen_source_files_per_case=len(final.verify()[1]),model_calls=0,navigation_runs=0))
        return
    from navigation_budget_contract import verify_plan_budget
    budget_receipts=[]
    for name in plan['cases']:
        folder=out/'runs'/name
        local_plan=dict(plan,cases=[name],native_seconds_limit=json.loads((folder/'experiment.json').read_text())['native_seconds_limit'])
        receipt=verify_plan_budget(local_plan,json.loads((folder/'experiment.json').read_text()),
            json.loads((folder/'setup_manifest.json').read_text())['cases'],final.verify()[0])
        budget_receipts.append(dict(case=name,**receipt))
    write(out/'budget_preflight.json',dict(passed=True,cases=budget_receipts,model_calls=0,motion_started=False))
    gate=out/plan.get('engineering_gate_path','engineering/engineering_gate.json')
    record=json.loads(gate.read_text())
    if record.get('synchronous_checks_passed') is not True or record.get('scope')!='synchronous_single_control_loop':
        write(out/'execution_status.json',dict(status='blocked_by_synchronous_navigation_checks',
            cases=plan['cases'],navigation_runs=0,semantic_model_calls=0,
            failed_checks=[f['name'] for f in record.get('blocking_failures',[])],waiver_applied=False))
        raise RuntimeError('Strict engineering gate failed; no native execution or model started')
    # These are functional runs. Existing GPU allocations are preserved; admit
    # only measured spare capacity, and do not use the results for latency claims.
    pairs=plan['gpu_pairs']
    gpu_rows=subprocess.check_output(['ssh','-o','BatchMode=yes','fyp',
        'nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits'],text=True)
    usage={int(r.split(',')[0]):[int(v.strip()) for v in r.split(',')[1:]] for r in gpu_rows.splitlines()}
    for pair in pairs:
        assert pair['native']!=pair['semantic'] and 2 not in pair.values()
        for role,minimum in [('native',8192),('semantic',12288)]:
            gpu=pair[role];used,total,utilization=usage[gpu]
            if total-used<minimum or utilization>20:raise RuntimeError('Insufficient available GPU capacity: '+str(gpu))
    write(out/'gpu_allocation.json',dict(pairs=pairs,initial_usage=usage,
        unrelated_processes_stopped=False,shared_device_functional_run=True,latency_comparison_valid=False))
    results=[]
    def worker(names,native_gpu,semantic_gpu):
        rows=[]
        for name in names:
            if (out/'STOP_QUEUE').exists():break
            folder=out/'runs'/name
            command=[str(python),str(entry),'--mode','native','--output',str(folder),
                '--gate-receipt',str(gate),'--gpu',str(native_gpu),'--semantic-gpu',str(semantic_gpu)]
            write(out/(name+'_launch.json'),dict(command=command,native_gpu=native_gpu,
                semantic_gpu=semantic_gpu,attempt=1,automatic_retry=False))
            with (out/(name+'_execution.log')).open('w') as log:
                proc=subprocess.Popen(command,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                write(out/(name+'_process.json'),dict(pid=proc.pid,command=command,started_wall_s=time.time()))
                code=proc.wait()
            result=folder/'native'/name/'result.json'
            row=dict(case=name,returncode=code,result_available=result.exists(),automatic_retry=False)
            rows.append(row);write(out/(name+'_execution_receipt.json'),row)
            if code or not result.exists():
                (out/'STOP_QUEUE').touch()
                break
        return rows
    write(out/'execution_status.json',dict(status='running',cases=plan['cases'],automatic_retry=False))
    with ThreadPoolExecutor(max_workers=len(pairs)) as pool:
        futures=[pool.submit(worker,plan['cases'][i::len(pairs)],pair['native'],pair['semantic']) for i,pair in enumerate(pairs)]
        for future in futures:results+=future.result()
    write(out/'execution_status.json',dict(status='finished',cases=results,
        completed_results=sum(r['result_available'] for r in results),automatic_retry=False))


if __name__=='__main__':main()
