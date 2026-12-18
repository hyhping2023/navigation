"""Causally replay every completed task's leases while native tasks continue."""
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
PRE=ROOT/'depth_method/outputs/femto_full36_20261029_preflight_v1'
ROUND=ROOT/'depth_method/outputs/femto_full36_native_20261029_v1'


def main():
    output=PRE/'leases';output.mkdir(exist_ok=False)
    cases=[c['id']for c in json.loads((PRE/'setup_manifest.json').read_text())['cases']]
    submitted=set();finished=set();pending={}
    with concurrent.futures.ThreadPoolExecutor(max_workers=3)as pool:
        while len(finished)<len(cases):
            for case in cases:
                if case in submitted or not (ROUND/case/'result.json').exists():continue
                def job(case=case):
                    with (output/(case+'.log')).open('w')as log:
                        return subprocess.run([sys.executable,str(ROOT/'depth_method/scripts/replay_three_stage_leases.py'),
                            '--case',str(ROUND/case),'--output',str(output/(case+'.json'))],stdout=log,stderr=subprocess.STDOUT,
                            env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')).returncode
                pending[pool.submit(job)]=case;submitted.add(case)
            for future,case in list(pending.items()):
                if future.done():
                    rc=future.result();finished.add(case);del pending[future]
                    print(json.dumps({'case':case,'auditor_returncode':rc,'finished':len(finished)}),flush=True)
            time.sleep(3.)
    results=[]
    for case in cases:
        path=output/(case+'.json')
        if path.exists():results.append(json.loads(path.read_text()))
    (PRE/'lease_batch_receipt.json').write_text(json.dumps({'cases':len(results),'passed':all(r['passed']for r in results)and len(results)==36,
        'nonzero_commands':sum(sum(r['nonzero_commands_by_stage'].values())for r in results),
        'rejected_commands':sum(len(r['rejected_commands'])for r in results)},indent=2)+'\n')


if __name__=='__main__':main()
