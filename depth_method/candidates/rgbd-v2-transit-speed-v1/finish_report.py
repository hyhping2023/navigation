"""Finish the report after both recorded attempts and their audits terminate."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output.resolve();candidate=Path(__file__).resolve().parent;root=candidate.parents[2]
    plan=json.loads((out/'experiment_plan.json').read_text());began=time.monotonic()
    needed=[out/(name+'_execution_receipt.json') for name in plan['cases']]+[out/'audits/audit_summary.json']
    while not all(p.exists() for p in needed):
        if time.monotonic()-began>10800:raise TimeoutError('Native completion/audits unavailable; no scores fabricated')
        time.sleep(10)
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    python=str(root/'our_method/.venv/bin/python')
    snapshot=out/'report_source';snapshot.mkdir(exist_ok=False)
    hashes={}
    for name in ('summarize.py','report.py','audit.py','speed_metrics.py','finish_report.py','check_report.cjs'):
        source=candidate/name;shutil.copy2(source,snapshot/name);hashes[name]=hashlib.sha256(source.read_bytes()).hexdigest()
    (out/'report_source_sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
    for name in ('summarize.py','speed_metrics.py','report.py'):
        command=[python,str(candidate/name),'--output',str(out)]
        with (out/(name.removesuffix('.py')+'_build.log')).open('w') as log:
            subprocess.run(command,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        print(name+' completed',flush=True)
    subprocess.run(['node',str(candidate/'check_report.cjs'),str(out)],cwd=root,env=env,check=True)
    print('Native results, full audits, embedded report and browser checks complete',flush=True)


if __name__=='__main__':main()
