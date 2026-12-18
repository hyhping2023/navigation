"""Archive completed repair candidates after their full safety audit finishes."""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--round',type=Path,action='append',required=True)
    args=parser.parse_args()
    scripts=Path(__file__).resolve().parent
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    def worker(folder):
        folder=folder.resolve();began=time.monotonic()
        while not (folder/'completion_receipt.json').exists():
            if time.monotonic()-began>14400:raise TimeoutError(str(folder))
            time.sleep(5)
        commands=[
            [sys.executable,str(scripts/'validate_nav3d_experiment.py'),'--round',str(folder),'--historical-frozen-only'],
            [sys.executable,str(scripts/'build_nav3d_report.py'),'--round',str(folder)],
            ['node',str(scripts/'validate_nav3d_report_browser.js'),str(folder/'report')]]
        for index,command in enumerate(commands):
            if index==1 and (folder/'report/Femto_Nav3D_Report.html').exists():continue
            with (folder/f'repair_processing_step_{index}.log').open('w') as log:
                result=subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT)
            if result.returncode:
                record=dict(round=str(folder),passed=False,failed_command=command,returncode=result.returncode)
                (folder/'repair_processing_receipt.json').write_text(json.dumps(record,indent=2)+'\n')
                print(json.dumps(record),flush=True);return record
        record=dict(round=str(folder),passed=True,scope='provenance_video_and_browser_checks_not_navigation_acceptance')
        (folder/'repair_processing_receipt.json').write_text(json.dumps(record,indent=2)+'\n')
        print(json.dumps(record),flush=True);return record
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:results=list(pool.map(worker,args.round))
    if any(not r['passed'] for r in results):raise SystemExit(1)


if __name__=='__main__':main()
