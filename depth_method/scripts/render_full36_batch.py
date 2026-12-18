"""Render completed native tasks concurrently while the remaining tasks run."""
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
ROUND=ROOT/'depth_method/outputs/femto_full36_native_20261029_v1'
REPORT=ROOT/'depth_method/outputs/femto_full36_review_20261029_v1'


def main():
    REPORT.mkdir(exist_ok=False);(REPORT/'media').mkdir()
    manifest=json.loads((ROOT/'depth_method/outputs/femto_full36_20261029_preflight_v1/setup_manifest.json').read_text())
    cases=[c['id']for c in manifest['cases']];submitted=set();finished=set();pending={}
    with concurrent.futures.ThreadPoolExecutor(max_workers=2)as pool:
        while len(finished)<len(cases):
            for case in cases:
                if case in submitted or not (ROUND/case/'result.json').exists():continue
                out=REPORT/'media'/case;log=REPORT/(case+'_render.log')
                def job(case=case,out=out,log=log):
                    with log.open('w')as f:
                        return subprocess.run([sys.executable,str(ROOT/'depth_method/scripts/render_full36_case.py'),'--case',str(ROUND/case),'--output',str(out)],stdout=f,stderr=subprocess.STDOUT,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')).returncode
                pending[pool.submit(job)]=case;submitted.add(case)
            for future,case in list(pending.items()):
                if future.done():
                    rc=future.result();finished.add(case);del pending[future]
                    print(json.dumps({'case':case,'render_returncode':rc,'finished':len(finished)}),flush=True)
            time.sleep(3.)
    (REPORT/'render_batch_receipt.json').write_text(json.dumps({'submitted':len(submitted),'finished':len(finished),'complete_videos':sum((REPORT/'media'/c/'complete.json').exists()for c in cases)},indent=2))


if __name__=='__main__':main()
