"""Start the preregistered native batch only after complete matching checks."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import time


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output.resolve();candidate=Path(__file__).resolve().parent
    root=candidate.parents[2];began=time.monotonic()
    required=['engineering/engineering_gate.json','preparation_receipt.json','offline_replay/summary.json','additional_replay/summary.json','thin_surface_replay/summary.json']
    while True:
        if all((out/p).exists() for p in required):
            gate=json.loads((out/required[0]).read_text())
            if not gate['all_checks_passed']:raise RuntimeError('Full engineering checks failed; native execution not started')
            replay=json.loads((out/required[2]).read_text())
            additional=json.loads((out/required[3]).read_text())
            thin=json.loads((out/required[4]).read_text())
            if len(replay['cases'])==5 and len(additional['cases'])==1 and len(thin['cases'])==1:
                if any(c['tracked']!=c['frames'] for c in replay['cases']+additional['cases']+thin['cases']):
                    raise RuntimeError('Archived frontend regression remains; native execution not started')
                break
        if time.monotonic()-began>900:raise TimeoutError('Check/preparation completion not available')
        time.sleep(2)
    source=out/'candidate_source';source.mkdir(exist_ok=False)
    for p in candidate.iterdir():
        if p.is_file():shutil.copy2(p,source/p.name)
    shutil.copytree(candidate/'tests',source/'tests')
    command=[str(root/'our_method/.venv/bin/python'),str(candidate/'batch.py'),'--mode','native','--output',str(out)]
    (out/'workflow_launch.json').write_text(json.dumps(dict(command=command,source_snapshot=str(source),
        full_engineering_checks_passed=True,archived_frontend_frames=sum(c['frames'] for c in replay['cases']+additional['cases']+thin['cases']),automatic_retry=False),indent=2)+'\n')
    print('Full checks and all archived observations passed; starting one registered native case.',flush=True)
    subprocess.run(command,cwd=root,env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'),check=True)


if __name__=='__main__':main()
