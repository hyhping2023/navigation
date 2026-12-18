"""Wait for matching complete checks, then execute the single registered batch."""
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
    args=parser.parse_args();out=args.output.resolve();candidate=Path(__file__).resolve().parent
    root=candidate.parents[2];began=time.monotonic()
    while True:
        plan=json.loads((out/'experiment_plan.json').read_text())
        gate_path=out/plan.get('engineering_gate_path','engineering/engineering_gate.json')
        prepared=out/'preparation_receipt.json'
        if gate_path.exists():
            gate=json.loads(gate_path.read_text())
            if not gate['synchronous_checks_passed']:raise RuntimeError('Synchronous navigation checks failed; native not started')
            if prepared.exists():break
        if time.monotonic()-began>1200:raise TimeoutError('Preparation/full checks unavailable')
        time.sleep(2)
    plan=json.loads((out/'experiment_plan.json').read_text());assets=[]
    required=['our_method/third_party/sam3/sam3/assets/bpe_simple_vocab_16e6.txt.gz',
        'our_method/rgbnav/weights/sam3.1/sam3.1_multiplex.pt']
    for name in plan['cases']:
        for relative in required:
            asset=out/'runs'/name/'frozen_source'/relative
            if not asset.is_file() or asset.resolve()!=(root/relative).resolve():
                raise RuntimeError('Missing or replaced original model resource: '+str(asset))
            assets.append(dict(case=name,path=relative,resolved=str(asset.resolve())))
    (out/'model_assets_preflight.json').write_text(json.dumps(dict(passed=True,assets=assets,
        model_replaced=False,navigation_started=False),indent=2)+'\n')
    snapshot=out/'candidate_source';snapshot.mkdir(exist_ok=False);hashes={}
    for source in candidate.iterdir():
        if source.is_file():
            shutil.copy2(source,snapshot/source.name);hashes[source.name]=hashlib.sha256(source.read_bytes()).hexdigest()
    shutil.copytree(candidate/'tests',snapshot/'tests')
    (out/'candidate_auxiliary_sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
    command=[str(root/'our_method/.venv/bin/python'),str(candidate/'batch.py'),'--mode','native','--output',str(out)]
    print('Matching synchronous navigation checks passed; executing the registered native case once.',flush=True)
    subprocess.run(command,cwd=root,env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'),check=True)


if __name__=='__main__': main()
