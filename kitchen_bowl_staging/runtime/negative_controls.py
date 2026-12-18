"""Run public stationary controls across the 19 task cards, retaining all attempts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from queue import Empty,Queue
import shutil
import subprocess
import sys
import threading

from reset_sweep import BENCH,atomic_json,snapshot
sys.path.insert(0,str(BENCH))
from tasks.cards import CARDS


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--gpus",nargs="+",type=int,required=True)
    args=parser.parse_args()
    if set(args.gpus)-{0,1,3,4,5,6} or len(set(args.gpus))!=len(args.gpus):
        parser.error("expected distinct eligible cards")
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    project=snapshot(out/"snapshot",BENCH/"robot/home.json")
    (project/"calibration").mkdir()
    fragment=project/"calibration/fixtures.json"
    shutil.copy2(BENCH/"calibration/fixtures.json",fragment)
    hashes=out/"snapshot/sha256.json"
    inputs=json.loads(hashes.read_text())
    inputs["calibration/fixtures.json"]=hashlib.sha256(fragment.read_bytes()).hexdigest()
    atomic_json(hashes,inputs)
    # Snapshot path may contain spaces. A public policy always consumes the same stdin contract.
    import shlex
    policy=shlex.join(["python",str(project/"runtime/hold_policy.py")])
    cases=Queue()
    for task in CARDS:
        for index in (0,1): cases.put((task,index))
    guard=threading.Lock()
    state=dict(kind="stationary_development_controls",started_utc=datetime.now(timezone.utc).isoformat(),
               planned=cases.qsize(),running={},cases={},state="running")
    status=out/"results.json"
    atomic_json(status,state)
    def worker(gpu):
        while True:
            try: task,index=cases.get_nowait()
            except Empty: return
            name=f"{task}-dev-{index:02}"
            row=dict(gpu=gpu,attempts=[])
            with guard:
                state["running"][gpu]=name
                atomic_json(status,state)
            for trial in range(1,4):
                folder=out/f"{name}-a{trial}"
                folder.mkdir()
                cmd=["bash",str(BENCH/"runtime/on_gpu.sh"),str(gpu),str(project/"runtime/episode.py"),
                     "--task",task,"--index",str(index),"--output",str(folder),"--steps","72",
                     "--rgbd","--evidence","--calibration",str(fragment),"--policy",policy]
                env=dict(os.environ,BENCH_GPU_WAIT_S="300")
                with (folder/"worker.log").open("w") as log:
                    try:
                        code=subprocess.run(cmd,env=env,cwd=BENCH,stdout=log,stderr=subprocess.STDOUT,
                                            timeout=600).returncode
                    except subprocess.TimeoutExpired: code=124
                row["attempts"].append(dict(directory=folder.name,exit_code=code))
                receipt=folder/"receipt.json"
                if receipt.exists():
                    r=json.loads(receipt.read_text())
                    row.update(physical_id=r["physical_id"],score=r["score"],steps=r["steps_completed"])
                    break
                if code!=2: break
            with guard:
                state["cases"][name]=row
                state["running"].pop(gpu,None)
                atomic_json(status,state)
    try:
        with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
            list(pool.map(worker,args.gpus))
        state["state"]="finished"
        state["scored_valid_negatives"]=sum(c.get("score",{}).get("valid",False) and not c["score"]["success"] for c in state["cases"].values())
        state["unexpected_successes"]=[n for n,c in state["cases"].items() if c.get("score",{}).get("success")]
        state["unscorable"]=[n for n,c in state["cases"].items() if "score" in c and not c["score"]["valid"]]
        state["missing_receipts"]=[n for n,c in state["cases"].items() if "score" not in c]
    finally:
        atomic_json(status,state)


if __name__=="__main__":
    main()
