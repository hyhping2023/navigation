"""Own the short-lived model worker and close it after the authorized probe."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2];LAB=ROOT/"vlm_memory_lab"


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--suffix",required=True)
    a=p.parse_args();runs=LAB/"runs";queue=runs/f"m4_vlm_pipeline_worker_{a.suffix}"
    env=os.environ.copy();env["CUDA_VISIBLE_DEVICES"]="GPU-1cd43954-ea65-e5db-2702-6b686d59f674"
    worker_log=open(Path(str(queue)+".log"),"x")
    worker=subprocess.Popen([str(LAB/"envs/vlm-validation/bin/python"),str(LAB/"scripts/vlm_probe_worker.py"),
        "--model-dir",str(LAB/"weights/InternVL3_5-4B-481f6e3-v3"),"--queue-dir",str(queue),
        "--maximum-lifetime-s","600"],env=env,stdout=worker_log,stderr=subprocess.STDOUT)
    outcome={"worker_pid_owned":worker.pid,"steps":[]}
    try:
        start=time.monotonic()
        while not (queue/"ready.json").exists():
            if worker.poll() is not None or time.monotonic()-start>60:raise RuntimeError("owned_worker_failed_to_become_ready")
            time.sleep(.1)
        candidate=runs/f"m4_target_candidates_{a.suffix}"
        commands=[("candidate",[sys.executable,str(LAB/"scripts/check_target_candidates.py"),"--runtime-dir",str(runs/"m4_vlm_segment_native_20261114_v1"),"--queue-dir",str(queue),"--output-dir",str(candidate)]),
            ("native",[sys.executable,str(LAB/"scripts/check_vlm_segment_runtime.py"),"--asset-manifest",str(runs/"m0_classroom_20261114_v2/asset_manifest.json"),
                "--output-dir",str(runs/f"m4_vlm_segment_native_{a.suffix}"),"--solver-type","PGS","--setup-pose-json",str(LAB/"configs/nearfield_table_b_probe_v1.json"),
                "--queue-dir",str(queue),"--target-report",str(runs/"m4_target_surface_20261114_v1/target_surface.json"),
                "--kit_args","--/renderer/activeGpu=1 --/renderer/multiGpu/enabled=false --/renderer/multiGpu/maxGpuCount=1"]) ]
        sim_env=os.environ.copy();sim_env["CUDA_VISIBLE_DEVICES"]="GPU-90b442c6-1661-0464-dfd1-c834f1a65971"
        for label,command in commands:
            output_dir=candidate if label=="candidate" else runs/f"m4_vlm_segment_native_{a.suffix}"
            with open(Path(str(output_dir)+".log"),"x") as log:
                result=subprocess.run(command,env=sim_env,stdout=log,stderr=subprocess.STDOUT,timeout=300)
            outcome["steps"].append({"label":label,"command":command,"exit_code":result.returncode})
            print(json.dumps(outcome["steps"][-1]),flush=True)
            if result.returncode:break
    finally:
        if queue.exists():(queue/"shutdown").write_text("owned probe complete\n")
        try:worker.wait(timeout=20)
        except subprocess.TimeoutExpired:
            worker.terminate();worker.wait(timeout=10)
        worker_log.close()
        (runs/f"m4_vlm_pipeline_{a.suffix}.json").write_text(json.dumps(outcome,indent=2)+"\n")
    return 0 if len(outcome["steps"])==2 and all(s["exit_code"]==0 for s in outcome["steps"]) else 2


if __name__=="__main__":raise SystemExit(main())
