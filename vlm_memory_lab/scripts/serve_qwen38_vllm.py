"""Start the requested TP2 service on physical GPUs 0/1, recording exact ownership."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import socket
import subprocess

LAB=Path(__file__).resolve().parents[1]
ROOT=LAB.parent
OUT=LAB/"runs/qwen38_27b_deployment_20261115_v1"
PREFIX=Path("/home/data/huangyehua/miniconda3/envs/vllm")
GPUS=["GPU-1cd43954-ea65-e5db-2702-6b686d59f674","GPU-90b442c6-1661-0464-dfd1-c834f1a65971"]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt",type=int,default=1)
    options=parser.parse_args()
    if options.attempt<1:raise ValueError("attempt must be positive")
    suffix="" if options.attempt==1 else f"_attempt{options.attempt}"
    record=OUT/f"service{suffix}.json"
    if record.exists():raise RuntimeError("Do not overwrite service ownership")
    inventory=json.loads((OUT/"model_inventory.json").read_text())
    integrity=json.loads((OUT/"model_integrity.json").read_text())
    if not inventory["all_headers_and_sizes_valid"]:raise RuntimeError("Invalid model shard size/header")
    bad_weights=[r for r in integrity["files"] if r["name"].endswith(".safetensors") and not r["passed"]]
    if bad_weights:raise RuntimeError("Weight CRC mismatch")
    gpu_before=subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,memory.used","--format=csv,noheader,nounits"],text=True)
    for line in gpu_before.splitlines():
        _,uuid,used=[v.strip() for v in line.split(",")]
        if uuid in GPUS and int(used)>1024:raise RuntimeError("Requested GPU is occupied")
    with socket.socket() as s:s.bind(("127.0.0.1",18527))
    args=[str(PREFIX/"bin/python"),"-m","vllm.entrypoints.openai.api_server",
        "--model",str(ROOT/"Qwen3.8-27B-FP8"),"--served-model-name","qwen3.8-27b-fp8",
        "--host","127.0.0.1","--port","18527","--tensor-parallel-size","2",
        "--max-model-len","8192","--max-num-seqs","2","--max-num-batched-tokens","2048",
        "--gpu-memory-utilization","0.90","--enforce-eager","--disable-custom-all-reduce",
        "--limit-mm-per-prompt",'{"image":1,"video":0}',
        "--mm-processor-kwargs",'{"min_pixels":65536,"max_pixels":1048576}',
        "--reasoning-parser","qwen3","--generation-config","vllm","--seed","20261115"]
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=",".join(GPUS),CUDA_DEVICE_ORDER="PCI_BUS_ID",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",OMP_NUM_THREADS="8",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",VLLM_NO_USAGE_STATS="1",PYTHONUNBUFFERED="1")
    env["PATH"]=str(PREFIX/"bin")+os.pathsep+env.get("PATH","")
    with (OUT/f"server{suffix}.log").open("xb") as log:
        process=subprocess.Popen(args,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    data={"created_utc":datetime.now(timezone.utc).isoformat(),"status":"starting","pid":process.pid,
          "attempt":options.attempt,"log":str(OUT/f"server{suffix}.log"),
          "process_group":process.pid,"args":args,"environment_overrides":{k:env[k] for k in ["CUDA_VISIBLE_DEVICES","CUDA_DEVICE_ORDER","VLLM_WORKER_MULTIPROC_METHOD","OMP_NUM_THREADS","HF_HUB_OFFLINE","TRANSFORMERS_OFFLINE","PATH"]},
          "gpu_before":gpu_before.splitlines(),"api_base_url":"http://127.0.0.1:18527/v1",
          "ownership":"Started for explicit user request; leave serving after comparison unless startup fails.",
          "generation_policy":"Each experiment disables thinking and uses temperature=0; service itself supports per-request control."}
    record.write_text(json.dumps(data,indent=2)+"\n");print(json.dumps(data,indent=2))


if __name__=="__main__":main()
