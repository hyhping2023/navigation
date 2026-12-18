"""Local file-based inference worker; never imports a simulator or wheel driver."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import traceback

from PIL import Image
import torch
from transformers import AutoModel,AutoTokenizer
from check_vlm import tensor


def atomic(path,value):
    temporary=path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n")
    temporary.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir",type=Path,required=True)
    p.add_argument("--queue-dir",type=Path,required=True)
    p.add_argument("--maximum-lifetime-s",type=float,default=1800)
    a=p.parse_args();a.queue_dir.mkdir(parents=True,exist_ok=False)
    recovery=json.loads((a.model_dir/"recovery_receipt.json").read_text())
    if recovery["status"]!="recovered":raise ValueError("model_not_verified")
    if torch.cuda.mem_get_info()[0]<16*1024**3:raise RuntimeError("insufficient_free_GPU_memory")
    start=time.perf_counter()
    tok=AutoTokenizer.from_pretrained(str(a.model_dir),trust_remote_code=True,local_files_only=True)
    model=AutoModel.from_pretrained(str(a.model_dir),trust_remote_code=True,local_files_only=True,
        torch_dtype=torch.bfloat16,use_flash_attn=False,low_cpu_mem_usage=True).eval().to("cuda:0")
    shutil.copy2(__file__,a.queue_dir/Path(__file__).name)
    atomic(a.queue_dir/"ready.json",{"created_utc":datetime.now(timezone.utc).isoformat(),"pid":os.getpid(),
        "model_revision":recovery["revision"],"cuda_visible_devices":os.environ.get("CUDA_VISIBLE_DEVICES"),
        "load_seconds":time.perf_counter()-start,"no_motor_interface":True})
    done=set()
    while time.perf_counter()-start<a.maximum_lifetime_s:
        if (a.queue_dir/"shutdown").exists():break
        for path in sorted(a.queue_dir.glob("request_*.json")):
            if path.name in done:continue
            done.add(path.name);request=json.loads(path.read_text());began=time.perf_counter()
            output={"request_id":request["request_id"],"request_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"actions_executed":0}
            try:
                images=[Image.open(p).convert("RGB") for p in request["image_paths"]]
                pixels=torch.stack([tensor(im) for im in images]).to("cuda:0",dtype=torch.bfloat16)
                with torch.inference_mode():
                    output["raw_response"]=model.chat(tok,pixels,request["prompt"],
                        {"max_new_tokens":320,"do_sample":False},num_patches_list=[1]*len(images))
                torch.cuda.synchronize();output["status"]="completed"
            except Exception:output.update(status="error",error=traceback.format_exc())
            output["seconds"]=time.perf_counter()-began
            atomic(a.queue_dir/path.name.replace("request_","response_",1),output)
        time.sleep(.05)
    atomic(a.queue_dir/"stopped.json",{"processed_requests":len(done),"actions_executed":0})


if __name__=="__main__":main()
