"""Owned model-only InternVL worker with token capture and explicit truncation evidence."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

from PIL import Image
import torch
from transformers import AutoModel,AutoTokenizer
from check_vlm import tensor


def atomic(path,value):
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');temporary.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model-dir',type=Path,required=True)
    p.add_argument('--queue-dir',type=Path,required=True);a=p.parse_args();a.queue_dir.mkdir(parents=True,exist_ok=False)
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='GPU-c233f62f-c0ae-194d-9d1a-052dd3885fdb':raise RuntimeError('This baseline worker is restricted to physical GPU 3')
    if torch.cuda.mem_get_info()[0]<16*1024**3:raise RuntimeError('Requested GPU is occupied')
    receipt=json.loads((a.model_dir/'recovery_receipt.json').read_text())
    if receipt['status']!='recovered' or receipt['revision']!='481f6e32467eab4e922ccd7fd6cf420441a62331':raise RuntimeError('Unverified model')
    torch.manual_seed(20261115);start=time.monotonic()
    tok=AutoTokenizer.from_pretrained(str(a.model_dir),trust_remote_code=True,local_files_only=True)
    model=AutoModel.from_pretrained(str(a.model_dir),trust_remote_code=True,local_files_only=True,torch_dtype=torch.bfloat16,use_flash_attn=False,low_cpu_mem_usage=True).eval().to('cuda:0')
    atomic(a.queue_dir/'ready.json',{'created_utc':datetime.now(timezone.utc).isoformat(),'pid':os.getpid(),'model_revision':receipt['revision'],'cuda_visible_devices':os.environ['CUDA_VISIBLE_DEVICES'],'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'no_motor_interface':True})
    done=set()
    while time.monotonic()-start<1800:
        if (a.queue_dir/'shutdown').exists():break
        for path in sorted(a.queue_dir.glob('request_*.json')):
            if path.name in done:continue
            done.add(path.name);request=json.loads(path.read_text());began=time.monotonic();captured={}
            output={'request_id':request['request_id'],'request_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'actions_executed':0}
            original=model.language_model.generate
            def capture(*args,**kwargs):
                result=original(*args,**kwargs);captured['ids']=result[0].detach().cpu().tolist();return result
            try:
                if len(request['image_paths'])!=1:raise ValueError('Exactly one image required')
                im=Image.open(request['image_paths'][0]).convert('RGB');pixels=tensor(im).unsqueeze(0).to('cuda:0',dtype=torch.bfloat16)
                model.language_model.generate=capture
                with torch.inference_mode():text=model.chat(tok,pixels,request['prompt'],{'max_new_tokens':320,'do_sample':False},num_patches_list=[1])
                torch.cuda.synchronize();ids=captured['ids'];eos=tok.convert_tokens_to_ids(model.conv_template.sep.strip())
                decoded=tok.decode(ids,skip_special_tokens=True).split(model.conv_template.sep.strip())[0].strip()
                if decoded!=text:raise ValueError('Captured tokens do not match chat output')
                output.update(status='completed',raw_response=text,output_token_ids=ids,completion_tokens=len(ids),eos_token_id=eos,
                    finish_reason='length' if len(ids)>=320 and eos not in ids else 'stop',captured_tokens_match_chat=True)
            except Exception:output.update(status='error',error=traceback.format_exc())
            finally:model.language_model.generate=original
            output['seconds']=time.monotonic()-began;atomic(a.queue_dir/path.name.replace('request_','response_',1),output)
        time.sleep(.05)
    atomic(a.queue_dir/'stopped.json',{'processed_requests':len(done),'actions_executed':0})


if __name__=='__main__':main()
