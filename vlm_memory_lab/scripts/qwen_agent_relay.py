"""Host queue/API bridge; owns no model GPU and never imports simulator/motors."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import traceback
import urllib.request

LAB=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(LAB/'src'))
from vlm_memory_lab.control.qwen_client import call,MODEL,GENERATION


def atomic(path,data):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n');temp.replace(path)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--queue-dir',type=Path,required=True)
    parser.add_argument('--maximum-lifetime-s',type=float,default=1800)
    args=parser.parse_args();queue=args.queue_dir.resolve();queue.mkdir(exist_ok=False,parents=True)
    with urllib.request.urlopen('http://127.0.0.1:18527/v1/models',timeout=10) as response:
        if not any(x['id']==MODEL for x in json.load(response)['data']):raise RuntimeError('Qwen not ready')
    shutil.copy2(__file__,queue/Path(__file__).name)
    atomic(queue/'ready.json',{'created_utc':datetime.now(timezone.utc).isoformat(),'model':MODEL,
        'no_motor_interface':True,'transport':'host-file-queue-to-host-loopback-api','generation':GENERATION})
    done=set();started=time.monotonic()
    while time.monotonic()-started<args.maximum_lifetime_s:
        if (queue/'shutdown').exists():break
        for path in sorted(queue.glob('request_*.json')):
            if path.name in done:continue
            done.add(path.name);data=json.loads(path.read_text())
            output={'request_id':data['request_id'],'request_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'actions_executed':0}
            try:
                paths=[]
                for name in data['image_paths']:
                    p=Path(name)
                    if not p.exists() and name.startswith('/workspace/navigation/'):
                        p=LAB.parent/name.removeprefix('/workspace/navigation/')
                    if not p.resolve().is_relative_to(LAB.resolve()):raise ValueError('Image outside experiment workspace')
                    paths.append(p)
                result=call(paths,data['prompt'])
                output.update(result,status='completed' if result['finish_reason']=='stop' else 'truncated')
            except Exception:
                output.update(status='error',error=traceback.format_exc())
            atomic(queue/path.name.replace('request_','response_',1),output)
            print(json.dumps({'request_id':data['request_id'],'status':output['status'],'raw_response':output.get('raw_response')}),flush=True)
        time.sleep(.05)
    atomic(queue/'stopped.json',{'processed_requests':len(done),'actions_executed':0})


if __name__=='__main__':main()
