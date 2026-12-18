"""Actual SAM 3.1 current-frame inference; only reads RGB requests, never GT."""
import argparse,hashlib,json,os,sys,time,traceback
from pathlib import Path
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--round',type=Path,required=True)
    parser.add_argument('--gpu',type=int,required=True);parser.add_argument('--worker',type=int,default=0)
    parser.add_argument('--workers',type=int,default=1);a=parser.parse_args()
    import torch,cv2
    from femto_dev.navigation import NativeFrame,load_development
    from rgbdnav.targets import SAM31Camera
    torch.cuda.set_device(a.gpu)
    torch.set_num_threads(2);cv2.setNumThreads(1)
    config=load_development();model=SAM31Camera(config,f'cuda:{a.gpu}')
    receipt=dict(model.model.receipt,gpu=a.gpu,worker=a.worker,requests_include='current_RGB_category_sequence_time_only',
        code_sha256={str(p.relative_to(ROOT.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'rgbdnav/targets.py',ROOT.parent/'our_method/rgbnav/perception.py']})
    a.round.mkdir(parents=True,exist_ok=True)
    (a.round/f'semantic_worker_{a.worker}_ready.json').write_text(json.dumps(receipt,indent=2))
    done=set()
    while not (a.round/'STOP_SEMANTICS').exists():
        requests=sorted(a.round.glob('*/inference/*.request.json'))
        for request_path in requests:
            key=str(request_path)
            # Stable partition by experiment folder, independent of filesystem order.
            slot=int(hashlib.sha256(request_path.parents[1].name.encode()).hexdigest(),16)%a.workers
            if slot!=a.worker or key in done:continue
            stem=str(request_path)[:-len('.request.json')]
            if Path(stem+'.response.npz').exists() or Path(stem+'.error.json').exists():done.add(key);continue
            try:
                request=json.loads(request_path.read_text())
                if set(request)!={'sequence','time_s','category','rgb_name'}:raise ValueError('Unexpected semantic input')
                rgb=np.asarray(Image.open(request_path.parent/request['rgb_name']).convert('RGB'))
                frame=NativeFrame(rgb,None,request['time_s'],request['time_s'],request['time_s'],request['sequence'])
                torch.cuda.synchronize(a.gpu);began=time.perf_counter();detections=model.detect(frame,request['category']);torch.cuda.synchronize(a.gpu)
                elapsed=time.perf_counter()-began;surfaces=detections[0]['surfaces'] if detections else []
                # Surfaces still get evaluated by the real model even when no target is returned.
                shape=rgb.shape[:2]
                def masks(items):return np.stack([d['mask'] for d in items]) if items else np.empty((0,*shape),bool)
                temporary=stem+'.response.tmp.npz'
                np.savez_compressed(temporary,masks=masks(detections),scores=[d['score'] for d in detections],
                    surface_masks=masks(surfaces),surface_scores=[d['score'] for d in surfaces])
                os.replace(temporary,stem+'.response.npz')
                record=dict(request,model_wall_s=elapsed,targets=len(detections),surfaces=len(surfaces),
                    scores=[d['score'] for d in detections],worker=a.worker)
                Path(stem+'.receipt.json').write_text(json.dumps(record))
                print(json.dumps(record),flush=True)
            except Exception:
                Path(stem+'.error.json').write_text(json.dumps({'error':traceback.format_exc()}));traceback.print_exc()
            done.add(key)
        time.sleep(.02)


if __name__=='__main__':main()
