"""Actual SAM 3.1 current-frame inference; only reads RGB requests, never GT."""
import argparse,hashlib,json,os,sys,time,traceback
from pathlib import Path
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT.parent / "our_method")]
from rgbd_v5.inventory import SharedFrameProcessor, survey, vocabulary


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--round',type=Path,required=True)
    parser.add_argument('--gpu',type=int,required=True);parser.add_argument('--worker',type=int,default=0)
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--context-surfaces',action='store_true')
    parser.add_argument('--config-per-case',action='store_true');a=parser.parse_args()
    import torch,cv2
    from femto_dev.navigation import NativeFrame
    from femto_dev.three_stage import load_three_stage
    from femto_dev.semantics import StationSAM as SAM31Camera
    torch.cuda.set_device(a.gpu)
    torch.set_num_threads(2);cv2.setNumThreads(1)
    config=load_three_stage();model=SAM31Camera(config,f'cuda:{a.gpu}')
    shared = SharedFrameProcessor(model.model.processor)
    model.model.processor = shared
    receipt=dict(model.model.receipt,gpu=a.gpu,worker=a.worker,requests_include='current_RGB_category_sequence_time_only',
        independent_context_surfaces=a.context_surfaces,
        code_sha256={str(p.relative_to(ROOT.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'rgbdnav/targets.py',ROOT.parent/'our_method/rgbnav/perception.py']})
    a.round.mkdir(parents=True,exist_ok=True)
    (a.round/f'semantic_worker_{a.worker}_ready.json').write_text(json.dumps(receipt,indent=2))
    prompts = vocabulary()['prompts']
    done=set();case_settings={};relevance_model=None;v3_cases={};v4_cases={}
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
                if set(request)!={'sequence','time_s','category','rgb_name','survey'} or type(request['survey']) is not bool:raise ValueError('Unexpected semantic input')
                if a.config_per_case:
                    # Only declared public prompt settings enter the model.
                    # Derived navigation configs contain no scene/GT inputs.
                    folder=request_path.parents[1]
                    if str(folder) not in case_settings:
                        derived=json.loads((folder/'derived_config.json').read_text())
                        case_settings[str(folder)]=derived['development']['stage2_navigation'].get('semantic_experiment',{})
                        nav=derived['development']['stage2_navigation']
                        v4_cases[str(folder)]=nav.get('v4',{}).get('enabled',False)
                        v3_cases[str(folder)]=nav.get('v3',{}).get('enabled',False) or v4_cases[str(folder)]
                    model.config['development']['stage2_navigation']={'semantic_experiment':case_settings[str(folder)],'target_centered_mode':v4_cases.get(str(folder),False)}
                rgb=np.asarray(Image.open(request_path.parent/request['rgb_name']).convert('RGB'))
                frame=NativeFrame(rgb,None,request['time_s'],request['time_s'],request['time_s'],request['sequence'])
                torch.cuda.synchronize(a.gpu);began=time.perf_counter()
                if a.context_surfaces:detections,surfaces=model.detect_scene(frame,request['category'])
                else:
                    detections=model.detect(frame,request['category']);surfaces=detections[0]['surfaces'] if detections else []
                inventory = survey(model.model, rgb, request['category'], detections, prompts, shared.state) if request['survey'] else []
                relevance={}
                if a.config_per_case and v3_cases.get(str(request_path.parents[1]),False):
                    if relevance_model is None:
                        from rgbnav.semantic import SemanticRelevance
                        relevance_model=SemanticRelevance(config,f'cuda:{a.gpu}')
                    from rgbd_v3.semantic_backend import score_categories
                    relevance=score_categories(relevance_model,rgb,('board','fridge','sink'))
                torch.cuda.synchronize(a.gpu)
                elapsed=time.perf_counter()-began
                # Surfaces still get evaluated by the real model even when no target is returned.
                shape=rgb.shape[:2]
                def masks(items):return np.stack([d['mask'] for d in items]) if items else np.empty((0,*shape),bool)
                temporary=stem+'.response.tmp.npz'
                context=getattr(model,'last_context_surfaces',[])
                identity=[d.get('identity_evidence') for d in detections]
                landmarks=getattr(model,'last_identity_landmarks',[])
                np.savez_compressed(temporary,survey_performed=request['survey'],
                    survey_labels=np.asarray([item['label'] for item in inventory],dtype=str),
                    survey_masks=masks(inventory),survey_scores=[item['score'] for item in inventory],
                    relevance_categories=list(relevance),relevance_scores=np.asarray(list(relevance.values())).reshape(-1,3),masks=masks(detections),scores=[d['score'] for d in detections],
                    identity_landmark_masks=masks(landmarks),identity_landmark_scores=[d['score'] for d in landmarks],
                    surface_masks=masks(surfaces),surface_scores=[d['score'] for d in surfaces],
                    context_masks=masks(context),context_scores=[d['score'] for d in context],
                    identity_evidence_json=json.dumps(identity),
                    identity_part_masks=np.stack([d.get('identity_part_mask',np.zeros(shape,bool)) for d in detections])
                        if detections else np.empty((0,*shape),bool))
                os.replace(temporary,stem+'.response.npz')
                record=dict(request,model_wall_s=elapsed,targets=len(detections),surfaces=len(surfaces),
                    scores=[d['score'] for d in detections],worker=a.worker)
                record['survey_labels'] = [item['label'] for item in inventory]
                record['relevance_scores']=relevance
                record['relevance_kind']='BLIP2 cosine relevance, not calibrated target probability'
                record['search_only_context_surfaces']=len(context)
                record['target_identity_evidence']=identity
                record['identity_landmarks']=len(landmarks)
                if a.config_per_case:record['semantic_experiment']=case_settings[str(folder)]
                Path(stem+'.receipt.json').write_text(json.dumps(record))
                print(json.dumps(record),flush=True)
            except Exception:
                Path(stem+'.error.json').write_text(json.dumps({'error':traceback.format_exc()}));traceback.print_exc()
            finally:
                shared.state = None
            done.add(key)
        time.sleep(.02)


if __name__=='__main__':main()
