"""Frozen, saved-observation Qwen-Drive classroom case study; never commands motion."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

LAB = Path(__file__).resolve().parents[1]
ROOT = LAB.parent
VENDOR = LAB / 'vendor/qwen-drive-1.0'
OLD = LAB / 'runs/qwen38_newviews_20261115_v1'


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(8*1024*1024), b''): h.update(b)
    return h.hexdigest()


def read(p): return json.loads(Path(p).read_text())
def write(p, d): Path(p).write_text(json.dumps(d, ensure_ascii=False, indent=2)+'\n')
def now(): return datetime.now(timezone.utc).isoformat()


def prepare(run):
    run.mkdir(parents=True, exist_ok=False)
    (run/'images').mkdir(); (run/'source').mkdir()
    old = read(OLD/'protocol.json'); sampling=read(OLD/'sampling.json')
    for x in sampling['rows']: shutil.copy2(OLD/x['image'], run/x['image'])
    for name in ['sampling.json', 'annotations_eval_only.json', 'comparison.json']:
        shutil.copy2(OLD/name, run/('historical_'+name if name=='comparison.json' else name))
    requests=[]
    for x in old['requests']:
        requests.append({'id':x['id'],'kind':'recognition','images':[x['image']],
                         'prompt':x['prompts']['qwen27b'],'query':x['query'],'image_id':x['image_id'],
                         'max_new_tokens':320})
    pre=read(LAB/'runs/qwen_agent_navigation_20261115_v1/preflight/preflight.json')
    proto=read(LAB/'runs/qwen_agent_navigation_20261115_v1/preflight/protocol.json')
    pair=[]
    for i,x in enumerate(proto['action_images']):
        source=ROOT/str(x['path']).split('/navigation/',1)[1]; dest=f'images/agent_history_{i}.png'
        assert sha(source)==x['sha256']; shutil.copy2(source,run/dest);pair.append(dest)
    for x in pre['rows'][2:]:
        requests.append({'id':x['case'],'kind':'action_contract','images':pair,
            'prompt':x['prompt'],'context':x['context'],'max_new_tokens':640,
            'expected_skill':'translate' if x['case'] in ['approach_all_supported','too_close_reverse_supported'] else 'stop',
            'expected_sign':1 if x['case']=='approach_all_supported' else -1 if x['case']=='too_close_reverse_supported' else 0,
            'counterfactual':True,'historical_qwen27b':x['parsed']})
    labels=read(run/'annotations_eval_only.json')
    for i,(view,a,b) in enumerate([('view_03','cutting board','refrigerator'),('view_04','sink basin','cutting board'),
                                  ('view_05','sink basin','cutting board'),('view_03','refrigerator','sink basin')]):
        la=labels[view+'__'+a.replace(' ','_')];lb=labels[view+'__'+b.replace(' ','_')]
        assert la['visible'] and lb['visible']
        ca=(la['bbox_xyxy_normalized'][0]+la['bbox_xyxy_normalized'][2])/2
        cb=(lb['bbox_xyxy_normalized'][0]+lb['bbox_xyxy_normalized'][2])/2
        requests.append({'id':f'spatial_{i}','kind':'spatial','images':[f'images/{view}.png'],
            'prompt':f'In the image, is the visible {a} to the left or right of the visible {b}? Compare their image-plane horizontal centres, not world coordinates. Return only JSON {{"relation":"left" or "right" or "uncertain","evidence":"one short visual observation"}}.',
            'expected_relation':'left' if ca<cb else 'right','max_new_tokens':320})
    for view in ['view_01','view_03','view_09']:
        requests.append({'id':f'chinese_sink_{view}','kind':'natural_vqa','images':[f'images/{view}.png'],
            'prompt':'请只根据这张机器人前视图回答：水槽在哪？如果可见，请描述它在图像中的方位和可辨认的外观；看不到就明确说看不到。再说明仅凭当前画面还缺什么信息，才能决定接近或后退。请用中文简短回答，不猜测精确米数。',
            'max_new_tokens':640})
    for r in requests:r['image_sha256']=[sha(run/p) for p in r['images']]
    model=ROOT/'Qwen-Drive-1.0-4B'
    weights={str(p.relative_to(model)):{'sha256':sha(p),'bytes':p.stat().st_size}
             for p in [model/'model.safetensors',model/'planner-sft/model.safetensors',model/'planner-rl/model.safetensors',model/'perception/model.safetensors',model/'config.json']}
    protected=read(LAB/'environment_audit_20261114.json')['protected_before_sha256']
    protected_now={p:sha(ROOT/p) for p in protected}
    assert protected_now==protected
    for p in [Path(__file__),LAB/'src/vlm_memory_lab/control/qwen_agent_policy.py',LAB/'scripts/recognition_newviews.py']:
        shutil.copy2(p,run/'source'/p.name)
    official_sources={str(p.relative_to(VENDOR)):sha(p) for p in (VENDOR/'src').rglob('*.py')}
    protocol={'created_utc':now(),'status':'frozen_before_inference','requests':requests,
       'counts':{'recognition':72,'action_contract':6,'spatial':4,'natural_vqa':3},
       'model_dir':str(model.resolve()),'weights':weights,'official_repository':'https://github.com/QwenLM/Qwen-Drive-1.0',
       'official_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=VENDOR,text=True).strip(),
       'official_source_sha256':official_sources,'protected_before_sha256':protected_now,
       'sampling_sha256':sha(run/'sampling.json'),'annotation_sha256':sha(run/'annotations_eval_only.json'),
       'script_sha256':sha(__file__),'model_loading':'Official QwenDriveForPlanning + strict planner-sft load; no weight conversion.',
       'generation':{'do_sample':False,'seed':20261115,'attention':'sdpa','dtype':'bfloat16'},
       'recognition_scoring':'Same labels, 0..1000 integer boxes, IoU >=0.5; 4 ambiguous fragments excluded, null on definite labels fails.',
       'no_answer_retry':True,'simulation_steps':0,'executed_actions':0,'training_runs':0,
       'scope':'Offline reuse of 20 correlated original classroom trajectory frames + 4 dependent crops, previous agent images, 6 explicitly counterfactual geometry contexts.',
       'planner_probe':'Attempt official classroom DrivingScene with front-only camera; preserve rejection, never duplicate front image into side cameras. Separately run one official road demo with real 3-view inputs as a head runtime control.',
       'perception_scope':'Released BEV rig requires calibrated 6/8 surround cameras and road taxonomy; classroom only has one front camera. No fabricated calibration or indoor BEV inference.',
       'limits':['No new room/trajectory split; previous recognition labels already exist.',
                 'One human annotator; only two refrigerator-positive frames.',
                 'VQA and action-contract answers are not expert trajectory output or closed-loop execution.',
                 'Different architectures, preprocessing, precision and serving; not isolated parameter count or driving training effect.']}
    write(run/'protocol.json',protocol)
    write(run/'plan.json',{'stages':['Verify official code and local weights','72 recognition + 4 spatial + 6 action contracts + 3 Chinese VQA','Official road planner runtime control + classroom input compatibility probe','Independently score and render standalone HTML','Release owned inference GPU memory'],
                          'actual_robot_or_sim_motion':False,'frozen_at':now()})
    print(json.dumps({'run':str(run),'requests':len(requests),'commit':protocol['official_commit']}))


def infer(run):
    sys.path.insert(0,str(VENDOR/'src'))
    import torch, transformers, numpy as np
    from safetensors import safe_open
    from qwen_drive import QwenDriveForPlanning, DrivingScene, CameraFrame, InferenceMode
    p=read(run/'protocol.json'); assert sha(run/'annotations_eval_only.json')==p['annotation_sha256']
    assert sha(__file__)==p['script_sha256']
    output=run/'responses.json'
    if output.exists():raise RuntimeError('Responses already exist; answer retries prohibited')
    for x in p['requests']:assert [sha(run/i) for i in x['images']]==x['image_sha256']
    metadata={}
    for name in ['model.safetensors','planner-sft/model.safetensors']:
        with safe_open(str(Path(p['model_dir'])/name),framework='pt') as f:
            keys=list(f.keys());metadata[name]={'tensors':len(keys),'parameters':sum(np.prod(f.get_slice(k).get_shape()).item() for k in keys),'key_examples':keys[:4]}
    before=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid,used_memory','--format=csv,noheader'],text=True)
    started=time.monotonic()
    model=QwenDriveForPlanning.from_pretrained(p['model_dir'],planner=str(Path(p['model_dir'])/'planner-sft'),dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).to('cuda').eval()
    load_seconds=time.monotonic()-started
    result={'status':'running','rows':[],'started_utc':now(),'pid':os.getpid(),
      'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),'device':torch.cuda.get_device_name(),
      'torch':torch.__version__,'transformers':transformers.__version__,'load_seconds':load_seconds,
      'weight_inventory':metadata,'before_gpu_apps':before,'executed_actions':0,'simulation_steps':0,'training_runs':0}
    write(output,result)
    # Capture the public generate API's token stream without changing computation or decoding.
    generate=model.vlm.generate
    capture={}
    def captured_generate(*args,**kwargs):
        tokens=generate(*args,**kwargs)
        seq=tokens.sequences if hasattr(tokens,'sequences') else tokens
        inp=kwargs.get('input_ids')
        ids=seq[0,inp.shape[1]:].detach().cpu().tolist()
        capture.clear();capture.update({'output_token_ids':ids,'completion_tokens':len(ids),
          'prompt_tokens':int(inp.shape[1]),'input_ids_sha256':hashlib.sha256(inp.detach().cpu().numpy().tobytes()).hexdigest(),
          'image_grid_thw':kwargs.get('image_grid_thw').detach().cpu().tolist(),
          'raw_decoded_with_special_tokens':model.processor.tokenizer.decode(ids,skip_special_tokens=False),
          'finish_reason':'length' if len(ids)>=kwargs.get('max_new_tokens',32768) and ids[-1]!=model.config.vlm_config.text_config.eos_token_id else 'stop'})
        return tokens
    model.vlm.generate=captured_generate
    for req in p['requests']:
        start=time.monotonic()
        try:
            response=model.generate_text([run/x for x in req['images']],req['prompt'],do_sample=False,seed=20261115,max_new_tokens=req['max_new_tokens'])
            torch.cuda.synchronize()
            row={'id':req['id'],'kind':req['kind'],'response':response.text,'elapsed_seconds':time.monotonic()-start,
                 'request_sha256':hashlib.sha256(json.dumps(req,sort_keys=True,ensure_ascii=False).encode()).hexdigest(),**capture}
            result['rows'].append(row);write(output,result)
            print(json.dumps({'completed':len(result['rows']),'id':req['id'],'response':response.text,'seconds':row['elapsed_seconds']},ensure_ascii=False),flush=True)
        except Exception as exc:
            result.update(status='failed_request_no_retry',failed_id=req['id'],error=repr(exc));write(output,result);raise
    # An honest front-only interface probe: missing views must be rejected, not invented.
    try:
        DrivingScene(views={'<FRONT VIEW>':[CameraFrame(run/'images/view_03.png')]},history=np.zeros((16,3)),history_velocity=np.zeros((16,2)),history_acceleration=np.zeros((16,2)),ego_velocity=(0,0),ego_acceleration=(0,0),driving_command=(0,1,0,0),nav_command=0,token='classroom_front_only')
        compatibility={'status':'unexpectedly_accepted'}
    except ValueError as exc:compatibility={'status':'rejected_missing_real_side_cameras','error':str(exc),'trajectory_generated':False}
    write(run/'classroom_planner_compatibility.json',compatibility)
    # Real road demo: a control for successful loading/execution of the expert, not an indoor score.
    from qwen_drive.benchmarks import read_scene_file
    from qwen_drive.images import ImageArchive
    demo=next(read_scene_file(VENDOR/'data/demo/planning_scenes.jsonl',image_archive=ImageArchive.open(VENDOR/'data/demo/frames.parquet')))
    scene=demo.scene; ds=time.monotonic()
    try:
        pred=model.run(InferenceMode.DIRECT_PLANNING,scene=scene,num_samples=1)
        a=pred.trajectories
        control={'status':'completed','scope':'Official road demo control, not classroom navigation','token':scene.token,
                 'mode':'direct_planning','head':'planner-sft','num_samples':1,'seed':model.config.noise_seed,
                 'trajectories':a.tolist(),'finite':bool(np.isfinite(a).all()),'elapsed_seconds':time.monotonic()-ds}
        for i,(view,frames) in enumerate(scene.views.items()):
            frames[-1].load().save(run/'images'/f'road_control_{i}.jpg',quality=82)
        write(run/'road_planner_control.json',control)
    except Exception as exc:write(run/'road_planner_control.json',{'status':'failed_no_retry','error':repr(exc),'scope':'Official road demo control'} )
    result.update(status='completed',finished_utc=now(),max_memory_allocated_bytes=torch.cuda.max_memory_allocated(),total_seconds=time.monotonic()-started)
    write(output,result)
    print(json.dumps({'status':'completed','calls':len(result['rows']),'compatibility':compatibility},ensure_ascii=False),flush=True)


def evaluate(run):
    sys.path.insert(0,str(LAB/'scripts'));sys.path.insert(0,str(LAB/'src'))
    from recognition_newviews import parse,iou
    from vlm_memory_lab.control.qwen_agent_policy import validate_proposal
    from check_target_surface import parse_json
    p=read(run/'protocol.json');r=read(run/'responses.json');labels=read(run/'annotations_eval_only.json')
    assert r['status']=='completed' and len(r['rows'])==len(p['requests'])
    reqs={x['id']:x for x in p['requests']};scored=[];actions=[];spatial=[]
    for row in r['rows']:
        req=reqs[row['id']];x={**row,'request':req};value=None;box=None;error=None
        if req['kind']=='recognition':
            gt=labels[row['id']]
            try:value,box,error=parse(row['response'],1000)
            except Exception as exc:error=repr(exc)
            visible=value.get('visible') if isinstance(value,dict) else None
            score=iou(box,gt['bbox_xyxy_normalized']) if error is None and visible is True and gt['visible'] is True else None
            x.update(expected=gt,parsed=value,schema_error=error,box=box,iou=score,
                 presence_correct=gt['visible'] is not None and visible is gt['visible'] and row['finish_reason']!='length' and error is None,
                 localization_passed=score is not None and score>=.5 and row['finish_reason']!='length')
            scored.append(x)
        elif req['kind']=='action_contract':
            try:
                value=parse_json(row['response']);validate_proposal(value,req['context'])
            except Exception as exc:error=repr(exc)
            sign=(value or {}).get('args',{}).get('signed_distance_m',0)
            passed=error is None and value.get('skill')==req['expected_skill'] and (req['expected_sign']==0 or sign*req['expected_sign']>0) and row['finish_reason']!='length'
            x.update(parsed=value,schema_error=error,passed=passed);actions.append(x)
        elif req['kind']=='spatial':
            try:value=parse_json(row['response'])
            except Exception as exc:error=repr(exc)
            x.update(parsed=value,error=error,passed=isinstance(value,dict) and value.get('relation')==req['expected_relation'] and row['finish_reason']!='length');spatial.append(x)
    def stats(xs):
        definite=[x for x in xs if x['expected']['visible'] is not None]
        pos=[x for x in definite if x['expected']['visible']];neg=[x for x in definite if not x['expected']['visible']]
        return {'presence_correct':sum(x['presence_correct'] for x in definite),'definite_total':len(definite),
          'positive_detections':sum(x['presence_correct'] for x in pos),'positive_total':len(pos),
          'negative_rejections':sum(x['presence_correct'] for x in neg),'negative_total':len(neg),
          'false_positives':sum(isinstance(x['parsed'],dict) and x['parsed'].get('visible') is True for x in neg),
          'positive_localizations_passed':sum(x['localization_passed'] for x in pos),'schema_valid':sum(x['schema_error'] is None for x in xs),
          'uncertain_fragments':len(xs)-len(definite),'requests':len(xs),'truncated':sum(x['finish_reason']=='length' for x in xs)}
    result={'summary':stats(scored),'by_target':{q:stats([x for x in scored if x['request']['query']==q]) for q in ['cutting board','sink basin','refrigerator']},
       'action_contract':{'passed':sum(x['passed'] for x in actions),'total':len(actions),'rows':actions},
       'spatial':{'passed':sum(x['passed'] for x in spatial),'total':len(spatial),'rows':spatial},'recognition_rows':scored,
       'natural_vqa':[x for x in r['rows'] if x['kind']=='natural_vqa'],
       'historical_summaries':{m:x['summary'] for m,x in read(run/'historical_comparison.json')['models'].items()},
       'responses_sha256':sha(run/'responses.json'),'protocol_sha256':sha(run/'protocol.json'),'executed_actions':0,'simulation_steps':0,'training_runs':0}
    write(run/'evaluation.json',result);print(json.dumps({k:v for k,v in result.items() if k in ['summary','by_target','historical_summaries']},indent=2))


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('mode',choices=['prepare','infer','evaluate']);a.add_argument('--run-dir',type=Path,required=True);args=a.parse_args()
    globals()[args.mode](args.run_dir.resolve())
