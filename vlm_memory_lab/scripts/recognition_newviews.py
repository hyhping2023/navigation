"""Freeze, run and score saved-RGB model comparisons without importing a simulator."""
import argparse
import base64
from datetime import datetime,timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import time
import urllib.request

from PIL import Image

LAB=Path(__file__).resolve().parents[1]
ROOT=LAB.parent
MODELS=['qwen27b','internvl4b']


def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')


def prompt(query,model):
    units='normalized 0..1000 integer coordinates' if model=='qwen27b' else 'normalized 0..1 coordinates'
    return ('Image-1: <image>\nInspect only the visible contents of this image. '
        f'Requested object: {query}. '
        'Decide whether that object is visibly present. Do not infer it from the room type or from other objects. '
        'Return only JSON {"visible":true or false or null,"bbox_xyxy":[x1,y1,x2,y2] or null,"evidence":"one short visual observation"}. '
        'Use visible=false when absent and null when too uncertain to tell. '
        f'For visible=true, enclose only the visible requested object in {units}, '
        'with x1<x2 and y1<y2. Box the flat board body without its handle; the basin body/rim without faucet or legs; or the visible refrigerator appliance body. '
        'For false or null use bbox_xyxy=null. No movement instructions.')


def prepare(run):
    if (run/'protocol.json').exists():raise RuntimeError('Do not overwrite protocol')
    sampling=read(run/'sampling.json');annotations=read(run/'annotations_eval_only.json')
    previous=LAB/'runs/qwen38_27b_recognition_20261115_v1'
    prior_images={sha(p) for p in previous.glob('view_*.png')}
    items=[]
    for row in sampling['rows']:
        path=run/row['image']
        if sha(path)!=row['image_sha256'] or sha(path) in prior_images:raise ValueError('changed_or_reused_image')
        for target in sampling['targets']:
            items.append({'id':row['id']+'__'+target.replace(' ','_'),'image_id':row['id'],'kind':row['kind'],
                'image':row['image'],'image_sha256':sha(path),'query':target,
                'prompts':{model:prompt(target,model) for model in MODELS}})
    p={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'frozen_before_inference',
       'scope':sampling['scope'],'sampling_sha256':sha(run/'sampling.json'),
       'annotation_sha256':sha(run/'annotations_eval_only.json'),'requests':items,
       'model_keys':MODELS,'requests_per_model':len(items),'generation':{'max_tokens':320,'temperature':0,'seed':20261115},
       'qwen_api_generation':{'max_tokens':320,'temperature':0,'top_p':1,'top_k':-1,'seed':20261115,'chat_template_kwargs':{'enable_thinking':False}},
       'qwen_model_alias':'qwen3.8-27b-fp8','qwen_api_base_url':'http://127.0.0.1:18527/v1',
       'internvl_revision':'481f6e32467eab4e922ccd7fd6cf420441a62331',
       'coordinate_policy':{'qwen27b':'Require integer 0..1000, divide by 1000, original-image coordinates.',
                            'internvl4b':'Require 0..1; primary uses source coordinates, retaining historical convention. Also report a predeclared alternative undoing ImageOps.pad, without selecting the better score.'},
       'preprocessing':{'qwen27b':'Original image bytes to deployed native processor (65536..1048576 pixels).',
                        'internvl4b':'Historical single tile: PIL ImageOps.pad BICUBIC to 448 square, ImageNet normalization. No dynamic tiling.'},
       'iou_threshold':.5,'uncertain_policy':'Four manually marked fragments are excluded from binary accuracy and IoU denominators; their true/false/null answers are reported separately. Predictions of null on definite labels are failures, never correct negatives.',
       'object_box_policy':'Visible board body excluding handle; visible basin body/rim excluding faucet and stand; visible refrigerator body. Manual RGB boxes; crop boxes deterministically clipped.',
       'label_counts':{k:sum(a['evaluation_group']==k for a in annotations.values()) for k in ['positive','negative','uncertain_fragment']},
       'small_positive_policy':'Report positives with source-box area <1% of input image area separately; apparent image size is not metric distance.',
       'no_retries_of_model_answers':True,'actions':0,'physics_steps':0,'training_runs':0,
       'limits':['Same classroom and one correlated retained trajectory, not unseen scene or independent episodes.',
                 'New to these VLM probes, not guaranteed absent from model pretraining. No fine-tuning.',
                 '20 original frames plus four dependent central crops, not 24 independent scenes.',
                 'Model family, training, visual processing, quantization and serving stack differ; no pure parameter-count claim.',
                 'Only two refrigerator-positive frames; one annotator, thin and partly occluded objects.']}
    write(run/'protocol.json',p)
    source=run/'source_before_inference';source.mkdir()
    for name in ['recognition_newviews.py','newviews_internvl_worker.py','check_vlm.py']:
        shutil.copy2(LAB/'scripts'/name,source/name)
    print(json.dumps({'requests_per_model':len(items),'labels':p['label_counts']}))


def infer(run,model,queue):
    p=read(run/'protocol.json');output=run/f'responses_{model}.json'
    if output.exists():raise RuntimeError('Do not overwrite or retry model answers')
    if sha(Path(__file__))!=sha(run/'source_before_inference/recognition_newviews.py'):raise RuntimeError('Source changed')
    r={'created_utc':datetime.now(timezone.utc).isoformat(),'model':model,'status':'running','attempted_requests':0,
       'protocol_sha256_before_inference':sha(run/'protocol.json'),'rows':[]}
    write(output,r)
    for item in p['requests']:
        image=run/item['image'];question=item['prompts'][model]
        if sha(image)!=item['image_sha256']:raise ValueError('Image changed')
        r['attempted_requests']+=1;write(output,r);start=time.monotonic()
        try:
            if model=='qwen27b':
                prefix,suffix=question.split('<image>',1)
                content=[{'type':'text','text':prefix},{'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(image.read_bytes()).decode()}},{'type':'text','text':suffix}]
                payload={'model':p['qwen_model_alias'],'messages':[{'role':'user','content':content}],**p['qwen_api_generation']}
                body=json.dumps(payload).encode()
                req=urllib.request.Request(p['qwen_api_base_url']+'/chat/completions',data=body,headers={'Content-Type':'application/json'})
                with urllib.request.urlopen(req,timeout=180) as response:data=json.load(response)
                text=data['choices'][0]['message'].get('content') or '';finish=data['choices'][0]['finish_reason']
                binding=hashlib.sha256(body).hexdigest();raw={'api_response':data}
            else:
                request={'request_id':item['id'],'image_paths':[str(image.resolve())],'prompt':question}
                request_path=queue/f"request_{item['id']}.json";response_path=queue/f"response_{item['id']}.json"
                if request_path.exists() or response_path.exists():raise RuntimeError('Request already used')
                body=(json.dumps(request,ensure_ascii=False,indent=2)+'\n').encode();temporary=request_path.with_suffix('.tmp')
                temporary.write_bytes(body);temporary.replace(request_path)
                while not response_path.exists():
                    if time.monotonic()-start>180:raise RuntimeError('Worker request timeout')
                    time.sleep(.1)
                data=read(response_path);binding=hashlib.sha256(body).hexdigest()
                if data['request_sha256']!=binding or data['status']!='completed':raise RuntimeError(data)
                text=data['raw_response'];finish=data['finish_reason'];raw={'worker_response':data}
            row={'id':item['id'],'image_sha256':sha(image),'request_sha256':binding,'response':text,'finish_reason':finish,
                 'elapsed_seconds':time.monotonic()-start,**raw}
            r['rows'].append(row);write(output,r)
            print(json.dumps({'id':item['id'],'model':model,'response':text,'finish_reason':finish},ensure_ascii=False),flush=True)
        except Exception as exc:
            r.update(status='failed_request_no_retry',failed_id=item['id'],error=repr(exc));write(output,r);raise
    r['status']='completed';write(output,r)


def parse(text,scale):
    clean=text.strip()
    if clean.startswith('```json') and clean.endswith('```'):clean=clean[7:-3].strip()
    def unique(pairs):
        d={}
        for k,v in pairs:
            if k in d:raise ValueError('duplicate_key')
            d[k]=v
        return d
    value=json.loads(clean,object_pairs_hook=unique);error=None;canonical=None
    try:
        if not isinstance(value,dict) or set(value)!={'visible','bbox_xyxy','evidence'}:raise ValueError('keys')
        if value['visible'] is not None and type(value['visible']) is not bool:raise ValueError('visibility')
        b=value['bbox_xyxy']
        if value['visible'] is True:
            if not isinstance(b,list) or len(b)!=4 or not all(type(x) in [int,float] and math.isfinite(x) and 0<=x<=scale for x in b) or not (b[0]<b[2] and b[1]<b[3]):raise ValueError('bbox')
            if scale==1000 and not all(type(x) is int for x in b):raise ValueError('integer_bbox')
            canonical=[x/scale for x in b]
        elif b is not None:raise ValueError('absent_bbox')
        if not isinstance(value['evidence'],str):raise ValueError('evidence')
    except Exception as exc:error=repr(exc)
    return value,canonical,error


def iou(a,b):
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return inter/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)


def evaluate(run):
    p=read(run/'protocol.json')
    if sha(run/'annotations_eval_only.json')!=p['annotation_sha256']:raise ValueError('Labels changed')
    labels=read(run/'annotations_eval_only.json');images={x['id']:x for x in read(run/'sampling.json')['rows']}
    report={'scope':p['scope'],'protocol_sha256':sha(run/'protocol.json'),'models':{},'responses_sha256_before_scoring':{},'actions':0,'physics_steps':0,'training_runs':0,'limits':p['limits']}
    for model in MODELS:
        r=read(run/f'responses_{model}.json')
        if r['status']!='completed' or len(r['rows'])!=p['requests_per_model']:raise ValueError('Incomplete inference')
        report['responses_sha256_before_scoring'][model]=sha(run/f'responses_{model}.json');rows=[]
        for x in r['rows']:
            gt=labels[x['id']];value=None;canonical=None;error=None
            try:value,canonical,error=parse(x['response'],1000 if model=='qwen27b' else 1)
            except Exception as exc:error=repr(exc)
            visible=value.get('visible') if isinstance(value,dict) else None;score=None;alt=None;alt_box=None
            if gt['visible'] is True and visible is True and error is None:
                score=iou(canonical,gt['bbox_xyxy_normalized'])
                if model=='internvl4b':
                    w,h=images[gt['image_id']]['size'];fitted_w=448 if w>=h else round(448*w/h);fitted_h=round(448*h/w) if w>=h else 448
                    px=(448-fitted_w)//2;py=(448-fitted_h)//2
                    alt_box=[(canonical[0]*448-px)/fitted_w,(canonical[1]*448-py)/fitted_h,(canonical[2]*448-px)/fitted_w,(canonical[3]*448-py)/fitted_h]
                    alt=iou(alt_box,gt['bbox_xyxy_normalized'])
            area=None if not gt['visible'] else (gt['bbox_xyxy_normalized'][2]-gt['bbox_xyxy_normalized'][0])*(gt['bbox_xyxy_normalized'][3]-gt['bbox_xyxy_normalized'][1])
            rows.append({'id':x['id'],'query':gt['query'],'image_id':gt['image_id'],'kind':images[gt['image_id']]['kind'],
                'expected':gt,'response':x['response'],'parsed':value,'canonical_source_box':canonical,'schema_error':error,
                'finish_reason':x['finish_reason'],'elapsed_seconds':x['elapsed_seconds'],
                'presence_correct':visible is gt['visible'] and gt['visible'] is not None and x['finish_reason']!='length',
                'bbox_IoU':score,'localization_passed':score is not None and score>=.5 and x['finish_reason']!='length',
                'alternative_unpadded_box':alt_box,'alternative_unpadded_IoU':alt,'reference_area_fraction':area,
                'small_positive':area is not None and area<.01})
        def summary(group):
            scored=[x for x in group if x['expected']['visible'] is not None];pos=[x for x in scored if x['expected']['visible']];neg=[x for x in scored if not x['expected']['visible']]
            return {'presence_correct':sum(x['presence_correct'] for x in scored),'definite_total':len(scored),
                'positive_detections':sum(x['presence_correct'] for x in pos),'positive_total':len(pos),
                'negative_rejections':sum(x['presence_correct'] for x in neg),'negative_total':len(neg),
                'false_positives':sum(isinstance(x['parsed'],dict) and x['parsed'].get('visible') is True for x in neg),
                'positive_localizations_passed':sum(x['localization_passed'] for x in pos),
                'positive_localizations_alternative_unpadded':sum(x['alternative_unpadded_IoU'] is not None and x['alternative_unpadded_IoU']>=.5 and x['finish_reason']!='length' for x in pos),
                'schema_valid':sum(x['schema_error'] is None for x in group),'requests':len(group),
                'truncated':sum(x['finish_reason']=='length' for x in group),'uncertain_fragments':len(group)-len(scored)}
        report['models'][model]={'summary':summary(rows),'by_kind':{k:summary([x for x in rows if x['kind']==k]) for k in ['original','fixed_central_crop']},
            'by_target':{q:summary([x for x in rows if x['query']==q]) for q in ['cutting board','sink basin','refrigerator']},
            'small_positives':summary([x for x in rows if x['small_positive']]),'rows':rows}
    write(run/'comparison.json',report)
    print(json.dumps({m:report['models'][m]['summary'] for m in MODELS},indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=['prepare','infer','evaluate'])
    parser.add_argument('--run-dir',type=Path,required=True);parser.add_argument('--model',choices=MODELS);parser.add_argument('--queue-dir',type=Path)
    a=parser.parse_args();run=a.run_dir.resolve()
    if a.mode=='prepare':prepare(run)
    elif a.mode=='infer':infer(run,a.model,a.queue_dir.resolve() if a.queue_dir else None)
    else:evaluate(run)


if __name__=='__main__':main()
