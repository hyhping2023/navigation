"""Independent provenance and scoring audit; no model imports or motion."""
import argparse, hashlib, json, math, os, re, subprocess
from datetime import datetime,timezone
from pathlib import Path

LAB=Path(__file__).resolve().parents[1];ROOT=LAB.parent
def read(p):return json.loads(p.read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def strict_json(s):
    s=s.strip()
    if s.startswith('```json') and s.endswith('```'):s=s[7:-3].strip()
    def pairs(items):
        d={}
        for k,v in items:
            if k in d:raise ValueError('duplicate')
            d[k]=v
        return d
    return json.loads(s,object_pairs_hook=pairs)
def overlap(a,b):
    intersection=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection
    return intersection/union

def main():
    a=argparse.ArgumentParser();a.add_argument('--run-dir',type=Path,required=True);args=a.parse_args();run=args.run_dir.resolve()
    p=read(run/'protocol.json');r=read(run/'responses.json');e=read(run/'evaluation.json');labels=read(run/'annotations_eval_only.json')
    checks=[]
    def check(n,passed,details=None):checks.append({'name':n,'passed':bool(passed),'details':details})
    check('frozen_protocol_and_response_bindings',sha(run/'protocol.json')==e['protocol_sha256'] and sha(run/'responses.json')==e['responses_sha256'])
    check('labels_and_sampling_frozen_before_inference',sha(run/'annotations_eval_only.json')==p['annotation_sha256'] and sha(run/'sampling.json')==p['sampling_sha256'] and p['created_utc']<r['started_utc'])
    check('85_unique_vqa_requests_and_answers_no_retry',len(p['requests'])==85 and len(r['rows'])==85 and len({x['id'] for x in r['rows']})==85 and {x['id'] for x in p['requests']}=={x['id'] for x in r['rows']})
    requests={x['id']:x for x in p['requests']}
    check('each_response_binds_exact_frozen_request',all(x['request_sha256']==hashlib.sha256(json.dumps(requests[x['id']],sort_keys=True,ensure_ascii=False).encode()).hexdigest() for x in r['rows']))
    check('all_request_image_hashes_match',all([sha(run/f) for f in x['images']]==x['image_sha256'] for x in p['requests']))
    check('all_72_prompts_identical_to_old_qwen27b',all(x['prompt']==next(y for y in read(LAB/'runs/qwen38_newviews_20261115_v1/protocol.json')['requests'] if y['id']==x['id'])['prompts']['qwen27b'] for x in p['requests'] if x['kind']=='recognition'))
    check('no_eval_annotations_or_boxes_in_recognition_prompts',all('bbox_xyxy_normalized' not in x['prompt'] and 'annotations_eval_only' not in x['prompt'] for x in p['requests'] if x['kind']=='recognition'))
    independent=[]
    for x in r['rows'][:72]:
        gt=labels[x['id']];v=None;box=None;valid=False
        try:
            v=strict_json(x['response']);assert set(v)=={'visible','bbox_xyxy','evidence'}
            assert v['visible'] is None or type(v['visible']) is bool
            assert isinstance(v['evidence'],str)
            if v['visible'] is True:
                b=v['bbox_xyxy'];assert isinstance(b,list) and len(b)==4 and all(type(z) is int and 0<=z<=1000 for z in b) and b[0]<b[2] and b[1]<b[3]
                box=[z/1000 for z in b]
            else:assert v['bbox_xyxy'] is None
            valid=True
        except Exception:pass
        visible=v.get('visible') if isinstance(v,dict) else None
        score=overlap(box,gt['bbox_xyxy_normalized']) if valid and visible is True and gt['visible'] is True else None
        independent.append({'id':x['id'],'schema_valid':valid,'presence_correct':valid and gt['visible'] is not None and visible is gt['visible'] and x['finish_reason']!='length','iou':score,'localization_passed':score is not None and score>=.5 and x['finish_reason']!='length'})
    check('independent_presence_schema_iou_per_case',all(y['presence_correct']==z['presence_correct'] and y['schema_valid']==(z['schema_error'] is None) and y['localization_passed']==z['localization_passed'] and (y['iou']==z['iou'] or y['iou'] is not None and z['iou'] is not None and abs(y['iou']-z['iou'])<1e-12) for y,z in zip(independent,e['recognition_rows'])))
    check('independent_summary_counts',sum(x['presence_correct'] for x in independent)==e['summary']['presence_correct'] and sum(x['localization_passed'] for x in independent)==e['summary']['positive_localizations_passed'])
    counts={'positive':sum(x['visible'] is True for x in labels.values()),'negative':sum(x['visible'] is False for x in labels.values()),'ambiguous':sum(x['visible'] is None for x in labels.values())}
    check('denominators_22_positive_46_negative_4_ambiguous',counts=={'positive':22,'negative':46,'ambiguous':4} and e['summary']['definite_total']==68,counts)
    check('output_token_lengths_recorded_all_calls',all(len(x['output_token_ids'])==x['completion_tokens']>0 for x in r['rows']))
    check('no_truncated_structured_answers',all(x['finish_reason']=='stop' for x in r['rows'] if x['kind']!='natural_vqa'))
    sampling=read(run/'sampling.json');original=[x for x in sampling['rows'] if x['kind']=='original'];src=ROOT/Path(original[0]['source_path']).parent;frames=sorted(src.glob('*.png'))
    indices=[round(i*(len(frames)-1)/19) for i in range(20)]
    check('20_uniform_original_samples_unchanged',len(original)==20 and [x['source_order_index'] for x in original]==indices and all(sha(ROOT/x['source_path'])==sha(run/x['image'])==x['image_sha256'] for x in original))
    from PIL import Image
    crops=[x for x in sampling['rows'] if x['kind']!='original'];crop_ok=True
    for x in crops:
        parent=x['id'].removesuffix('_crop');im=Image.open(run/f'images/{parent}.png');actual=Image.open(run/x['image'])
        crop_ok &= im.crop((256,108,1024,612)).tobytes()==actual.tobytes()
    check('4_fixed_crops_exact',len(crops)==4 and crop_ok)
    check('protected_registrations_unchanged',all(sha(ROOT/f)==h for f,h in p['protected_before_sha256'].items()),len(p['protected_before_sha256']))
    for name,base,dirname in [('depth485',ROOT/'depth_method/candidates/rgbd-v4-target-centered-v17','source'),('memory599',ROOT/'memory-bench/runs/recovery_scheduler_candidate_20261112_v3','source_snapshot')]:
        manifest=read(base/'source_sha256.json'); mapping=manifest.get('files',manifest)
        # These manifests are direct path -> SHA dictionaries in current frozen releases.
        passed=isinstance(mapping,dict) and all(isinstance(h,str) and sha(base/dirname/f)==h for f,h in mapping.items())
        check(name+'_frozen_sources_unchanged',passed,len(mapping))
    for oldname in ['qwen38_newviews_20261115_v1','qwen_agent_navigation_20261115_v1']:
        base=LAB/'runs'/oldname;oldreceipt=read(base/'delivery_receipt.json');bad=[f for f,h in oldreceipt['artifact_sha256'].items() if sha(base/f)!=h]
        check(oldname+'_delivered_evidence_unchanged',not bad,{'count':len(oldreceipt['artifact_sha256']),'mismatches':bad})
    vendor=LAB/'vendor/qwen-drive-1.0'
    check('official_python_sources_unchanged',all(sha(vendor/f)==h for f,h in p['official_source_sha256'].items()))
    check('local_inference_script_matches_frozen_source',sha(LAB/'scripts/validate_qwen_drive.py')==p['script_sha256']==sha(run/'source/validate_qwen_drive.py'))
    check('model_files_unchanged',all(sha(Path(p['model_dir'])/f)==x['sha256'] for f,x in p['weights'].items()))
    compat=read(run/'classroom_planner_compatibility.json');control=read(run/'road_planner_control.json')
    check('front_only_input_honestly_rejected',compat['status']=='rejected_missing_real_side_cameras' and compat['trajectory_generated'] is False)
    check('official_road_head_control_valid_finite_1x50x3',control['status']=='completed' and len(control['trajectories'])==1 and len(control['trajectories'][0])==50 and all(len(x)==3 and all(math.isfinite(v) for v in x) for x in control['trajectories'][0]))
    check('physical_gpu0_only_not_gpu2',r['cuda_visible_devices']=='GPU-1cd43954-ea65-e5db-2702-6b686d59f674')
    try:os.kill(r['pid'],0);exited=False
    except ProcessLookupError:exited=True
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid,used_memory','--format=csv,noheader'],text=True)
    check('owned_inference_process_exited_and_gpu0_released',exited and 'GPU-1cd43954-ea65-e5db-2702-6b686d59f674' not in apps)
    check('unrelated_gpu2_process_unchanged',re.search(r'^634402, GPU-be5244a9-8a27-2159-f09c-8633aadcf586, 23104 MiB$',apps,re.M) is not None,apps.strip())
    check('no_simulation_actions_or_training',all(p[k]==r[k]==e[k]==0 for k in ['simulation_steps','executed_actions','training_runs']))
    audit={'created_utc':datetime.now(timezone.utc).isoformat(),'checks':checks,'passed':sum(x['passed'] for x in checks),'total':len(checks),'all_checks_passed':all(x['passed'] for x in checks),
           'independent_recognition':independent,'gpu_after':subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,memory.free','--format=csv,noheader'],text=True),'actions':0,'simulation_steps':0,'training_runs':0}
    output=run/'independent_audit.json'
    if output.exists():raise RuntimeError('Preserve previous audit; choose new version for revised audit')
    output.write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n');print(json.dumps({'passed':audit['passed'],'total':audit['total'],'failures':[x for x in checks if not x['passed']]},ensure_ascii=False))
    return 0 if audit['all_checks_passed'] else 2

if __name__=='__main__':raise SystemExit(main())
