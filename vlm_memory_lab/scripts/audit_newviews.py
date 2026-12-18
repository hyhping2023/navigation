"""Independently audit the fixed new-view experiment; no model or simulator imports."""
import argparse
import base64
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import urllib.request

from PIL import Image

LAB = Path(__file__).resolve().parents[1]
ROOT = LAB.parent
MODELS = ['qwen27b', 'internvl4b']
UUIDS = ['GPU-1cd43954-ea65-e5db-2702-6b686d59f674', 'GPU-90b442c6-1661-0464-dfd1-c834f1a65971']
BASELINE_GPU = 'GPU-c233f62f-c0ae-194d-9d1a-052dd3885fdb'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def overlap(a, b):
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, right-left) * max(0, bottom-top)
    return intersection / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection)


def independent_parse(text, maximum):
    text = text.strip()
    if text.startswith('```json') and text.endswith('```'):
        text = text[7:-3].strip()
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('duplicate key')
            result[key] = value
        return result
    try:
        value = json.loads(text, object_pairs_hook=unique)
    except Exception:
        return None, None, False
    valid = isinstance(value, dict) and set(value) == {'visible', 'bbox_xyxy', 'evidence'}
    if not valid:
        return value, None, False
    flag, box = value['visible'], value['bbox_xyxy']
    valid &= (flag is None or type(flag) is bool) and isinstance(value['evidence'], str)
    canonical = None
    if flag is True:
        valid_box = isinstance(box, list) and len(box) == 4 and all(type(x) in (int, float) and math.isfinite(x) and 0 <= x <= maximum for x in box)
        valid_box = valid_box and box[0] < box[2] and box[1] < box[3]
        if maximum == 1000:
            valid_box = valid_box and all(type(x) is int for x in box)
        valid &= valid_box
        if valid_box:
            canonical = [x / maximum for x in box]
    else:
        valid &= box is None
    return value, canonical, bool(valid)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--audit-attempt', type=int, default=1)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    output_name = 'audit.json' if args.audit_attempt == 1 else f'audit_v{args.audit_attempt}.json'
    if (run/output_name).exists():
        raise RuntimeError('Do not overwrite audit evidence')
    protocol, sampling, labels, comparison = [read(run/name) for name in ['protocol.json', 'sampling.json', 'annotations_eval_only.json', 'comparison.json']]
    checks, details = {}, {}
    checks['protocol_and_labels_match_pre_inference_commitments'] = (
        sha(run/'protocol.json') == '7a2d3e9a49e61fd6dcbe5c42d8080686bcf63ffd39b4f50c7b1792c2f5a9f320'
        and sha(run/'annotations_eval_only.json') == protocol['annotation_sha256'] == '47ac2bcb713150390bbbe830aa853209d8420edd7a8059e07e2cd6e08d2ccc26'
        and sha(run/'sampling.json') == protocol['sampling_sha256'])
    checks['all_three_pre_inference_sources_unchanged'] = all(sha(path) == sha(LAB/'scripts'/path.name) for path in (run/'source_before_inference').glob('*.py')) and len(list((run/'source_before_inference').glob('*.py'))) == 3
    originals = [x for x in sampling['rows'] if x['kind'] == 'original']
    crops = [x for x in sampling['rows'] if x['kind'] == 'fixed_central_crop']
    frames = sorted((ROOT/originals[0]['source_path']).parent.glob('*.png'))
    indices = [round(i*(len(frames)-1)/19) for i in range(20)]
    checks['20_uniform_original_frames_byte_identical'] = len(frames) == sampling['source_frame_count'] == 2047 and len(originals) == 20 and all(x['source_order_index'] == index and (ROOT/x['source_path']).resolve() == frames[index].resolve() and sha(frames[index]) == x['source_file_sha256'] == x['image_sha256'] == sha(run/x['image']) for x, index in zip(originals, indices))
    checks['four_fixed_crops_exact_pixels'] = len(crops) == 4 and [x['parent_id'] for x in crops] == ['view_05', 'view_10', 'view_15', 'view_20'] and all(x['crop_xyxy_pixels'] == [256,108,1024,612] and Image.open(ROOT/x['source_path']).crop(tuple(x['crop_xyxy_pixels'])).tobytes() == Image.open(run/x['image']).tobytes() and sha(run/x['image']) == x['image_sha256'] for x in crops)
    previous = LAB/'runs/qwen38_27b_recognition_20261115_v1'
    prior_images = {sha(p) for p in previous.glob('view_*.png')}
    checks['no_reuse_of_two_previous_views_or_their_two_letterbox_controls'] = len(prior_images) == 4 and all(x['image_sha256'] not in prior_images for x in sampling['rows'])
    checks['72_queries_and_22_positive_46_negative_4_ambiguous_labels'] = len(protocol['requests']) == len(labels) == 72 and {k:sum(x['evaluation_group'] == k for x in labels.values()) for k in ['positive','negative','uncertain_fragment']} == {'positive':22,'negative':46,'uncertain_fragment':4}
    label_geometry = True
    image_index = {x['id']: x for x in sampling['rows']}
    for value in labels.values():
        image = image_index[value['image_id']]
        if value['visible'] is True:
            w,h = image['size']
            label_geometry &= all(abs(a-b)<1e-12 for a,b in zip(value['bbox_xyxy_normalized'], [v / (w if i%2 == 0 else h) for i,v in enumerate(value['bbox_xyxy_pixels'])]))
        if image['kind'] == 'fixed_central_crop':
            parent = labels[image['parent_id']+'__'+value['query'].replace(' ','_')]
            if parent['visible'] is True:
                x1,y1,x2,y2 = parent['bbox_xyxy_pixels'];cx1,cy1,cx2,cy2=image['crop_xyxy_pixels']
                clipped=[max(x1,cx1)-cx1,max(y1,cy1)-cy1,min(x2,cx2)-cx1,min(y2,cy2)-cy1]
                positive=clipped[0]<clipped[2] and clipped[1]<clipped[3]
                label_geometry &= value['visible'] is positive and (not positive or value['bbox_xyxy_pixels'] == clipped)
    checks['reference_boxes_normalized_and_crops_clipped_consistently'] = label_geometry
    independent_rows = {}
    for model in MODELS:
        raw = read(run/f'responses_{model}.json')
        checks[f'{model}_72_completed_once_no_answer_retries'] = raw['status'] == 'completed' and raw['attempted_requests'] == len(raw['rows']) == 72 and [x['id'] for x in raw['rows']] == [x['id'] for x in protocol['requests']]
        checks[f'{model}_protocol_and_raw_outputs_unchanged'] = raw['protocol_sha256_before_inference'] == sha(run/'protocol.json') and comparison['responses_sha256_before_scoring'][model] == sha(run/f'responses_{model}.json')
        binding, token_finish = True, True
        measurements = []
        reported = comparison['models'][model]['rows']
        for item, response, row in zip(protocol['requests'], raw['rows'], reported):
            path=run/item['image'];question=item['prompts'][model]
            if model == 'qwen27b':
                prefix,suffix = question.split('<image>',1)
                content=[{'type':'text','text':prefix},{'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()}},{'type':'text','text':suffix}]
                body=json.dumps({'model':protocol['qwen_model_alias'],'messages':[{'role':'user','content':content}],**protocol['qwen_api_generation']}).encode()
                api=response['api_response']
                binding &= api['model'] == protocol['qwen_model_alias'] and api['choices'][0]['message']['content'] == response['response']
                token_finish &= api['choices'][0]['finish_reason'] == response['finish_reason'] and api['usage']['completion_tokens'] <= 320
            else:
                queue=run/'internvl_worker';request_path=queue/f"request_{item['id']}.json"
                body=(json.dumps({'request_id':item['id'],'image_paths':[str(path.resolve())],'prompt':question},ensure_ascii=False,indent=2)+'\n').encode()
                worker=response['worker_response']
                binding &= request_path.read_bytes() == body and read(queue/f"response_{item['id']}.json") == worker and worker['request_sha256'] == response['request_sha256'] and worker['raw_response'] == response['response']
                length=worker['completion_tokens'];eos=worker['eos_token_id']
                token_finish &= length == len(worker['output_token_ids']) <= 320 and worker['captured_tokens_match_chat'] and worker['finish_reason'] == response['finish_reason'] == ('length' if length >= 320 and eos not in worker['output_token_ids'] else 'stop')
            binding &= hashlib.sha256(body).hexdigest() == response['request_sha256'] and sha(path) == response['image_sha256'] == item['image_sha256']
            gt=labels[item['id']];value,box,valid=independent_parse(response['response'],1000 if model == 'qwen27b' else 1)
            visible=value.get('visible') if isinstance(value,dict) else None
            presence=gt['visible'] is not None and visible is gt['visible'] and response['finish_reason'] != 'length'
            score=overlap(box,gt['bbox_xyxy_normalized']) if gt['visible'] is True and visible is True and valid else None
            alternate=None;alternate_box=None
            if score is not None and model == 'internvl4b':
                w,h=image_index[gt['image_id']]['size'];fw=448 if w>=h else round(448*w/h);fh=round(448*h/w) if w>=h else 448
                px,py=(448-fw)//2,(448-fh)//2
                alternate_box=[(v*448-(px if i%2==0 else py))/(fw if i%2==0 else fh) for i,v in enumerate(box)]
                alternate=overlap(alternate_box,gt['bbox_xyxy_normalized'])
            area=None if gt['visible'] is not True else (gt['bbox_xyxy_normalized'][2]-gt['bbox_xyxy_normalized'][0])*(gt['bbox_xyxy_normalized'][3]-gt['bbox_xyxy_normalized'][1])
            m={'presence_correct':presence,'bbox_IoU':score,'alternative_unpadded_IoU':alternate,'localization_passed':score is not None and score>=.5 and response['finish_reason']!='length','schema_valid':valid,'false_positive':gt['visible'] is False and visible is True,'truncated':response['finish_reason']=='length','small_positive':area is not None and area<.01,'gt':gt,'kind':item['kind']}
            def close(a,b):
                return a is b if a is None or b is None else abs(a-b)<1e-12
            binding &= row['id']==item['id'] and row['parsed']==value and row['canonical_source_box']==box and (row['schema_error'] is None)==valid
            binding &= row['presence_correct']==presence and close(row['bbox_IoU'],score) and close(row['alternative_unpadded_IoU'],alternate) and row['localization_passed']==m['localization_passed'] and row['small_positive']==m['small_positive'] and row['alternative_unpadded_box']==alternate_box
            measurements.append(m)
        checks[f'{model}_exact_raw_image_prompt_decoding_and_independent_row_scores'] = bool(binding)
        checks[f'{model}_actual_completion_lengths_and_finish_reasons_verified'] = bool(token_finish)
        def summarize(rows):
            definite=[x for x in rows if x['gt']['visible'] is not None];positive=[x for x in definite if x['gt']['visible']];negative=[x for x in definite if not x['gt']['visible']]
            return {'presence_correct':sum(x['presence_correct'] for x in definite),'definite_total':len(definite),'positive_detections':sum(x['presence_correct'] for x in positive),'positive_total':len(positive),'negative_rejections':sum(x['presence_correct'] for x in negative),'negative_total':len(negative),'false_positives':sum(x['false_positive'] for x in negative),'positive_localizations_passed':sum(x['localization_passed'] for x in positive),'positive_localizations_alternative_unpadded':sum(x['alternative_unpadded_IoU'] is not None and x['alternative_unpadded_IoU']>=.5 and not x['truncated'] for x in positive),'schema_valid':sum(x['schema_valid'] for x in rows),'requests':len(rows),'truncated':sum(x['truncated'] for x in rows),'uncertain_fragments':len(rows)-len(definite)}
        expected={'summary':summarize(measurements),'by_kind':{k:summarize([x for x in measurements if x['kind']==k]) for k in ['original','fixed_central_crop']},'by_target':{q:summarize([x for x in measurements if x['gt']['query']==q]) for q in sampling['targets']},'small_positives':summarize([x for x in measurements if x['small_positive']])}
        independent_rows[model]=expected
        checks[f'{model}_all_group_denominators_and_metrics_recomputed'] = all(comparison['models'][model][key]==value for key,value in expected.items())
    checks['legacy_unpadding_secondary_predeclared_never_best_selected'] = 'predeclared alternative' in protocol['coordinate_policy']['internvl4b'] and 'without selecting' in protocol['coordinate_policy']['internvl4b']
    preserved={}
    for name,path,base in [('old_recognition',LAB/'runs/m4_rgb_presence_20261115_v1/audit.json',ROOT),('old_attribution',LAB/'runs/m4_sink_attribution_20261115_v1/audit_v2.json',ROOT),('previous_delivered_comparison',previous/'delivery_receipt.json',previous)]:
        entries=read(path)['artifact_sha256'];bad=[n for n,h in entries.items() if not (base/n).is_file() or sha(base/n)!=h]
        preserved[name]={'files':len(entries),'mismatches':bad}
    checks['all_previous_recorded_artifacts_and_failures_preserved'] = all(not x['mismatches'] for x in preserved.values())
    protected=read(LAB/'environment_audit_20261114.json')['protected_before_sha256']
    checks['12_protected_registration_map_and_task_files_preserved'] = len(protected)==12 and all(sha(ROOT/n)==h for n,h in protected.items())
    frozen={}
    for name,path,sub,count in [('depth_v17','depth_method/candidates/rgbd-v4-target-centered-v17','source',485),('memory_v26','memory-bench/runs/recovery_scheduler_candidate_20261112_v3','source_snapshot',599)]:
        entries=read(ROOT/path/'source_sha256.json');bad=[n for n,h in entries.items() if sha(ROOT/path/sub/n)!=h]
        frozen[name]={'files':len(entries),'expected_files':count,'mismatches':bad}
    checks['485_depth_599_memory_frozen_sources_preserved'] = all(not x['mismatches'] and x['files']==x['expected_files'] for x in frozen.values())
    service=read(LAB/'runs/qwen38_27b_deployment_20261115_v1/service_attempt2.json')
    with urllib.request.urlopen(service['api_base_url']+'/models',timeout=10) as response:
        models=json.load(response)
    checks['qwen_service_remains_healthy'] = any(x['id']==protocol['qwen_model_alias'] for x in models['data'])
    processes={}
    for line in subprocess.check_output(['ps','-eo','pid,ppid,args'],text=True).splitlines()[1:]:
        fields=line.strip().split(None,2)
        if len(fields)==3:processes[int(fields[0])]=(int(fields[1]),fields[2])
    owned={service['pid']}
    while True:
        added={pid for pid,(ppid,_) in processes.items() if ppid in owned}-owned
        if not added:break
        owned.update(added)
    gpu=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid,used_memory','--format=csv,noheader'],text=True)
    active=[{'pid':int(v[0]),'uuid':v[1].strip(),'memory':v[2].strip()} for line in gpu.splitlines() if len(v:=line.split(','))==3 and int(v[0]) in owned]
    checks['qwen_owned_workers_use_only_requested_gpu0_gpu1'] = {x['uuid'] for x in active}==set(UUIDS) and service['environment_overrides']['CUDA_VISIBLE_DEVICES']==','.join(UUIDS)
    capture=read(run/'gpu_during_inference.json');ready=read(run/'internvl_worker/ready.json');stopped=read(run/'internvl_worker/stopped.json')
    checks['baseline_gpu3_provenance_and_owned_worker_stopped_after_72'] = ready['cuda_visible_devices']==capture['owned_baseline_environment']['CUDA_VISIBLE_DEVICES']==BASELINE_GPU and ready['source_sha256']==sha(run/'source_before_inference/newviews_internvl_worker.py') and stopped['processed_requests']==72 and stopped['actions_executed']==0 and capture['owned_baseline_host_pid'] not in processes and (run/'internvl_worker/shutdown').exists()
    gpu2='GPU-be5244a9-8a27-2159-f09c-8633aadcf586'
    checks['unrelated_gpu2_workload_still_present_and_not_selected'] = any('634402' in line and gpu2 in line for line in capture['gpu_processes'].splitlines()) and any('634402' in line and gpu2 in line for line in gpu.splitlines()) and gpu2 not in UUIDS+[BASELINE_GPU]
    checks['static_model_only_experiment_zero_motion_physics_training'] = all(protocol[k]==comparison[k]==0 for k in ['actions','physics_steps','training_runs']) and ready['no_motor_interface'] and all(read(p)['actions_executed']==0 for p in (run/'internvl_worker').glob('response_*.json'))
    if args.audit_attempt > 1:
        first=read(run/'audit_attempt1_review.json')
        checks['first_auditor_count_error_and_failed_audit_preserved'] = sha(run/'audit.json') == first['failed_audit_sha256'] and sha(run/'audit_source/audit_newviews.py') == first['original_auditor_sha256']
    source=run/('audit_source' if args.audit_attempt==1 else f'audit_source_attempt{args.audit_attempt}');source.mkdir(exist_ok=False)
    for name in ['audit_newviews.py','render_newviews.py']:
        shutil.copy2(LAB/'scripts'/name,source/name)
    details.update(prior_artifact_preservation=preserved,frozen_source_preservation=frozen,independent_metrics=independent_rows,active_qwen_workers=active,model_list=models,gpu_after=gpu)
    artifacts={str(p.relative_to(run)):sha(p) for p in sorted(run.rglob('*')) if p.is_file()}
    result={'created_utc':datetime.now(timezone.utc).isoformat(),'audit_attempt':args.audit_attempt,'checks':checks,'passed':sum(checks.values()),'total':len(checks),'all_evidence_integrity_checks_passed':all(checks.values()),'completed_generations':144,'actions':0,'physics_steps':0,'training_runs':0,'recognition_accepted':False,'navigation_accepted':False,'scope':protocol['scope'],'artifact_sha256':artifacts,**details}
    (run/output_name).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'passed':result['passed'],'total':result['total'],'failed':[k for k,v in checks.items() if not v]},indent=2))
    return 0 if all(checks.values()) else 2


if __name__=='__main__':
    raise SystemExit(main())
