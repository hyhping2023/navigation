"""Audit Qwen transport, model decisions, causal native motion and retained failures."""
import argparse
import base64
from datetime import datetime,timezone
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import urllib.request

from PIL import Image,ImageDraw

LAB=Path(__file__).resolve().parents[1];ROOT=LAB.parent


def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def local(name):
    path=Path(name)
    return ROOT/name.removeprefix('/workspace/navigation/') if name.startswith('/workspace/navigation/') else path


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',type=Path,required=True)
    a=p.parse_args();run=a.run_dir.resolve();out=run/'agent_audit.json'
    if out.exists():raise RuntimeError('Do not overwrite audit')
    native=run/'native_attempt3';rt=read(native/'runtime.json');pre=read(run/'preflight/preflight.json')
    checks={};details={}
    source=read(run/'source_sha256.json')
    checks['all_pre_inference_policy_geometry_and_transport_sources_unchanged']=all(sha(LAB/n)==h==sha(run/'source_before_inference'/n) for n,h in source.items())
    checks['native_runtime_matches_prelaunch_snapshot']=sha(LAB/'scripts/check_qwen_agent_runtime.py')==sha(run/'source_before_native/check_qwen_agent_runtime.py')==rt['source_sha256']
    requests=sorted((run/'queue').glob('request_*.json'));responses=sorted((run/'queue').glob('response_*.json'))
    checks['all_requests_completed_once_untruncated']=len(requests)==len(responses)==8+rt['model_calls'] and all(read(p)['status']=='completed' and read(p)['finish_reason']=='stop' for p in responses)
    api_bindings=[]
    for path in responses:
        response=read(path);request_path=path.with_name(path.name.replace('response_','request_',1));request=read(request_path)
        files=[local(n).resolve() for n in request['image_paths']];images=[Image.open(p).convert('RGB') for p in files]
        prompt=request['prompt']
        if len(files)==1:
            raw=files[0].read_bytes();prefix,suffix=prompt.split('<image>')
            content=[{'type':'text','text':prefix},{'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(raw).decode()}},{'type':'text','text':suffix}]
        else:
            sheet=Image.new('RGB',(max(x.width for x in images),sum(x.height+28 for x in images)),'#20232a');draw=ImageDraw.Draw(sheet);top=0
            for i,image in enumerate(images):
                draw.text((8,top+7),f'Image-{i+1}: '+('ENTRY / EARLIER' if i==0 else 'CURRENT / LATEST'),fill='white');sheet.paste(image,(0,top+28));top+=image.height+28
            buffer=io.BytesIO();sheet.save(buffer,format='PNG');raw=buffer.getvalue()
            instruction=('The attached image is a lossless vertical contact sheet of two observations. Image-1 is the top ENTRY panel; Image-2 is the bottom CURRENT panel. They are two times, not two physical rooms. Use the bottom panel for current state.\n')
            content=[{'type':'text','text':instruction},{'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(raw).decode()}},{'type':'text','text':prompt.replace('<image>','[panel in attached contact sheet]')}]
        generation={'max_tokens':640,'temperature':0,'top_p':1,'top_k':-1,'seed':20261115,'chat_template_kwargs':{'enable_thinking':False}}
        body=json.dumps({'model':'qwen3.8-27b-fp8','messages':[{'role':'user','content':content}],**generation}).encode()
        api=response['api_response'];choice=api['choices'][0]
        passed=(sha(request_path)==response['request_sha256'] and request['request_id']==response['request_id'] and
            hashlib.sha256(raw).hexdigest()==response['image_sha256'] and hashlib.sha256(body).hexdigest()==response['api_payload_sha256'] and
            api['model']=='qwen3.8-27b-fp8' and choice['message']['content']==response['raw_response'] and choice['finish_reason']=='stop' and
            response['completion_tokens']==api['usage']['completion_tokens']<=640 and response['generation']==generation)
        passed &= all(sha(p)==binding['sha256'] for p,binding in zip(files,response['image_layout']['sources']))
        api_bindings.append({'request_id':request['request_id'],'passed':bool(passed),'image_sources':[str(p) for p in files],'response_sha256':sha(path)})
    checks['all_actual_API_payloads_image_layouts_and_raw_answers_reconstructed']=all(x['passed'] for x in api_bindings)
    checks['six_counterfactual_proposals_plus_two_identity_cases_pass_without_retry']=pre['all_checks_passed'] and pre['model_calls']==8 and all(pre['checks'].values())
    checks['offline_forward_and_reverse_are_model_choices']=any(x.get('approach_progress') for x in pre['rows']) and any(x.get('uses_reverse_when_too_close') for x in pre['rows'])
    ground=rt['current_view_grounding'];identity=ground['target_identity']
    checks['current_raw_RGB_identity_precedes_candidate_selection']=identity['parsed']['visible'] is True and len(read(run/'queue'/f"request_{identity['response']['request_id']}.json")['image_paths'])==1 and 'candidate' not in identity['prompt'].lower().split('without any candidate rectangles.')[1] and identity['source_frame_id']==ground['source_frame']['frame_id']
    checks['no_ground_truth_setup_or_map_fields_in_model_prompts']=all(not any(key in read(p)['prompt'] for key in ['reference_asset_front_x_m','start_xy','root_pos_w_eval_only','root_quat_xyzw_eval_only','layout.json','cases20.json']) for p in requests)
    turns=rt['decision_probe']['turns'];samples=read(native/'motion_samples.json');segments=rt['segments'];contacts=read(native/'contacts.json')
    checks['all_runtime_checks_pass']=rt['status']=='passed' and all(rt['checks'].values())
    checks['three_fresh_model_decisions_and_no_action_autofill']=len(turns)==3 and all(t['pause']['physics_frozen'] and t['pause']['sim_time_advanced_s']==0 and t['commit']['commit_frame_id']>t['commit']['source_frame_id'] for t in turns) and all(not t.get('request_replay_reaccepted',False) for t in turns) and rt['contract_snapshot']['automatic_continuation_queue']==[]
    checks['motion_actually_progresses_towards_target']=bool(segments) and sum(x['encoder_distance_m'] for x in segments if x['skill']=='translate')>0 and turns[-1].get('post_stop_target',turns[-1]['commit']['target'])['front_clearance_estimate_m'] < turns[0]['context']['target_relative_measurement']['front_clearance_estimate_m']
    checks['requested_distance_is_not_executed_distance_or_arrival']=bool(segments) and all(x['feedback']['goal_status']=='unchanged' and x['feedback']['needs_new_vlm_decision'] and abs(x['feedback']['measured_progress'])<abs(x['feedback']['requested_amount']) for x in segments) and all(t['parsed']['arrival_claim'] is False for t in turns)
    checks['short_term_evidence_and_actual_feedback_return_to_model']=len(turns)>1 and turns[1]['context']['last_action_feedback']==turns[0]['feedback'] and all(len(t['context']['recent_local_trajectory'])>0 and t['context']['target_identity_evidence']['source_frame_id']<=t['commit']['source_frame_id'] for t in turns)
    checks['every_actual_write_has_causal_privileged_lease']=any(any(v!=0 for v in s['wheel_targets_rad_s']) for s in samples) and all(s['motion_gate'] and s['motion_gate']['allowed'] and s['motion_gate']['reason']=='privileged_fixed_setup_diagnostic' for s in samples if any(v!=0 for v in s['wheel_targets_rad_s']))
    checks['no_general_motor_authority_and_no_contacts']=not contacts or not any(x['environment_collision'] for x in contacts)
    checks['no_general_motor_authority_and_no_contacts'] &= all(not t['commit']['general_motor_permission'] and not t['commit']['geometry']['motion_authorized'] for t in turns)
    checks['matching_legacy_causal_and_policy_audits_pass']=read(native/'independent_audit.json')['all_checks_passed'] and read(native/'policy_audit.json')['all_model_proposals_respect_given_geometry']
    failed=read(run/'native_attempt2/runtime.json');failed_samples=read(run/'native_attempt2/motion_samples.json')
    checks['both_initialization_failures_and_zero_wheel_writes_preserved']=(run/'initialization_failure.json').exists() and (run/'renderer_initialization_failure.json').exists() and failed['status']=='runtime_error' and failed['model_calls']==0 and all(all(v==0 for v in s['wheel_targets_rad_s']) for s in failed_samples)
    checks['failed_handoff_fixtures_retained_with_matched_fixture_pass']=(run/'handoff.log').exists() and not read(run/'handoff_v2/handoff.json')['all_checks_passed'] and not read(run/'handoff_current_fixture/handoff.json')['all_checks_passed'] and read(run/'handoff_matched/handoff.json')['all_checks_passed'] and read(run/'motion_gate/motion_gate.json')['all_checks_passed']
    previous={}
    for name in ['qwen38_27b_recognition_20261115_v1','qwen38_newviews_20261115_v1']:
        root=LAB/'runs'/name;receipt=read(root/'delivery_receipt.json');bad=[n for n,h in receipt['artifact_sha256'].items() if sha(root/n)!=h]
        previous[name]={'files':len(receipt['artifact_sha256']),'mismatches':bad}
    old=read(LAB/'runs/vlm_segment_validation_receipt_20261115.json')
    previous['legacy_vlm_segments']={'files':len(old['artifact_sha256']),'mismatches':[n for n,h in old['artifact_sha256'].items() if sha(ROOT/n)!=h]}
    checks['old_VLM_failures_and_both_delivered_Qwen_experiments_unchanged']=all(not v['mismatches'] for v in previous.values())
    protected=read(LAB/'environment_audit_20261114.json')['protected_before_sha256']
    checks['12_protected_files_preserved']=len(protected)==12 and all(sha(ROOT/n)==h for n,h in protected.items())
    frozen={}
    for name,path,sub,count in [('depth_v17','depth_method/candidates/rgbd-v4-target-centered-v17','source',485),('memory_v26','memory-bench/runs/recovery_scheduler_candidate_20261112_v3','source_snapshot',599)]:
        entries=read(ROOT/path/'source_sha256.json');bad=[n for n,h in entries.items() if sha(ROOT/path/sub/n)!=h]
        frozen[name]={'files':len(entries),'mismatches':bad,'expected':count}
    checks['485_depth_599_memory_frozen_sources_unchanged']=all(not v['mismatches'] and v['files']==v['expected'] for v in frozen.values())
    with urllib.request.urlopen('http://127.0.0.1:18527/v1/models',timeout=10) as response:models=json.load(response)
    checks['qwen_service_healthy_left_running']=any(x['id']=='qwen3.8-27b-fp8' for x in models['data'])
    gpu=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid,used_memory','--format=csv,noheader'],text=True)
    checks['owned_relay_stopped_and_gpu3_released']=read(run/'queue/stopped.json')['processed_requests']==len(responses) and 'GPU-c233f62f-c0ae-194d-9d1a-052dd3885fdb' not in gpu
    checks['unrelated_gpu2_workload_remains']=any('634402' in line and 'GPU-be5244a9-8a27-2159-f09c-8633aadcf586' in line for line in gpu.splitlines())
    checks['Qwen_workers_on_GPU0_and_GPU1']=any('3033885' in line and 'GPU-1cd43954' in line for line in gpu.splitlines()) and any('3033886' in line and 'GPU-90b442c6' in line for line in gpu.splitlines())
    checks['no_new_navigation_acceptance_or_training']=rt['navigation_runs']==0 and rt['training_runs']==0
    src=run/'audit_source';src.mkdir(exist_ok=False)
    shutil.copy2(__file__,src/Path(__file__).name)
    details.update(api_request_bindings=api_bindings,previous_preservation=previous,frozen_preservation=frozen,gpu_after=gpu)
    result={'created_utc':datetime.now(timezone.utc).isoformat(),'scope':'bounded Qwen agent integration; no full search, arrival, retreat or general navigation acceptance',
        'checks':checks,'passed':sum(bool(v) for v in checks.values()),'total':len(checks),'all_evidence_checks_passed':all(checks.values()),
        'model_calls':len(responses),'native_model_calls':rt['model_calls'],'physics_steps_successful_attempt':len(samples),
        'physics_steps_failed_attempts':len(failed_samples),'actual_segments':len(segments),'training_runs':0,
        'artifact_sha256':{str(p.relative_to(run)):sha(p) for p in sorted(run.rglob('*')) if p.is_file()},**details}
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'passed':result['passed'],'total':result['total'],'failed':[k for k,v in checks.items() if not v]},indent=2))
    return 0 if all(checks.values()) else 2


if __name__=='__main__':raise SystemExit(main())
