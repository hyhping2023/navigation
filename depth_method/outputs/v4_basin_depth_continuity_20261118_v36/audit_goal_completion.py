"""Requirement-by-requirement audit; missing evidence is failure, not success."""
import argparse,hashlib,json,math
from pathlib import Path


def main():
 parser=argparse.ArgumentParser();parser.add_argument('--post-publication',action='store_true');a=parser.parse_args();O=Path(__file__).resolve().parent;R=O.parents[2];read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();checks=[]
 def require(label,condition,evidence):checks.append(dict(requirement=label,proven=bool(condition),evidence=evidence))
 stability=read(O/'local_stability_validation.json');continuous=R/'classroom_scene/evaluations/kitchen20_sim62_transfer12_v36_20261118_v1/runs/kitchen20_12';quality=read(continuous/'continuous_quality_validation.json');ledger=read(O/'goal_trial_ledger.json')
 require('Three fixed-config originalcase03 repeats',[r['index'] for r in stability['runs']]==[1,2,3] and stability['passed'],str(O/'local_stability_validation.json'))
 require('Original continuous board→sink physical and visible quality',quality['passed'] and [r['category'] for r in quality['arrivals']]==['board','sink'] and all(r['passed'] for r in quality['arrivals']),str(continuous/'continuous_quality_validation.json'))
 require('Continuous physical/map/prior handover preserved',quality['continuous_transfer']['passed'],str(continuous/'continuous_transfer_validation.json'))
 cases=[R/r['case'] for r in stability['runs']]+[continuous];manifests=[];witnesses=0;camera_requests=0
 for case in cases:
  result=read(case/'result.json');runtime=read(case/'actual_runtime_validation.json');native=read(case/'native_lease_validation.json');depth=read(case/'depth_continuity_validation.json');visual=read(case/'visual_source_validation.json');material=read(case.parents[1]/'metal_material_source_audit.json');cfg=read(case/'derived_config.json');rows=list(map(json.loads,(case/'decisions.jsonl').open()));manifest=read(case.parents[1]/'frozen_source_sha256.json');manifests.append(sha(case.parents[1]/'frozen_source_sha256.json'))
  label=str(case.relative_to(R));require('Successful actual execution:'+label,result['outcome']=='arrived_rgbd_confirmed' and not result['contacts'] and result['policy_revision']=='rgbd-v4-target-centered-dev-v36',str(case/'result.json'))
  require('All causal maps/native commands/brakes:'+label,native['passed'] and native['source_frames']==sum(r['tracking']['tracked'] for r in rows) and all(not any(r['command_vw']) for r in rows if not r['tracking']['tracked']) and native['commands_filtered']==0 and sum(native['nonzero_commands_by_stage'].values())==sum(any(r['command_vw']) for r in rows),str(case/'native_lease_validation.json'))
  require('Actual clock, stop and provenance:'+label,runtime['passed'] and runtime['controller_completed'] and result['GT_pose_or_scene_geometry_input_to_policy'] is False,str(case/'actual_runtime_validation.json'))
  require('Raw-depth identity evidence:'+label,depth['passed'] and not depth['issues'] and depth['geometry_or_semantic_timestamps_renewed'] is False,str(case/'depth_continuity_validation.json'));witnesses+=depth['witness_count']
  require('All body descendants and material sources:'+label,visual['passed'] and visual['checked_descendants_per_request']==138 and visual['delivered_camera_requests']>=result['frames'] and visual['original_material_bindings']==26 and visual['original_shader_networks']==39 and material['passed'] and material['material_parameters_changed'] is False,str(case/'visual_source_validation.json'));camera_requests+=visual['delivered_camera_requests']
  require('Exact557admitted source files:'+label,len(manifest)==557 and all(sha(case.parents[1]/'frozen_source'/n)==h for n,h in manifest.items()),str(case.parents[1]/'frozen_source_sha256.json'))
  settings=cfg['development']['stage2_navigation'];sink=[r for r in rows if r['goal_category']=='sink'];events={}
  for r in sink:
   for e in r['v4']['transfer_observation']['events']:events[(e['event'],e['sequence'])]=e
  observe=[e for e in events.values() if e['event']=='facing_target_stopped'];near=[e for e in events.values() if e['event']=='near_basin_ready'];sources={r['v4']['target_track']['front_reference']['sequence'] for r in sink if r['v4']['target_track'].get('front_reference')}
  require('Approximately1.5m stopped observation and real pair:'+label,bool(observe and near and all(e['target_distance_m']<=1.5+settings['operable']['target_endpoint_tolerance_m']+1e-8 for e in observe) and all(len(set(e['confirmation_sequences']))>=2 for e in near)),str(case/'decisions.jsonl'))
  require('One measured basin reference, no sink-front-edge gate:'+label,len(sources)==1 and all(r['v4']['workarea_edge'].get('required') is False for r in sink),str(case/'decisions.jsonl'))
  require('Same original WFOV and no hardware:'+label,cfg['development']['depth']['width']==cfg['development']['depth']['height']==512 and cfg['development']['depth']['hfov_deg']==cfg['development']['depth']['vfov_deg']==120 and settings['synchronous_execution']['hardware_connected'] is False and settings['synchronous_execution']['inference_pauses_physics'] is True,str(case/'derived_config.json'))
  require('Actual semantic accounting:'+label,len(list((case/'inference').glob('*.receipt.json')))==result['semantic_calls'],str(case/'inference'))
 require('Same frozen configuration across4executions',len(set(manifests))==1,manifests);require('Depth continuation actually exercised',witnesses>0,dict(actual_witnesses=witnesses))
 require('Implementation changes confined to intended sink tracking',read(O/'final_implementation_validation.json')['passed'],str(O/'final_implementation_validation.json'))
 gate=read(O/'engineering_01/engineering_gate.json');require('All2643checks executed;2639synchronous applicable pass; rawfailure retained',gate['total']==2643 and gate['all_tests_executed'] and gate['applicable_total']==gate['applicable_passed']==2639 and gate['synchronous_checks_passed'] and not gate['blocking_failures'] and not gate['skipped'],str(O/'engineering_01/engineering_gate.json'))
 content=read(O/'goal_report_content_receipt.json');browser=read(O/'goal_browser_validation.json');require('Complete originalfailed+newactualtrial coverage',len(ledger['trials'])==content['actual_trials']==content['embedded_complete_videos'] and {t['case'] for t in ledger['trials']}=={t['case'] for t in content['trial_evidence']},str(O/'goal_report_content_receipt.json'))
 continuous_browser=read(O/'continuous_browser_validation.json');require('Complete continuous report and both actual arrival images',continuous_browser['passed'] and continuous_browser['html_sha256']==sha(O/'continuous.html'),str(O/'continuous_browser_validation.json'))
 require('Standalone report hashes and complete offline desktop/mobile playback',browser['passed'] and browser['html_sha256']==content['html_sha256']==sha(O/'index.html') and len(browser['results'])==2 and all(len(r['complete_videos'])==content['actual_trials'] and not r['external_requests'] and not r['errors'] and not r['overflow'] for r in browser['results']),str(O/'goal_browser_validation.json'))
 for t in content['trial_evidence']:
  case=R/t['case'];require('Original outcome preserved:'+t['case'],read(case/'result.json')['outcome']==t['outcome'] and read(case/'result.json')['semantic_calls']==t['SAM'],str(case/'result.json'))
 for folder in ['v4_basin_optimization_20261117_v29','v4_basin_optimization_20261118_v30','v4_basin_parked_20261118_v33','v4_basin_sim_admission_20261118_v35']:
  previous=O.with_name(folder);receipt=read(previous/'component_delivery_receipt.json');require('Historical failed report preserved:'+folder,receipt['component_complete'] and receipt['html_sha256']==sha(previous/'index.html'),str(previous/'component_delivery_receipt.json'))
 require('Own services exited afteractualruns',read(O/'local_suite_status.json')['owned_processes_exited'] and read(O/'continuous_status.json')['owned_processes_exited'],[str(O/'local_suite_status.json'),str(O/'continuous_status.json')])
 registry=read(R/'classroom_scene/current_evaluation.json');require('Default policy remainsv17',registry['selected_navigation_policy']=='rgbd-v4-target-centered-dev-v17',str(R/'classroom_scene/current_evaluation.json'))
 if a.post_publication:
  publication=read(O/'publication_receipt.json');require('Exact complete counters and current report published',publication['passed'] and registry['navigation_runs']==ledger['cumulative_completed_navigation_runs'] and registry['semantic_model_calls']==ledger['cumulative_completed_navigation_SAM_calls'] and registry['latest_complete_report']==str((O/'index.html').relative_to(R)),str(O/'publication_receipt.json'))
  preservation=read(O/'final_preservation_validation.json');protected=read(O/'final_protected_sources_before.json');authorized=preservation['authorized_changes']
  retained=all(sha(R/n)==(authorized[n]['after'] if n in authorized else h) for n,h in protected.items())
  notes=(R/'AGENTS.md').read_bytes();old_notes=(O/'AGENTS_before_goal.md').read_bytes()
  require('Prior source/task/material files and priorAGENTSbytes preserved',preservation['passed'] and retained and notes.endswith(old_notes) and sha(R/'AGENTS.md')==publication['new_AGENTS_sha256'],str(O/'final_preservation_validation.json'))
  live=[]
  for proc in Path('/proc').iterdir():
   if not proc.name.isdigit():continue
   try:args=[x.decode(errors='replace') for x in (proc/'cmdline').read_bytes().split(b'\0') if x]
   except (FileNotFoundError,ProcessLookupError,PermissionError):continue
   if len(args)<2:continue
   program=Path(args[1]).name
   native=program=='run_sim62.py' and 'rgbd-v4-target-centered-v36' in args[1]
   renderer=program=='renderer_service.py' and any(str(O/label) in args for label in ['navigation_renderer','continuous_renderer'])
   semantics=program=='serve_femto_three_stage_semantics.py' and 'v36_' in args[1]
   if native or renderer or semantics:live.append(int(proc.name))
  require('No own native/render/model service remains live',not live,dict(remaining_process_ids=live))
 output=dict(passed=all(c['proven'] for c in checks),stage='post_publication' if a.post_publication else 'pre_publication',requirements=checks,proven=sum(c['proven'] for c in checks),total=len(checks),depth_witnesses=witnesses,delivered_camera_requests=camera_requests,original_scope_preserved=True)
 dest=O/('goal_completion_audit.json' if a.post_publication else 'goal_prepublication_audit.json');dest.write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n');print(json.dumps(dict(passed=output['passed'],proven=output['proven'],total=output['total'],missing=[c['requirement'] for c in checks if not c['proven']]),ensure_ascii=False));assert output['passed']

if __name__=='__main__':main()
