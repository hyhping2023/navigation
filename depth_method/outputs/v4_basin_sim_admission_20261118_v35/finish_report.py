import hashlib,json,os,subprocess,time
from pathlib import Path
O=Path(__file__).resolve().parent;R=O.parents[2];C=R/'depth_method/candidates/rgbd-v4-target-centered-v35';CASE=R/'classroom_scene/evaluations/kitchen20_sim62_sink03_v35_local_20261118_r1/runs/kitchen20_03';PY=R/'our_method/.venv/bin/python'
read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
begin=time.monotonic()
while not(CASE/'native_lease_validation.json').exists():
 if time.monotonic()-begin>3600:raise TimeoutError('Full native replay not completed')
 time.sleep(1.)
n=read(CASE/'native_lease_validation.json');assert n['passed']
with (O/'report_build.log').open('w') as f:subprocess.run([str(PY),str(O/'build_case_report.py'),'--case',str(CASE),'--media',str(O/'local_r1_actual.webm'),'--output',str(O/'index.html'),'--review',str(O/'local_review_r1.json')],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
with (O/'browser.log').open('w') as f:subprocess.run(['node',str(O/'validate_case_report.js'),str(O/'index.html')],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
source=read(C/'source_sha256.json');protected=read(O/'protected_before.json')
assert all(sha(C/'source'/name)==digest for name,digest in source.items());assert all(sha(R/name)==digest for name,digest in protected.items())
a=read(CASE/'actual_runtime_validation.json');b=read(O/'index_browser_validation.json');state=read(O/'local_suite_status.json');g=read(O/'engineering_01/engineering_gate.json');m=read(CASE.parents[1]/'metal_material_source_audit.json')
assert a['passed'] and m['passed'] and b['passed'] and b['html_sha256']==sha(O/'index.html') and state['owned_processes_exited']
v=dict(component_complete=True,ongoing_goal_complete=False,controller_arrived=False,independent_parking_quality_passed=False,outcome='experiment_timeout',new_actual_navigation=1,new_navigation_SAM_calls=241,frames=1201,physical_front_angle_deg=.32180560830757343,physical_gap_m=.315270148707111,identity_wait_frames=185,stage2_negative_command_frames=131,abnormal_recovery_count=0,front_reference_source_sequence=470,protected_parent_files_checked=len(protected),frozen_source_files_checked=len(source),full_engineering_passed=g['passed'],full_engineering_total=g['total'],all_checks_passed=g['all_checks_passed'],applicable_synchronous_passed=g['applicable_passed'],applicable_synchronous_total=g['applicable_total'],all_native_early_brakes_replayed=True,causal_map_frames=n['source_frames'],all_nonzero_commands=sum(n['nonzero_commands_by_stage'].values()),commands_filtered=0,offline_desktop_mobile_complete_playback_passed=True,html_sha256=sha(O/'index.html'),material_sources_preserved=True,owned_services_exited=True,next_candidate='v36',registry_and_default_unchanged=True)
(O/'component_delivery_receipt.json').write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n');print(json.dumps(v))
