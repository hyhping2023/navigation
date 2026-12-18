from pathlib import Path
import hashlib,json,os,subprocess,time
OUT=Path(__file__).resolve().parents[1];ROOT=OUT.parents[2]
PARENT=OUT.with_name('kitchen20_v4_operable_20261113_v15_stability')
C=ROOT/'depth_method/candidates/rgbd-v4-target-centered-v16'
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
began=time.monotonic()
while not (PARENT/'registration_receipt.json').exists():
    if time.monotonic()-began>1800:raise TimeoutError('Parent cohort registration unfinished')
    time.sleep(5)
assert read(PARENT/'registration_receipt.json')['passed']
assert read(PARENT/'stability_summary.json')['new_task_successes']==2
gate=read(OUT/'engineering/engineering_gate.json')
hashes=read(C/'source_sha256.json')
assert gate['all_checks_passed'] and gate['total']==gate['passed']==2268 and gate['source_sha256']==hashes
assert all(sha(C/'source'/n)==v for n,v in hashes.items())
selection=ROOT/'depth_method/v4_development_selection.json'
write(OUT/'parent_selection_before_transition.json',read(selection))
write(OUT/'scene_registration_before_transition.json',read(ROOT/'classroom_scene/current_evaluation.json'))
new=dict(generation='rgbd-v4',candidate='rgbd-v4-target-centered-dev-v16',
    entry='depth_method/candidates/rgbd-v4-target-centered-v16/run.py',
    parent_revision='rgbd-v4-target-centered-dev-v15',
    status='development_engineering_passed_native_pending',
    source_files=len(hashes),source_manifest_sha256=sha(C/'source_sha256.json'),
    arrival_protocol='workarea_front_aligned_v1',report_directory=str(OUT.relative_to(ROOT)),
    default_release_changed=False,original_scores_preserved=True,
    map_geometric_rule_changed=False,map_temporal_policy_changed=False,
    identity_refresh_contract_changed=False,actual_navigation_runs=0,completed_navigation_results=0,
    engineering_checks_total=2268,engineering_checks_passed=2268,all_engineering_checks_passed=True,
    synchronous_applicable_checks_passed=2264,real_time_accepted=False,hardware_accepted=False,
    parent_report=str(PARENT.relative_to(ROOT))+'/index.html')
write(selection,new)
plan=read(OUT/'experiment_plan.json')
plan['current_scene_selection_sha256']=sha(ROOT/'classroom_scene/current_evaluation.json')
write(OUT/'experiment_plan.json',plan)
env=dict(os.environ,TMPDIR='/dev/shm',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
python=ROOT/'our_method/.venv/bin/python'
print('Parent cohort registered; selected frozen dev-v16, preparing same case12.',flush=True)
subprocess.run([str(python),str(C/'batch.py'),'--mode','prepare','--output',str(OUT)],cwd=ROOT,env=env,check=True)
print('Preparation complete; executing one preregistered native run.',flush=True)
subprocess.run([str(python),str(C/'gate_and_run.py'),'--output',str(OUT)],cwd=ROOT,env=env,check=True)
