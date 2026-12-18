"""Launch the authorized continuous experiment only after full local evidence."""
import json,os,subprocess,time
from pathlib import Path
O=Path(__file__).resolve().parent;R=O.parents[2];PY=R/'our_method/.venv/bin/python';env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
read=lambda p:json.loads(p.read_text())
def save(status,**extra):(O/'continuous_admission_status.json').write_text(json.dumps(dict(status=status,**extra),ensure_ascii=False,indent=2)+'\n')
save('waiting_full_local_evidence')
while True:
 state=read(O/'local_suite_status.json');ready=len(state['attempts'])==3 and state.get('owned_processes_exited')
 for i in (1,2,3):
  case=R/f'classroom_scene/evaluations/kitchen20_sim62_sink03_v36_local_20261118_r{i}/runs/kitchen20_03'
  for p in [O/f'local_review_r{i}.json',case/'actual_runtime_validation.json',case/'native_lease_validation.json',case/'depth_continuity_validation.json',case/'visual_source_validation.json']:
   if not p.exists():ready=False;continue
   if not read(p)['passed']:raise RuntimeError('Local evidence failed: '+str(p))
 reports=O/'local_reports_status.json'
 ready=ready and reports.exists() and read(reports)['status']=='complete'
 if ready:break
 if state['status'] in ('local_navigation_failed','local_independent_review_failed','infrastructure_or_admission_failed'):raise RuntimeError('Local suite terminal without acceptance')
 time.sleep(1.)
with (O/'local_stability_validation.log').open('w') as f:subprocess.run([str(PY),str(O/'validate_local_stability.py')],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
assert read(O/'local_stability_validation.json')['passed'];save('local_stability_passed_starting_original_case12')
with (O/'continuous_launch.log').open('w') as f:subprocess.run([str(PY),str(O/'run_continuous.py')],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
save('continuous_run_finished_pending_independent_checks',continuous_status=read(O/'continuous_status.json')['status'])
