from pathlib import Path
import json,time,subprocess,os
H=Path(__file__).resolve().parent;R=H.parents[2];PY=R/'our_method/.venv/bin/python'
try:
 while not (H/'all_trial_audits_complete.json').exists():
  if (H/'audit_failure.json').exists():raise RuntimeError((H/'audit_failure.json').read_text())
  p=H/'series_status.json'
  if p.exists() and json.loads(p.read_text()).get('phase')=='failed':raise RuntimeError('Native stability series failed; do not claim supplementary acceptance')
  time.sleep(10)
 for name in ['audit_executed_entry','audit_extent_projection','audit_arrival_region']:
  with (H/(name+'.log')).open('w') as log:
   subprocess.run([str(PY),str(H/(name+'.py'))],cwd=R,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'),stdout=log,stderr=subprocess.STDOUT,check=True)
 (H/'supplementary_audits_ready.json').write_text(json.dumps(dict(passed=True,actual_entry_and_source_projection=True,manual_review_still_required=True),indent=2)+'\n')
except Exception as e:
 (H/'supplementary_audit_failure.json').write_text(json.dumps(dict(passed=False,error=repr(e)),indent=2)+'\n');raise
