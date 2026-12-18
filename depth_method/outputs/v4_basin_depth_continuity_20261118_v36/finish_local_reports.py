"""Publish each report only after its actual review and independent checks pass."""
import hashlib,json,os,subprocess,time
from pathlib import Path
O=Path(__file__).resolve().parent;R=O.parents[2];PY=R/'our_method/.venv/bin/python';env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1');done={}
read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def save():
 (O/'local_reports_status.json').write_text(json.dumps(dict(status='complete' if len(done)==3 else 'waiting_verified_cases',reports=done),ensure_ascii=False,indent=2)+'\n')
while len(done)<3:
 state=read(O/'local_suite_status.json')
 for a in state['attempts']:
  i=a['index'];case=R/a['case'];review=O/f'local_review_r{i}.json';media=O/f'local_r{i}_actual.webm'
  required=[case/'result.json',case/'native_lease_validation.json',case/'actual_runtime_validation.json',case/'depth_continuity_validation.json',case.parents[1]/'metal_material_source_audit.json',review,media.with_suffix('.validation.json'),media]
  if str(i) in done or not all(p.exists() for p in required):continue
  for p in [case/'native_lease_validation.json',case/'actual_runtime_validation.json',case/'depth_continuity_validation.json',case.parents[1]/'metal_material_source_audit.json',media.with_suffix('.validation.json')]:assert read(p)['passed'],str(p)
  assert read(review)['result_sha256']==sha(case/'result.json')
  output=O/f'local_r{i}.html'
  with (O/f'report_r{i}.log').open('w') as f:subprocess.run([str(PY),str(O/'build_case_report.py'),'--case',str(case),'--media',str(media),'--output',str(output),'--review',str(review)],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
  with (O/f'browser_r{i}.log').open('w') as f:subprocess.run(['node',str(O/'validate_case_report.js'),str(output)],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
  browser=read(O/f'local_r{i}_browser_validation.json');assert browser['passed'] and browser['html_sha256']==sha(output)
  done[str(i)]=dict(html=str(output.relative_to(R)),html_sha256=sha(output),actual_quality_passed=read(review)['passed'],all_independent_checks_passed=True,offline_desktop_mobile_playback_passed=True);save()
 save()
 if state['status'] in ('local_navigation_failed','local_independent_review_failed','infrastructure_or_admission_failed'):break
 time.sleep(1.)
print(json.dumps(dict(completed_reports=done),ensure_ascii=False))
