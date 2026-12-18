"""Run unchanged supplementary predicates on trial1early; never aggregate acceptance."""
from pathlib import Path
import json,subprocess,os,hashlib,sys,time
H=Path(__file__).resolve().parent;R=H.parents[2]
while not (H/'run_01/validation_final.json').exists():
 if (H/'audit_failure.json').exists():raise RuntimeError('Raw causal validation failed')
 time.sleep(5)
assert json.loads((H/'run_01/validation_final.json').read_text())['passed']
records=[]
for name,output in [('audit_executed_entry','executed_entry_audit'),('audit_extent_projection','extent_projection_audit'),('audit_arrival_region','arrival_region_audit')]:
 original=H/(name+'.py');s=original.read_text();assert s.count('for i in [1,2,3]:')==1
 code=s.replace('for i in [1,2,3]:','for i in [1]:').replace(output+'.json','trial01_'+output+'.json')
 with (H/('trial01_'+name+'.log')).open('w') as log:
  subprocess.run([sys.executable,'-c',"__file__="+repr(str(original))+";exec(compile("+repr(code)+","+repr(str(original))+",'exec'))"],cwd=R,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'),stdout=log,stderr=subprocess.STDOUT,check=True)
 records.append(dict(original_script=name,original_script_sha256=hashlib.sha256(original.read_bytes()).hexdigest(),scope_change='Only trial1, separate output path; unchanged assertions and geometry thresholds',output='trial01_'+output+'.json'))
(H/'trial01_supplementary_preview.json').write_text(json.dumps(dict(passed=True,records=records,completed_trials=1,preview_only_not_three_trial_acceptance=True),indent=2)+'\n')
print(json.dumps(dict(passed=True,completed_trials=1,preview_only=True)))
