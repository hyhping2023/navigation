"""Build audited actual artifacts after each result exists; never changes policy."""
import json,os,shlex,subprocess,time
from pathlib import Path
O=Path(__file__).resolve().parent;R=O.parents[2];PY=R/'our_method/.venv/bin/python';env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
read=lambda p:json.loads(p.read_text());jobs={};streams=[]
def start(key,command,log):
 f=log.open('w');streams.append(f);jobs[key]=subprocess.Popen(command,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
while True:
 state=read(O/'local_suite_status.json')
 for attempt in state['attempts']:
  index=attempt['index'];case=R/attempt['case'];evaluation=case.parents[1]
  if not(case/'result.json').exists():continue
  if (index,'runtime') not in jobs:start((index,'runtime'),[str(PY),str(O/'audit_actual_case.py'),'--case',str(case)],O/f'runtime_audit_r{index}.log')
  if (index,'media') not in jobs:start((index,'media'),[str(PY),str(O.with_name('v4_basin_optimization_20261117_v29')/'build_actual_media.py'),'--case',str(case),'--output',str(O/f'local_r{index}_actual.webm'),'--label',f'ACTUAL v36 / case03 repeat{index}'],O/f'media_r{index}.log')
  if (index,'material') not in jobs:
   script=R/'depth_method/compat/isaaclab3_sim62/audit_scene.py'
   cmd=['docker','exec','--user','ubuntu','-e','PYTHONDONTWRITEBYTECODE=1','team-gpu7','bash','-c','source /home/ubuntu/isaaclab3-sim62.env\nexec '+shlex.join(['/home/ubuntu/envs/isaaclab3-sim6.2/bin/python',str(script),'--output',str(evaluation)])]
   start((index,'material'),cmd,O/f'material_audit_r{index}.log')
 report=dict(status='running',processes={str(k):dict(pid=p.pid,returncode=p.poll()) for k,p in jobs.items()})
 (O/'artifacts_status.json').write_text(json.dumps(report,indent=2)+'\n')
 finished=state['status'] in ('three_controller_arrivals_pending_independent_audit','local_navigation_failed','local_independent_review_failed','infrastructure_or_admission_failed')
 if finished and all(p.poll() is not None for p in jobs.values()):break
 time.sleep(1.)
report.update(status='complete',passed=bool(jobs) and all(p.returncode==0 for p in jobs.values()));(O/'artifacts_status.json').write_text(json.dumps(report,indent=2)+'\n')
for f in streams:f.close()
