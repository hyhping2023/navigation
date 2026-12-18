"""Build actual continuous-case evidence after result; no experiment execution."""
import json,os,shlex,subprocess,time
from pathlib import Path
O=Path(__file__).resolve().parent;R=O.parents[2];PY=R/'our_method/.venv/bin/python';CASE=R/'classroom_scene/evaluations/kitchen20_sim62_transfer12_v36_20261118_v1/runs/kitchen20_12';env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1');jobs={};streams=[]
def start(name,command):
 f=(O/f'continuous_{name}.log').open('w');streams.append(f);jobs[name]=subprocess.Popen(command,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
while not(CASE/'result.json').exists():
 status=O/'continuous_status.json'
 if status.exists() and json.loads(status.read_text())['status']=='failed_or_infrastructure_issue':raise RuntimeError('Continuous launcher terminal without result; no automatic retry')
 time.sleep(1.)
start('runtime_audit',[str(PY),str(O/'audit_actual_case.py'),'--case',str(CASE)])
start('native_lease_audit',[str(PY),str(O/'audit_native_leases.py'),'--case',str(CASE),'--output',str(CASE/'native_lease_validation.json')])
start('media',[str(PY),str(O.with_name('v4_basin_optimization_20261117_v29')/'build_actual_media.py'),'--case',str(CASE),'--output',str(O/'continuous_actual.webm'),'--label','ACTUAL v36 / original case12 board-to-sink'])
start('material_audit',['docker','exec','--user','ubuntu','-e','PYTHONDONTWRITEBYTECODE=1','team-gpu7','bash','-c','source /home/ubuntu/isaaclab3-sim62.env\nexec '+shlex.join(['/home/ubuntu/envs/isaaclab3-sim6.2/bin/python',str(R/'depth_method/compat/isaaclab3_sim62/audit_scene.py'),'--output',str(CASE.parents[1])])])
while True:
 report=dict(status='running' if any(p.poll() is None for p in jobs.values()) else 'complete',jobs={n:dict(pid=p.pid,returncode=p.poll()) for n,p in jobs.items()})
 if report['status']=='complete':report['passed']=all(p.returncode==0 for p in jobs.values())
 (O/'continuous_artifacts_status.json').write_text(json.dumps(report,indent=2)+'\n')
 if report['status']=='complete':break
 time.sleep(1.)
for f in streams:f.close()
assert report['passed'],report
