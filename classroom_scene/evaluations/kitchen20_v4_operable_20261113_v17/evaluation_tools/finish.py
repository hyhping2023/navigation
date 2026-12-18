"""Wait for actual results, then audit and export embedded media."""
from pathlib import Path
import json,os,subprocess,sys,time
OUT=Path(__file__).resolve().parents[1];ROOT=OUT.parents[2]
env=dict(os.environ,TMPDIR='/dev/shm',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
began=time.monotonic();status=[]
while True:
    p=OUT/'execution_status.json'
    if p.exists() and json.loads(p.read_text())['status']=='finished':break
    if time.monotonic()-began>14400:raise TimeoutError('Native batch not completed')
    time.sleep(5)
def run(name,args):
    with (OUT/(name+'.log')).open('w') as log:
        r=subprocess.run(args,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
    status.append(dict(step=name,returncode=r.returncode))
    (OUT/'post_run_steps.json').write_text(json.dumps(status,indent=2)+'\n')
    print(name,r.returncode,flush=True)
    return r.returncode
while not (OUT/'VISIBLE_REVIEWS_COMPLETE').exists():time.sleep(5)
for name,script,args in [('audit','audit.py',['--output',str(OUT)]),
    ('summarize','summarize.py',['--output',str(OUT)]),('v4_validation','validate_v4.py',[]),('diagnosis','diagnose.py',[]),
    ('coverage','coverage.py',[]),('staging_audit','staging_audit.py',[]),('report','report.py',['--output',str(OUT)])]:
    if run(name,[sys.executable,str(OUT/'evaluation_tools'/script),*args]):raise RuntimeError('Post-run step failed: '+name)
if run('browser',['node',str(OUT/'evaluation_tools/check_report.cjs'),str(OUT)]):raise RuntimeError('Browser validation failed')
while not (OUT/'REGISTRATION_READY').exists():time.sleep(5)
if run('finalize',[sys.executable,str(OUT/'evaluation_tools/finalize.py')]):raise RuntimeError('Registration failed')
