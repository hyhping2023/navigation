"""Start one independent lease replay for every completed local execution."""
import json,os,subprocess,time
from pathlib import Path
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2]
env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
started={};streams=[]
def write(v):(OUT/'audit_status.json').write_text(json.dumps(v,indent=2)+'\n')
try:
    while True:
        s=json.loads((OUT/'local_suite_status.json').read_text())
        for attempt in s['attempts']:
            index=attempt['index'];case=ROOT/attempt['case']
            if index in started or not (case/'result.json').exists():continue
            stream=(OUT/f'lease_audit_r{index}.log').open('w');streams.append(stream)
            dest=case/'native_lease_validation.json'
            p=subprocess.Popen([str(ROOT/'our_method/.venv/bin/python'),str(OUT/'audit_native_leases.py'),
                '--case',str(case),'--output',str(dest)],env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            started[index]=(p,dest)
        write(dict(status='running',processes={i:dict(pid=p.pid,returncode=p.poll(),output=str(dest.relative_to(ROOT))) for i,(p,dest) in started.items()}))
        finished=s['status'] in ('three_controller_arrivals_pending_independent_audit','local_navigation_failed','local_independent_review_failed','infrastructure_or_admission_failed')
        if finished and all(p.poll() is not None for p,dest in started.values()):break
        time.sleep(1.)
    results={i:dict(returncode=p.returncode,report=json.loads(dest.read_text()) if dest.exists() else None) for i,(p,dest) in started.items()}
    write(dict(completed=True,results=results,passed=bool(results) and all(r['returncode']==0 and r['report']['passed'] for r in results.values())))
finally:
    for stream in streams:stream.close()
