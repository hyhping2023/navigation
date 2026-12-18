"""Give the frozen lease auditor an atomic view of the native process's progress file."""
import json
import os
from pathlib import Path
import subprocess
import time

out=Path(__file__).resolve().parent
root=out.parents[2]
case=out/'trial/runs/kitchen20_12'
stable=out/'audit_progress.json'
def mirror():
    try: current=json.loads((case/'progress.json').read_bytes())
    except (ValueError,FileNotFoundError): return False
    tmp=stable.with_suffix('.tmp')
    tmp.write_text(json.dumps(current))
    tmp.replace(stable)
    return True
while not (case/'decisions.jsonl').exists() or not mirror():
    if (case/'failure.json').exists(): raise SystemExit(1)
    time.sleep(2)
args=[str(root/'our_method/.venv/bin/python'),str(out.with_name('v4_three_goal_20261118_v38_guarded_offset')/'audit_native_leases.py'),
      '--case',str(case),'--output',str(case/'native_lease_validation.json'),'--follow-status',str(stable)]
with (out/'lease.log').open('w') as log:
    process=subprocess.Popen(args,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1'),stdout=log,stderr=log)
    while process.poll() is None:
        mirror()
        time.sleep(.7)
    raise SystemExit(process.returncode)
