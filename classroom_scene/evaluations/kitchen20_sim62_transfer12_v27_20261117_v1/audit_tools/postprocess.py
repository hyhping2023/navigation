"""Independent actual-run checks after the single authorized native execution."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import time

OUT=Path(__file__).resolve().parents[1]
CASE=OUT/'runs/kitchen20_12'
while not (CASE/'result.json').exists():time.sleep(2)
(OUT/'audit_sources_before.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest()
    for p in (OUT/'audit_tools').glob('*.py')},indent=2)+'\n')

def run(name):
    with (OUT/(name+'.log')).open('w') as log:
        code=subprocess.run([sys.executable,str(OUT/'audit_tools'/(name+'.py'))],
            stdout=log,stderr=subprocess.STDOUT).returncode
    return dict(tool=name,returncode=code)

with ThreadPoolExecutor(max_workers=4) as pool:
    checks=list(pool.map(run,['validate_actual','validate_range','analyze_stop','analyze_near_field','validate_direct_faucet','prepare_evidence']))
if all(q['returncode']==0 for q in checks if q['tool'] in ('analyze_stop','analyze_near_field')):
    checks.append(run('analyze_failure_chain'))
    checks.append(run('transfer_observation_audit'))
rows=list(map(json.loads,(CASE/'decisions.jsonl').open()))
arrivals=[r['observation_sequence'] for r in rows if r['terminal'] and r['status']=='arrived_rgbd_confirmed']
status=dict(passed=all(q['returncode']==0 for q in checks),checks=checks,
    status='awaiting_independent_arrival_RGB_review' if arrivals else 'checks_finished_no_controller_arrivals',
    arrival_sequences=arrivals)
(OUT/'postprocess_status.json').write_text(json.dumps(status,indent=2)+'\n')
print(json.dumps(status),flush=True)
