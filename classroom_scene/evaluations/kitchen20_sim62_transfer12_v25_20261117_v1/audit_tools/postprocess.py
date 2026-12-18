"""Run independent read-only audits after the one authorized navigation ends."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json, os, subprocess, sys, time, hashlib
OUT=Path(__file__).resolve().parents[1];CASE=OUT/'runs/kitchen20_12'
read=lambda p:json.loads(p.read_text())
def write(name,value):(OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
while not (CASE/'result.json').exists():time.sleep(2)
write('audit_sources_before.json',{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (OUT/'audit_tools').glob('*.py')})
def run(name,extra=()):
 with (OUT/(name+'.log')).open('w') as log:
  r=subprocess.run([sys.executable,str(OUT/'audit_tools'/(name+'.py')),*extra],stdout=log,stderr=subprocess.STDOUT)
 return dict(tool=name,returncode=r.returncode)
with ThreadPoolExecutor(max_workers=4) as pool:
 results=list(pool.map(run,['validate_actual','validate_range','analyze_stop','analyze_near_field']))
write('postprocess_status.json',dict(status='independent_checks_finished',checks=results))
if all(r['returncode']==0 for r in results if r['tool'] in ('analyze_stop','analyze_near_field')):
 results.append(run('analyze_failure_chain'))
rows=list(map(json.loads,(CASE/'decisions.jsonl').open()))
arrivals=[r for r in rows if r['terminal'] and r['status']=='arrived_rgbd_confirmed']
if not arrivals:
 write('visible_target_reviews.json',dict(complete=True,scope='No controller arrival in this actual run; no image scored as a successful arrival.',reviews=[]))
 results.append(run('score_v25',['--output',str(OUT)]))
write('postprocess_status.json',dict(status='complete' if not arrivals else 'awaiting_manual_arrival_RGB_review',checks=results,arrival_sequences=[r['observation_sequence'] for r in arrivals]))
print(json.dumps(read(OUT/'postprocess_status.json')),flush=True)
