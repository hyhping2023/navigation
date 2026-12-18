import hashlib,json
from pathlib import Path
O=Path(__file__).resolve().parent;R=O.parents[2];read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();protected={};conflicts=[]
ledger=read(O/'goal_trial_ledger.json')
for t in ledger['trials']:
 p=R/t['case'];data=read(p.parents[1]/'protected_before.json')
 for n,h in data.items():
  if n in protected and protected[n]!=h:conflicts.append(n)
  protected[n]=h
for folder in ['v4_basin_optimization_20261117_v29','v4_basin_optimization_20261118_v30','v4_basin_parked_20261118_v33','v4_basin_sim_admission_20261118_v35','v4_basin_depth_continuity_20261118_v36']:
 for n,h in read(O.with_name(folder)/'protected_before.json').items():
  if n in protected and protected[n]!=h:conflicts.append(n)
  protected[n]=h
changed=[n for n,h in protected.items() if not(R/n).is_file() or sha(R/n)!=h];v=dict(passed=not conflicts and not changed,checked=len(protected),conflicting_baselines=conflicts,changed=changed,scope='Admitted immutable inputs and frozen parent candidates; active output files excluded',registry_sha256=sha(R/'classroom_scene/current_evaluation.json'))
(O/'preservation_before_continuous.json').write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n');print(json.dumps(v));assert v['passed']
