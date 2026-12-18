"""Compact read-only progress snapshot for this one execution."""
from pathlib import Path
from collections import Counter
import json
out=Path(__file__).resolve().parents[1];case=out/'runs/kitchen20_12'
state=json.loads((out/'single_status.json').read_text());print('process',state['status'])
f=case/'decisions.jsonl'
if f.exists():
 rows=[]
 for line in f.open():
  try:rows.append(json.loads(line))
  except json.JSONDecodeError:break
 r=rows[-1];print(json.dumps({k:r[k] for k in ['observation_sequence','observation_time_s','status','stage','leg','command_vw']},ensure_ascii=False))
 print(json.dumps(dict(frames=len(rows),lost=sum(not q['tracking']['tracked'] for q in rows),semantic_receipts=len(list((case/'inference').glob('*.receipt.json'))),last_10s_status=dict(Counter(q['status'] for q in rows[-100:])),geometry_version=r['v4'].get('geometry_version'),target=r['v4']['target_track'].get('source_sequence'),local_edge=r['v4'].get('local_surface_edge'),recovery=r['v4']['recovery']),ensure_ascii=False))
if (case/'result.json').exists():
 r=json.loads((case/'result.json').read_text());print({k:r[k] for k in ['outcome','sim_seconds','frames','semantic_calls','contacts','wall_seconds']})
