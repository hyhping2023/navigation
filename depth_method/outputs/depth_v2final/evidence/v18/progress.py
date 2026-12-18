"""Read the latest committed frame without rereading full decision histories."""
from pathlib import Path
import json
H=Path(__file__).resolve().parent
def read(p):
    try:return json.loads(p.read_text())
    except (FileNotFoundError,json.JSONDecodeError):return None
out=dict(series=read(H/'series_status.json'),audit_failure=read(H/'audit_failure.json'),trials=[])
for i in [1,2,3]:
    f=H/f'run_{i:02d}/native/door_cold_start_09';item=dict(trial=i)
    failure=read(f/'failure.json')
    if failure is not None:item['failure']=failure
    result=read(f/'result.json')
    if result:
        score=read(f/'scoring_eval_only.json') or {}
        item.update(outcome=result['outcome'],sim_s=result['sim_seconds'],strict=score.get('strict_success'),contacts=len(result['contacts']))
    else:
        item['progress']=read(f/'progress.json')
        path=f/'decisions.jsonl'
        if path.exists():
            with path.open('rb') as handle:
                handle.seek(max(0,path.stat().st_size-1024*1024));lines=handle.read().splitlines()
            for line in reversed(lines):
                try:row=json.loads(line)
                except json.JSONDecodeError:continue
                item.update(sequence=row['observation_sequence'],sim_s=row['observation_time_s'],stage=row['stage'],status=row['status'],
                    measured_target=row.get('measured_target') is not None,command=row['command_vw'])
                break
    out['trials'].append(item)
print(json.dumps(out,ensure_ascii=False))
