"""Compact read-only view of this batch's actual saved decisions."""
from pathlib import Path
from collections import Counter
import json
out=Path(__file__).resolve().parents[1]
for run in sorted((out/'runs').iterdir()):
    f=run/'native'/run.name
    if not (f/'progress.json').exists():continue
    try:progress=json.loads((f/'progress.json').read_text())
    except json.JSONDecodeError:progress=dict(status='progress_write_in_flight')
    item=dict(case=run.name,progress=progress)
    if (f/'decisions.jsonl').exists():
        rows=[]
        for line in (f/'decisions.jsonl').read_text().splitlines():
            try:rows.append(json.loads(line))
            except json.JSONDecodeError:pass
        if rows:
            r=rows[-1];v=r['v4']
            item.update(frames=len(rows),t=r['observation_time_s'],stage=r['stage'],leg=r['leg'],
                status=r['status'],command=r['command_vw'],track=r['tracking']['reason'],
                region=v['task_region'].get('region_locked'),edge_valid=v['workarea_edge'].get('valid'),
                fusion=v['sensor_fusion'].get('reason'),recoveries=v['recovery'].get('attempt'),
                recent_statuses=dict(Counter(q['status'] for q in rows[-30:])),
                arrivals=[dict(seq=q['observation_sequence'],t=q['observation_time_s'],leg=q['leg']) for q in rows if q['status']=='arrived_rgbd_confirmed'])
            reference=v.get('completed_view_bridge')
            if reference:
                item['complete_view_reference']={k:reference.get(k) for k in
                    ['active','ready','source_time_s','source_age_s','translation_m','reason','handover_s']}
                item['complete_view_reference']['depth_sources']=len(reference['current_depth_sources'])
    if (f/'failure.json').exists():item['failure']=json.loads((f/'failure.json').read_text())['error'].splitlines()[-1]
    print(json.dumps(item,ensure_ascii=False))
