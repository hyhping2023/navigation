from pathlib import Path
from collections import Counter
import json
PRIMARY=Path(__file__).resolve().parents[1]
for i in [1,2]:
    out=PRIMARY.with_name(PRIMARY.name+f'_repeat_{i:02d}')
    folder=out/'runs/kitchen20_12/native/kitchen20_12'
    result=dict(repetition=i)
    if (folder/'progress.json').exists():
        try:
            progress=json.loads((folder/'progress.json').read_text())
            result.update({k:progress[k] for k in ['status','sim_s','frames','stage','policy_status'] if k in progress})
        except json.JSONDecodeError:pass
    rows=[]
    if (folder/'decisions.jsonl').exists():
        for line in (folder/'decisions.jsonl').read_text().splitlines():
            try:rows.append(json.loads(line))
            except json.JSONDecodeError:pass
    if rows:
        r=rows[-1];v=r['v4']
        result.update(time_s=r['observation_time_s'],leg=r['leg'],last_status=r['status'],
            command=r['command_vw'],tracked=r['tracking']['tracked'],
            lost_frames=sum(not q['tracking']['tracked'] for q in rows),
            recoveries=v['recovery'].get('attempt'),
            arrivals=[dict(seq=q['observation_sequence'],time_s=q['observation_time_s']) for q in rows if q['status']=='arrived_rgbd_confirmed'],
            joint_heading_nonzero_frames=sum(q['status']=='v4_pre_entry_joint_heading' and any(q['command_vw']) for q in rows))
        bridge=v.get('completed_view_bridge')
        if bridge:
            result['complete_view_reference']={k:bridge.get(k) for k in ['active','ready','source_time_s','source_age_s','translation_m','handover_s','reason']}
    for name,key in [('delivery_receipt.json','delivery'),('v4_task_scores.json','score'),('browser_validation.json','browser')]:
        path=out/name
        if path.exists():
            d=json.loads(path.read_text())
            result[key]={k:d[k] for k in ['passed','successes','completed','v4_task_successes'] if k in d}
    print(json.dumps(result,ensure_ascii=False))
