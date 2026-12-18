"""Actual route/recovery timeline and comparison, without counterfactual outcomes."""
from pathlib import Path
from collections import Counter
import json,numpy as np
O=Path(__file__).resolve().parents[1];C=O/'runs/kitchen20_12';P=O.with_name('kitchen20_sim62_transfer12_v22_20261117_v1')
read=lambda p:json.loads(p.read_text())
def write(name,d):(O/name).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
rows=list(map(json.loads,(C/'decisions.jsonl').open()));audit=read(O/'route_continuation_validation.json');assert audit['passed']
chain=read(O/'failure_chain.json');findings=chain['findings_zh'];events=audit['events']
ready=[e for e in events if e['kind']=='actual_recovery_continuation'];reconnect=audit['reconnect_events']
findings.append(f'v26 实际触发偏离路径后的停车重接 {len(reconnect)} 次；每次命令均为零，原 12 毫米偏离限值按实际估计位置和前一帧路径独立复算。')
findings.append(f'有后续路线的脱困完成事件 {len(ready)} 次；必须在实际停止位置复核原圆净空，并重新认证到同一正式目标点的带余量路线。未发生的分支不算完成。')
legs=[]
for leg in sorted({r['leg'] for r in rows}):
 q=[r for r in rows if r['leg']==leg];positive=[]
 for p in (C/'inference').glob('*.receipt.json'):
  d=read(p)
  if d['category']==q[0]['goal_category'] and d['targets']>0:positive.append(d)
 commits=[e for e in chain['geometry_events'] if e['leg']==leg]
 records=q[-1]['v4']['failed_routes']
 legs.append(dict(leg=leg,category=q[0]['goal_category'],positive_detections=len(positive),geometry_events=commits,
  failed_route_count=len(records),failed_routes=records,recovery_count=q[-1]['v4']['recovery']['attempts'],
  status_counts=dict(Counter(r['status'] for r in q)),moving_forward_frames=sum(r['command_vw'][0]>0 for r in q)))
 findings.append(f'第 {leg+1} 段实际阳性检测 {len(positive)} 次，目标或前缘几何版本变更 {len(commits)} 次；两者分开统计，不能把重复检出直接当成目标反复重置。')
poses=np.asarray([r['estimated_pose_se2'] for r in rows]);states=np.load(C/'states_eval_only.npy');jumps=[]
for i in range(1,len(rows)):
 distance=float(np.linalg.norm(poses[i,:2]-poses[i-1,:2]))
 if distance<.01:continue
 a=states[np.argmin(abs(states[:,0]-rows[i-1]['observation_time_s']))];b=states[np.argmin(abs(states[:,0]-rows[i]['observation_time_s']))]
 physical=float(np.linalg.norm(b[1:3]-a[1:3]))
 if distance>physical+.005:jumps.append(dict(sequence=i,time_s=rows[i]['observation_time_s'],estimated_step_m=distance,physical_step_m=physical,posthoc_only=True))
summary=dict(passed=True,scope='Actual v26 run only; comparison to archived v22 is not paired statistical evidence.',route_events=Counter(e['kind'] for e in events),
 actual_continuation_events=ready,reconnect_events=reconnect,legs=legs,estimated_physical_step_discrepancies=jumps,
 previous_v22=dict(outcome=read(P/'runs/kitchen20_12/result.json')['outcome'],sim_seconds=read(P/'runs/kitchen20_12/result.json')['sim_seconds']),
 localization_fix_claimed=False,navigation_retried=False)
write('route_behavior_summary.json',summary);chain['route_summary']=summary;write('failure_chain.json',chain)
print(json.dumps(dict(route_events=summary['route_events'],localization_step_discrepancies=len(jumps))))
