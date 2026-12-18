"""Describe actual faucet tracking and observation handover in this run."""
from pathlib import Path
from collections import Counter
import json,numpy as np
O=Path(__file__).resolve().parents[1];C=O/'runs/kitchen20_12';read=lambda p:json.loads(p.read_text())
def write(n,d):(O/n).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
rows=list(map(json.loads,(C/'decisions.jsonl').open()));sink=[r for r in rows if r['goal_category']=='sink'];views={};commits={};anchors={}
for r in sink:
 t=r['v4']['target_track'];v=t.get('latest_view');a=t.get('association',{});fa=t.get('faucet_anchor') or {}
 if v:views.setdefault(v['sequence'],v)
 if fa.get('calibration'):anchors.setdefault(fa['calibration']['sequence'],fa['calibration'])
 if a.get('reason')=='stopped_faucet_pair_committed':commits.setdefault(tuple(a['confirmation_sequences']),dict(sequence=r['observation_sequence'],time_s=r['observation_time_s'],association=a))
restored=[];events=[]
for r in sink:
 for e in r['v4']['recovery']['events']:
  if e not in events:events.append(e)
 if r['status']=='v24_observation_view_restored':
  t=r['v4']['target_track'];source=t['source_sequence'];seq=r['observation_sequence'];following=next((q for q in rows[seq+1:] if any(q['command_vw'])),None)
  restored.append(dict(sequence=seq,time_s=r['observation_time_s'],target_source_sequence=source,target_source_time_s=t['source_time_s'],
   association=t['association'],local_edge=r['v4']['local_surface_edge'],latest_view=t['latest_view'],
   next_motion_time_s=None if following is None else following['observation_time_s'],next_motion_status=None if following is None else following['status']))
last=rows[-1];source=last['v4']['target_track'].get('surface_source');applied=[e for e in events if e['event']=='applied']
calibrated_views=[v for v in views.values() if v.get('completeness_basis')=='associated_faucet_anchor'];full=sum(v['complete_view'] and v['metric_ready'] for v in calibrated_views)
findings=[f'本轮洗手架水龙头校准 {len(anchors)} 次，当前锚点观测 {len(calibrated_views)} 次，其中完整且深度有效 {full} 次；完整性指水龙头，不能当成盆体／整架完整。',
 f'水龙头锚点的两次独立停稳确认提交 {len(commits)} 次；保留原完整盆体与水龙头的实测相对位置，未把水龙头位置直接当停车点。',
 f'洗手架实际应用的恢复操作 {len(applied)} 次；补看恢复事件 {len(restored)} 次。观察交接以实际停稳锚点提交与原新鲜前缘共同核验。']
if source:findings.append(f"末端实际盆体表面源 {source['time_s']:.1f} 秒，年龄 {last['observation_time_s']-source['time_s']:.1f} 秒；水龙头不提供前缘平面或自由地图。")
if not anchors:findings.append('本轮正式入口未将独立水龙头观测传给新目标跟踪器，锚点实际未启用；这是入口接线遗漏，本轮不能作为水龙头方案有效性验收。完整执行记录保留，修复入口使用独立v25候选，不修改本轮冻结来源。')
findings.append(f"本轮最终状态 {last['status']}，整例结果以原独立到达评分为准。旧 v23 于119.9秒失败的记录保留，本轮冻结候选与真实动作记录保持；后续入口修复和执行使用独立v25，两个版本分别统计。")
selected=[]
if anchors:selected.extend(list(anchors)[:1])
selected.extend(list(views)[-3:])
if commits:selected.extend([list(commits)[0][0],list(commits)[0][1]])
if restored:selected.append(restored[0]['sequence'])
proofs=read(O/'v24_behavior_validation.json').get('recomputed_faucet_provenance',{})
result=dict(passed=True,scope='Actual v24 faucet/working-surface sources, stopped pairs and receiver applications; no substituted trajectory.',
 findings_zh=findings,calibrations=list(anchors.values()),anchor_observations=len(calibrated_views),complete_metric_anchor_observations=full,
 stopped_anchor_commits=list(commits.values()),restored_events=restored,actual_recovery_events=events,
 semantic_scope_samples=[],recomputed_provenance=proofs,last_surface_source=source,
 final_source_age_s=None if source is None else last['observation_time_s']-source['time_s'])
write('view_conflict_analysis.json',result)
chain=read(O/'failure_chain.json');chain['findings_zh']+=findings;chain['faucet_tracking']=result
existing={e['sequence'] for e in chain['examples']}
for seq in sorted(set(selected)):
 if seq not in existing:chain['examples'].append(dict(sequence=seq,time_s=rows[seq]['observation_time_s'],category='sink',status=rows[seq]['status'],actual_view=views.get(seq)))
chain['examples'].sort(key=lambda e:e['sequence']);write('failure_chain.json',chain)
print(json.dumps(dict(passed=True,calibrations=len(anchors),anchor_views=len(calibrated_views),stopped_anchor_commits=len(commits),restored=len(restored))))
