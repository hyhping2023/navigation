"""Current-run evidence for changing semantic scope and observation lifecycle."""
from pathlib import Path
from collections import Counter
import json,hashlib,numpy as np
O=Path(__file__).resolve().parents[1];C=O/'runs/kitchen20_12'
read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,d):(O/name).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
rows=list(map(json.loads,(C/'decisions.jsonl').open()));views={}
for r in rows:
 v=r['v4']['target_track'].get('latest_view')
 if v is not None:views.setdefault(v['sequence'],dict(view=v,first_used_sequence=r['observation_sequence']))
evidence=[]
for seq in [1084,1094,1104,1114,1124,1159,1194]:
 info=views[seq];view=info['view'];p=C/'inference'/f'{seq:06d}.response.npz';receipt=read(C/'inference'/f'{seq:06d}.receipt.json')
 with np.load(p,allow_pickle=False) as a:
  ids=np.argwhere(a['masks'][0]);bounds=[int(ids[:,1].min()),int(ids[:,0].min()),int(ids[:,1].max()),int(ids[:,0].max())]
 assert bounds==view['raw_bounds']
 identity=receipt['target_identity_evidence'][0]
 evidence.append(dict(sequence=seq,time_s=seq*.1,first_used_sequence=info['first_used_sequence'],raw_bounds=bounds,
  complete_view=view['complete_view'],metric_ready=view['metric_ready'],score=view['score'],
  semantic_source='faucet_basin_pair' if identity else 'primary_whole_station',identity_evidence=identity,
  first_use_association=rows[info['first_used_sequence']]['v4']['target_track']['association'],
  applied_at_capture=rows[seq]['receiver_applied_vw'],rgb_sha256=sha(C/'rgb'/f'{seq:06d}.png'),mask_archive_sha256=sha(p)))
ends=[]
for seq in [1097,1117]:
 r=rows[seq];following=next(q for q in rows[seq+1:] if any(q['command_vw']))
 ends.append(dict(sequence=seq,time_s=r['observation_time_s'],status=r['status'],latest_view=r['v4']['target_track']['latest_view'],
  association=r['v4']['target_track']['association'],source_sequence=r['v4']['target_track']['source_sequence'],
  applied=r['receiver_applied_vw'],next_motion_time_s=following['observation_time_s'],next_motion_status=following['status'],next_motion_command=following['command_vw']))
last=rows[-1];sink=[r for r in rows if r['leg']==1];source=last['v4']['target_track']['surface_source']
checks=dict(mask_bounds_recomputed=True,whole_station_clipped=not views[1104]['view']['complete_view'],
 basin_complete=views[1094]['view']['complete_view'],station_and_pair_distinct=evidence[1]['semantic_source']!=evidence[2]['semantic_source'],
 source_geometry_unchanged_after_initial=all(r['v4']['target_track'].get('source_sequence') in (None,784) for r in sink),
 no_circle_block_status=not any(r['status']=='v4_current_circle_observation_required' for r in sink),
 terminal_circle_clear=read(O/'near_field_analysis.json')['samples'][-1]['exact_planning_circle_clear'],
 restores_before_new_pair=all(e['association']['reason']=='complete_view_waiting_for_stop' and e['source_sequence']==784 for e in ends))
assert all(checks.values()),checks
findings=[
 '本轮洗手架段没有当前外接圆受阻状态，末端原圆可通行；没有触发整机脱困或阶段2后退，因此脱困后续路线分支本轮未实测。',
 '近处语义范围在“盆体＋水龙头配对”与“整座洗手架主检测”之间切换：109.4秒盆体框 [294,407,1202,670] 被判完整，110.4秒整架框 [201,78,1279,719] 触碰右、下边界；完整性变化不能直接解释为整架完整进出视野。',
 '108.6秒停稳前缘几何更新调用计划失效处理，结束了已计费的第1次补看；108.8秒和110.8秒又实际应用第2、3次补看。',
 '109.7秒和111.7秒把补看记为视图恢复，但当前完整观测仍是 complete_view_waiting_for_stop，尚未形成新的两次停稳几何确认；随后109.8秒和111.8秒再次转向对正前缘。补看与前缘对正之间没有完成稳定观测交接。',
 '洗手架正式目标几何只在78.5秒提交一次（来源784）；之后两次变化属于前缘几何，不是反复检测就反复重置目标。最后已接受表面源112.4秒，终止时年龄7.5秒，超过原2秒时效；等待新前缘后于119.9秒用尽恢复预算。']
result=dict(passed=True,checks=checks,findings_zh=findings,semantic_scope_samples=evidence,restored_events=ends,
 sink_geometry_events=last['v4']['geometry_events'],last_surface_source=source,final_source_age_s=last['observation_time_s']-source['time_s'],
 final_local_edge=last['v4']['local_surface_edge'],scope='Archived actual observations, native state and admitted source only; no counterfactual commands or policy edits.')
write('view_conflict_analysis.json',result)
chain=read(O/'failure_chain.json');chain['findings_zh']+=findings;chain['view_conflict']=result
existing={e['sequence'] for e in chain['examples']}
for seq in [1094,1104,1114,1194]:
 if seq not in existing:chain['examples'].append(dict(sequence=seq,time_s=seq*.1,category='sink',status=rows[seq]['status'],actual_view=views[seq]['view']))
chain['examples'].sort(key=lambda e:e['sequence']);write('failure_chain.json',chain)
print(json.dumps(dict(passed=True,evidence_samples=len(evidence),source_age_s=result['final_source_age_s'])))
