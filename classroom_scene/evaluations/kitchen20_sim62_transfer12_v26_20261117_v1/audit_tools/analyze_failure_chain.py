"""Summarize this run's actual observations and action lifecycle, without tuning."""
from pathlib import Path
from collections import Counter
import json, math
import numpy as np
OUT=Path(__file__).resolve().parents[1];CASE=OUT/'runs/kitchen20_12'
def read(p):return json.loads(p.read_text())
def main():
 rows=list(map(json.loads,(CASE/'decisions.jsonl').open()));last=rows[-1]
 obs=read(OUT/'stop_analysis.json')['evidence'];actions=[];events=[];geometry=[];views={}
 for r in rows:
  for event in r['v4']['recovery']['events']:
   e=dict(leg=r['leg'],**event)
   if e not in events:events.append(e)
  for event in r['v4'].get('geometry_events',[]):
   e=dict(leg=r['leg'],**event)
   if e not in geometry:geometry.append(e)
  v=r['v4']['target_track'].get('latest_view')
  if v is not None:views.setdefault(v['sequence'],v)
 for e in events:
  if e['event']!='applied':continue
  end=next((q for q in events if q['leg']==e['leg'] and q['event']=='finished' and q['action_id']==e['action_id']),None)
  startrow=next(r for r in rows if r['leg']==e['leg'] and abs(r['observation_time_s']-e['selected_s'])<1e-7)
  endrow=next((r for r in rows if end and r['leg']==e['leg'] and abs(r['observation_time_s']-end['time_s'])<1e-7),last)
  d=endrow['estimated_pose_se2'][2]-startrow['estimated_pose_se2'][2]
  actions.append(dict(leg=e['leg'],action_id=e['action_id'],kind=e['action'],selected_s=e['selected_s'],issued_s=e['issued_s'],applied_s=e['applied_s'],
   finished_s=None if end is None else end['time_s'],finish_reason=None if end is None else end['reason'],
   estimated_yaw_change_deg=math.degrees(math.atan2(math.sin(d),math.cos(d))),counted=True))
 body=[];states=np.load(CASE/'states_eval_only.npy')
 for a in actions:
  if a['kind']!='body_recovery' or a['finished_s'] is None:continue
  start=next(r for r in rows if abs(r['observation_time_s']-a['selected_s'])<1e-7)
  end=next(r for r in rows if abs(r['observation_time_s']-a['finished_s'])<1e-7)
  after=next((r for r in rows if r['leg']==a['leg'] and r['observation_time_s']>a['finished_s'] and r['status']=='v4_current_circle_observation_required'),None)
  physical=lambda r:states[np.argmin(abs(states[:,0]-r['observation_time_s'])),1:3]
  displacement=float(np.linalg.norm(physical(end)-physical(start)))
  item=dict(leg=a['leg'],action_id=a['action_id'],start_s=a['selected_s'],finished_s=a['finished_s'],
   planned_path=start['v4']['transit_path'],planned_length_m=start['v4']['stage2_reverse']['path_length_m'],
   estimated_displacement_m=float(np.linalg.norm(np.asarray(end['estimated_pose_se2'])[:2]-start['estimated_pose_se2'][:2])),
   actual_physical_displacement_m=displacement,physical_truth_for_posthoc_diagnosis_only=True,
   subsequent_block_time_s=None if after is None else after['observation_time_s'])
  if after:item.update(subsequent_block_distance_to_original_estimate_m=float(np.linalg.norm(np.asarray(after['estimated_pose_se2'])[:2]-start['estimated_pose_se2'][:2])),
      subsequent_block_physical_distance_to_original_m=float(np.linalg.norm(physical(after)-physical(start))))
  body.append(item)
 source=last['v4']['target_track'].get('surface_source')
 assisted=[v for v in views.values() if v.get('complete_view') and v.get('metric_ready') and v.get('completeness_basis')=='current_workarea_with_full_instance_ancestor']
 arrivals=[dict(sequence=r['observation_sequence'],time_s=r['observation_time_s'],leg=r['leg'],category=r['goal_category']) for r in rows if r['terminal'] and r['status']=='arrived_rgbd_confirmed']
 final_counts=dict(Counter(r['status'] for r in rows if r['observation_time_s']>=last['observation_time_s']-10))
 findings=[f"本轮实际终态为 {last['status']}，终止于 {last['observation_time_s']:.1f} 秒；控制器确认到达 {len(arrivals)} 段。",
  f"原始检测裁切、但有完整祖先覆盖且当前深度通过的观测共 {len(assisted)} 次。它们不是仅凭裁切边界推算目标位置。",
  f"实际接收非零指令后，案板段计入恢复 {sum(a['leg']==0 for a in actions)} 次、洗手架段 {sum(a['leg']==1 for a in actions)} 次；各段独立使用原三次预算。动作明细保留选择、发出、应用和结束时刻。"]
 if source:findings.append(f"末端已接受表面源来自 {source['time_s']:.1f} 秒，实际年龄 {last['observation_time_s']-source['time_s']:.1f} 秒；旧源未续写时间。")
 for a in actions:
  if a['kind']=='view_turn':findings.append(f"第 {a['leg']+1} 段补看动作 {a['action_id']}：估计偏航变化 {a['estimated_yaw_change_deg']:.2f}°，结束原因为 {a['finish_reason']}。")
 for b in body:
  findings.append(f"第 {b['leg']+1} 段脱困：规划后退 {b['planned_length_m']*100:.1f} 厘米，{b['finished_s']:.1f} 秒完成；事后物理位置位移 {b['actual_physical_displacement_m']*100:.2f} 厘米。")
  if b['subsequent_block_time_s'] is not None:findings.append(f"之后重新前进，于 {b['subsequent_block_time_s']:.1f} 秒再次外接圆受阻；此时估计位置距倒车起点仅 {b['subsequent_block_distance_to_original_estimate_m']*100:.2f} 厘米。局部脱困完成，但后续路线又进入相近的受阻区域。")
 near=read(OUT/'near_field_analysis.json')['samples'][-1];cells=near['blocked_cells_in_circle']
 if cells:findings.append(f"末端 {near['time_s']:.1f} 秒存档地图有 {len(cells)} 个阻塞格进入规划外接圆，最大侵入 {max(c['circle_overlap_m'] for c in cells)*1000:.2f} 毫米；这是规划圆几何，不是实际机身接触。")
 findings.append('末端 10 秒状态分布：'+json.dumps(final_counts,ensure_ascii=False))
 examples=[];sequences=set(a['sequence'] for a in arrivals)
 sequences.update([v['sequence'] for v in assisted[:1]])
 for b in body:
  sequences.update(r['observation_sequence'] for r in rows if r['observation_time_s'] in (b['start_s'],b['finished_s'],b['subsequent_block_time_s']))
 if obs:sequences.update([obs[0]['sequence'],obs[-1]['sequence']])
 for seq in sorted(sequences):
  r=rows[seq];examples.append(dict(sequence=seq,time_s=r['observation_time_s'],category=r['goal_category'],status=r['status'],actual_view=views.get(seq)))
 result=dict(passed=True,scope='Factual current-run timeline and provenance; no policy edits or counterfactual navigation.',
  final_status=last['status'],final_time_s=last['observation_time_s'],controller_arrivals=len(arrivals),arrivals=arrivals,
  second_leg_started=any(r['leg']>0 for r in rows),actions=actions,body_recovery_outcomes=body,geometry_events=geometry,
  workarea_ancestor_assisted_observations=len(assisted),assisted_sequences=[v['sequence'] for v in assisted],
  last_accepted_surface_source=source,final_surface_source_age_s=None if source is None else last['observation_time_s']-source['time_s'],
  final_recovery=last['v4']['recovery'],final_local_edge=last['v4'].get('local_surface_edge'),final_orientation=last['v4'].get('stage2_orientation'),
  final_planning_circle_clear=read(OUT/'near_field_analysis.json')['samples'][-1]['exact_planning_circle_clear'],
  final_10s_status_counts=final_counts,examples=examples,findings_zh=findings,
  limitations=['原始状态链条不证明替代动作能成功；本轮没有自动调参或重试。','零接触、零失跟不替代定位精度、实时、硬件或稳定性验收。'])
 (OUT/'failure_chain.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps({k:result[k] for k in ['final_status','final_time_s','controller_arrivals','workarea_ancestor_assisted_observations']},ensure_ascii=False))
if __name__=='__main__':main()
