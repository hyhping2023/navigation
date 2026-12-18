"""Derive the observed cropped-view / budget / stale-front chain from this run."""
from pathlib import Path
import json,math
OUT=Path(__file__).resolve().parents[1];CASE=OUT/'runs/kitchen20_12'
def read(p):return json.loads(p.read_text())
def main():
 rows=list(map(json.loads,(CASE/'decisions.jsonl').open()));last=rows[-1]
 obs=read(OUT/'stop_analysis.json')['evidence'];by={s['sequence']:s for s in obs}
 events=last['v4']['recovery']['events'];turns=[]
 for e in events:
  if e['event']!='applied':continue
  end=next(q for q in events if q['event']=='finished' and q['action_id']==e['action_id'])
  startrow=next(r for r in rows if abs(r['observation_time_s']-e['selected_s'])<1e-7)
  endrow=next(r for r in rows if abs(r['observation_time_s']-end['time_s'])<1e-7)
  d=endrow['estimated_pose_se2'][2]-startrow['estimated_pose_se2'][2]
  turns.append(dict(action_id=e['action_id'],selected_s=e['selected_s'],issued_s=e['issued_s'],applied_s=e['applied_s'],finished_s=end['time_s'],estimated_yaw_change_deg=math.degrees(math.atan2(math.sin(d),math.cos(d))),last_mask=endrow['v4']['target_track']['latest_view'],counted=True))
 last_complete=max(s['sequence'] for s in obs if any(d['complete_view'] for d in s['detections']))
 late=[s for s in obs if s['sequence']>last_complete]
 assert late and all(not d['complete_view'] for s in late for d in s['detections'])
 source=last['v4']['target_track']['surface_source'];geometry=last['v4']['geometry_events']
 examples=[]
 for seq in [530,545,550,595,610,625,640,645,680]:
  if seq in by:
   r=rows[seq];examples.append(dict(by[seq],estimated_pose_se2=r['estimated_pose_se2'],recorded_target_source=r['v4']['target_track']['source_sequence']))
 res=dict(passed=True,scope='Observed causal chain for this one v21 run; no policy changes or counterfactual navigation.',
  final_status=last['status'],final_time_s=last['observation_time_s'],controller_arrivals=sum(r['terminal'] and r['status']=='arrived_rgbd_confirmed' for r in rows),second_leg_started=any(r['leg']>0 for r in rows),
  first_geometry_commit_s=geometry[0]['time_s'],last_geometry_commit_s=geometry[-1]['time_s'],last_geometry_source_s=last['v4']['target_track']['source_time_s'],
  last_accepted_surface_source=source,final_surface_source_age_s=last['observation_time_s']-source['time_s'],stage2_surface_source_max_age_s=read(CASE/'derived_config.json')['development']['stage2_navigation']['v4']['identity_source_age_s'],
  first_continuous_cropped_source_s=late[0]['time_s'],cropped_sources_to_end=len(late),crop_has_valid_depth=all(any(d['valid_projected_depth_points']>=d['required_depth_points'] for d in s['detections']) for s in late),
  actions=turns,final_mask=last['v4']['target_track']['latest_view'],final_planning_circle_clear=read(OUT/'near_field_analysis.json')['samples'][-1]['exact_planning_circle_clear'],
  first_post_action_front_wait_s=next(r['observation_time_s'] for r in rows if r['observation_time_s']>turns[-1]['finished_s'] and r['status']=='v21_wait_for_associated_front'),front_wait_rejection_s=last['v4']['recovery']['time_s'],examples=examples,
  findings_zh=['本轮已经获取有效深度并更新目标，末端失败不是远处超量程等待。','55.0 秒至末端的原始检测持续触碰图像左边缘；完整视图规则在提取案板工作面之前检查整个检测掩码，因此包括手柄的裁切会阻止新的表面证据。','三次补看转向各自完成并按实际应用反馈计次，但最后的检测仍被裁切；共享三次恢复预算已用完。','已接受的表面源停留在 54.5 秒，阶段 2 的原 2 秒时效已过，近处前缘无法重新确认；等待后触发预算耗尽。','末端保存地图的规划外接圆可通行。本次不能归因为 v19 那次外接圆占据格阻塞。'],
  limitations=['原始 RGB 中案板工作面可见，手柄触碰左边缘；本次没有控制器到达，未验证继续转向或后退能成功。','零接触和零失跟不代替定位精度、实时、硬件或稳定性验收。'])
 assert res['crop_has_valid_depth'] and res['final_planning_circle_clear']
 (OUT/'failure_chain.json').write_text(json.dumps(res,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps({k:res[k] for k in ['cropped_sources_to_end','final_surface_source_age_s','crop_has_valid_depth','first_post_action_front_wait_s','front_wait_rejection_s']}))
if __name__=='__main__':main()
