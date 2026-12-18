"""Post-run continuity and manually reviewed original work-area acceptance."""
import argparse,hashlib,json,math,sys
from pathlib import Path
import numpy as np


def plain(value):
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,np.ndarray):return value.tolist()
    raise TypeError(type(value).__name__)


def main():
 parser=argparse.ArgumentParser();parser.add_argument('--case',type=Path,required=True);parser.add_argument('--visible-reviews',type=Path,required=True);a=parser.parse_args();case=a.case.resolve()
 read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
 sys.path[:0]=[str(case/'source_snapshot/depth_method'),str(case/'source_snapshot/our_method')]
 from evaluation.visible_target import assess
 from rgbd_v4.navigation_diagnostics import read_decisions
 rows=list(read_decisions(case/'decisions.jsonl'));by={r['observation_sequence']:r for r in rows};result=read(case/'result.json');cfg=read(case/'derived_config.json');op=cfg['development']['stage2_navigation']['operable'];states=np.load(case/'states_eval_only.npy');runtime=read(case/'actual_runtime_validation.json');reviews=read(a.visible_reviews)
 issues=[]
 def check(ok,reason):
  if not ok:issues.append(reason)
 check(runtime['passed'],'actual_runtime_contract')
 check(result['outcome']=='arrived_rgbd_confirmed' and not result['contacts'],'final_arrival_without_contact')
 check([v['category'] for v in runtime['arrivals']]==['board','sink'],'two_actual_arrivals_in_order')
 second=next((r for r in rows if r['leg']>0),None)
 continuity=dict(passed=False,continuous_handover_exercised=second is not None)
 if second is not None:
  index=rows.index(second);before=rows[index-1];handover=read(case/'continuous_handover_eval_only.json');delta=np.asarray(second['estimated_pose_se2'])-before['estimated_pose_se2'];dt=second['observation_time_s']-before['observation_time_s'];yaw=abs(math.atan2(math.sin(delta[2]),math.cos(delta[2])));yaw_limit=cfg['geometry']['max_yaw_rate_rad_s']*dt+cfg['geometry']['rotation_slack_rad'];count=lambda r:r['map'].get('retained_depth_sources',r['map'].get('source_count'))
  tests=dict(source_board_arrived=before['goal_category']=='board' and before['terminal'] and before['status']=='arrived_rgbd_confirmed',
    first_new_goal_is_sink=second['goal_category']=='sink',estimated_xy_continuous=np.linalg.norm(delta[:2])<1e-6,
    yaw_within_original_motion_bound=yaw<=yaw_limit,prior_anchor_retained=before['prior_anchor_se2']==second['prior_anchor_se2'],
    graph_frame_retained=before['slam']['map_from_odom']==second['slam']['map_from_odom'],depth_history_retained=count(second)>=count(before),
    no_teleport_or_new_prior=handover['teleport'] is False and handover['new_start_prior_added'] is False,
    stopped_boundary_feedback=all(np.max(abs(np.asarray(v)))<=.005 for v in (before['command_vw'],before['receiver_applied_vw'],second['receiver_applied_vw'])),
    next_request_scoped=bool(not np.any(second['command_vw']) or (second['all_early_brakes_certified'] and second['tracking']['tracked'] and second['stage']==3 and second['v4']['phase']=='exit' and second['v4']['exit_authorized'] is True and isinstance(second['v4']['trajectory_id'],str) and len(second['v4']['trajectory_id'])==64 and 0<=second['v4']['exit_remaining_m']<=.8)))
  physical=[states[np.argmin(abs(states[:,0]-r['observation_time_s']))] for r in (before,second)]
  physical_step=float(np.linalg.norm(physical[1][1:3]-physical[0][1:3]));tests['physical_boundary_has_no_jump']=physical_step<=cfg['execution']['max_linear_m_s']*dt+1e-3 if 'max_linear_m_s' in cfg['execution'] else physical_step<=.005
  continuity=dict(passed=all(tests.values()),checks=tests,source_arrival_s=before['observation_time_s'],first_sink_s=second['observation_time_s'],estimated_xy_step_m=float(np.linalg.norm(delta[:2])),estimated_yaw_step_rad=yaw,physical_xy_step_m=physical_step,source_count_before=count(before),source_count_after=count(second),handover=handover,GT_used_only_posthoc=True)
  check(continuity['passed'],'continuous_handover')
 review_by_seq={r['observation_sequence']:r for r in reviews['reviews']};assessments=[]
 for arrived in runtime['arrivals']:
  seq=arrived['sequence'];r=by[seq];review=review_by_seq.get(seq);check(review is not None,'manual_visible_review:'+str(seq))
  if review is None:continue
  check(review['rgb_sha256']==sha(case/'rgb'/f'{seq:06d}.png'),'review_image_hash:'+str(seq))
  geom=arrived['independent_unchanged_station_geometry'];gap=geom['physical_body_to_workarea_gap_m'];angle=abs(geom['independent_front_yaw_error_rad']);visible=assess(review,gap,True,contact=bool(result['contacts']),width=cfg['development']['rgb']['width'])
  physical_ok=bool(visible['success'] and angle<=op['arrival_yaw_rad'] and arrived['physical_stop_max_v_m_s']<=.005 and arrived['physical_stop_max_w_rad_s']<=.005)
  check(physical_ok,'visible_physical_arrival:'+r['goal_category'])
  edge_proof=None
  if r['goal_category']=='board':
   v=r['v4'];edge=v['workarea_edge'];edge_seq=edge.get('sequence');pairs=[q for q in rows if q['leg']==r['leg'] and q['observation_sequence']<=seq and q['v4'].get('local_surface_edge',{}).get('reason')=='stopped_surface_edge_pair' and q['v4']['local_surface_edge'].get('sequences',[])[-1:]==[edge_seq]]
   edge_checks=dict(valid=edge.get('valid') and v['local_surface_edge'].get('ready'),confirmations=edge.get('confirmations',0)>=op['edge_confirmation_frames'],fresh_original_timestamp=edge.get('time_s')==by[edge_seq]['observation_time_s'] and 0<=r['observation_time_s']-edge['time_s']<=op['edge_age_s'],original_measured_angle=abs(edge.get('yaw_error_rad',math.inf))<=op['arrival_yaw_rad'],actual_stopped_pair=bool(pairs),current_target_depth_association=edge.get('surface_association',{}).get('valid') is True and edge.get('surface_association',{}).get('semantic_time_restamped') is False)
   if pairs:
    pair=pairs[-1]['v4']['local_surface_edge']['sequences'];edge_checks['two_real_stopped_sources']=len(set(pair))>=2 and all((case/'depth_f32'/f'{s:06d}.npy').exists() and np.max(abs(np.asarray(by[s]['receiver_applied_vw'])))<=.005 for s in pair)
    edge_checks['original_independent_interval']=by[pair[-1]]['observation_time_s']-by[pair[0]]['observation_time_s']>=op['independent_map_interval_s']-1e-8
   edge_proof=dict(passed=all(edge_checks.values()),checks=edge_checks,edge_sequence=edge_seq,edge_time_s=edge.get('time_s'),current_semantic_association=edge.get('surface_association'));check(edge_proof['passed'],'board_original_front_contract')
  assessments.append(dict(category=r['goal_category'],sequence=seq,time_s=r['observation_time_s'],physical_gap_m=gap,physical_front_yaw_deg=math.degrees(angle),visible_working_region=visible,manual_review=review,original_geometry=geom,original_board_edge_proof=edge_proof,passed=physical_ok))
 check(len(assessments)==2,'both_visible_arrivals_reviewed')
 (case/'continuous_transfer_validation.json').write_text(json.dumps(continuity,ensure_ascii=False,indent=2,default=plain)+'\n')
 output=dict(passed=not issues,issues=issues,continuous_transfer=continuity,arrivals=assessments,original_scores_preserved=True,GT_policy_input=False,review_scope='Original visible board working face excludes handle/loop; original basin horizontal work-area extent; same gap and5deg criteria')
 (case/'continuous_quality_validation.json').write_text(json.dumps(output,ensure_ascii=False,indent=2,default=plain)+'\n');print(json.dumps(output,ensure_ascii=False,default=plain));assert output['passed'],issues

if __name__=='__main__':main()
