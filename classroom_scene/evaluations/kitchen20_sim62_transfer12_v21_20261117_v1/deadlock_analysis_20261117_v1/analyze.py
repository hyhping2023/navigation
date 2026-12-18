"""Read-only causal analysis of the completed v21 execution, no navigation/model calls."""
from pathlib import Path
import hashlib,json,math,sys
import numpy as np
OUT=Path(__file__).resolve().parent;RUN=OUT.parent;CASE=RUN/'runs/kitchen20_12'
sys.path[:0]=[str(CASE/'source_snapshot/depth_method'),str(CASE/'source_snapshot/our_method')]
from rgbd_v4.task_region import workarea_mask
from rgbd_v4.target import mask_bounds
from rgbd_v3.trajectory import transit_command
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 receipt=read(RUN/'delivery_receipt.json')
 assert sha(CASE/'result.json')==receipt['original_result_sha256']
 assert sha(CASE/'decisions.jsonl')==receipt['original_decisions_sha256']
 assert sha(RUN/'index.html')==receipt['html_sha256']
 rows=list(map(json.loads,(CASE/'decisions.jsonl').open()));cfg=read(CASE/'derived_config.json')
 settings=cfg['development']['stage2_navigation'];op=settings['operable']
 metrics=[]
 for seq in [530,531,545,550,596,597,612,628,644,645,646,676,677,680,683]:
  r=rows[seq];v=r['v4'];pose=np.asarray(r['estimated_pose_se2']);plan=v.get('formal_staging_region');path=r['v3'].get('transit_path')
  q=dict(sequence=seq,time_s=r['observation_time_s'],status=r['status'],estimated_pose_se2=pose.tolist(),yaw_deg=math.degrees(pose[2]),command_vw=r['command_vw'],target_source=v['target_track']['source_sequence'],local_front=v['local_surface_edge'],recovery_count=v['recovery']['attempts'])
  if plan:q.update(plan=plan,remaining_plan_yaw_deg=math.degrees(math.remainder(plan['yaw']-pose[2],2*math.pi)),distance_to_plan_m=float(np.linalg.norm(np.array(plan['center'])-pose[:2])))
  if path is not None and len(path)>1:
   d=np.asarray(path)[-1]-np.asarray(path)[0];q['route_heading_deg']=math.degrees(math.atan2(d[1],d[0]))
   if seq in (531,677):
    cmd,done=transit_command(pose,path,speed=.15,endpoint_tolerance=op['target_endpoint_tolerance_m'],lookahead=.2)
    assert np.allclose(cmd,r['command_vw']) and not done
    q['same_state_follower_recomputed_command']=cmd.tolist()
  metrics.append(q)
 masks=[]
 for seq in [530,545,550,595,640,645,680]:
  f=CASE/'inference'/f'{seq:06d}.response.npz'
  with np.load(f) as d:
   for mask in d['masks']:
    original=mask_bounds(mask);working=mask_bounds(workarea_mask(mask,'board'));h,w=mask.shape;b=op['staging_view_border_fraction']
    def fits(bounds):
     x0,y0,x1,y1=bounds;return bool(x0>w*b and x1<w-1-w*b and y0>h*b and y1<h-1-h*b)
    masks.append(dict(sequence=seq,raw_bounds=original['bounds'],workarea_bounds=working['bounds'],raw_fits=fits(original['bounds']),workarea_fits=fits(working['bounds']),mask_sha256=sha(f),raw_RGB_sha256=sha(CASE/'rgb'/f'{seq:06d}.png'),interpretation='Existing mask extraction only; trimmed extent alone does not certify complete physical surface or authorize movement.'))
 old=np.asarray(rows[530]['v4']['target_track']['region_center']);new=np.asarray(rows[531]['v4']['target_track']['region_center'])
 start_plan=rows[676]['v4']['formal_staging_region'];new_plan=rows[677]['v4']['formal_staging_region'];pose=np.asarray(rows[677]['estimated_pose_se2'])
 source_names=['rgbd_v4/unified_policy.py','rgbd_v4/workarea_control.py','rgbd_v4/view_refresh_track.py','rgbd_v4/associated_surface.py','rgbd_v4/staging_plan.py','rgbd_v4/action_budget.py','rgbd_v3/trajectory.py','rgbd_v4/task_region.py']
 manifest=read(RUN/'frozen_source_sha256.json');hashes={}
 for name in source_names:
  path=CASE/'source_snapshot/depth_method'/name;h=sha(path);assert h==manifest['depth_method/'+name];hashes[name]=h
 result=dict(passed=True,new_navigation_runs=0,new_model_calls=0,policy_changed=False,original_report_unchanged=True,
  result_sha256=sha(CASE/'result.json'),decisions_sha256=sha(CASE/'decisions.jsonl'),source_files_sha256=hashes,
  target_geometry_update_distance_m=float(np.linalg.norm((new-old)[:2])),
  parameters=dict(view_turn_cap_rad=op['reobserve_yaw_rad'],view_turn_cap_deg=math.degrees(op['reobserve_yaw_rad']),view_turn_completion_tolerance_deg=math.degrees(op['staging_yaw_rad']),maximum_recoveries=op['maximum_recoveries'],target_endpoint_tolerance_m=op['target_endpoint_tolerance_m'],surface_source_max_age_s=settings['v4']['identity_source_age_s']),
  critical_frames=metrics,raw_mask_and_workarea_comparison=masks,
  action_events=rows[-1]['v4']['recovery']['events'],
  late_replan=dict(time_s=67.7,previous_center=start_plan['center'],new_center=new_plan['center'],goal_change_m=float(np.linalg.norm(np.asarray(new_plan['center'])-start_plan['center'])),robot_to_new_goal_m=float(np.linalg.norm(np.asarray(new_plan['center'])-pose[:2])),endpoint_tolerance_m=op['target_endpoint_tolerance_m'],command=rows[677]['command_vw'],source_sequence=new_plan['source_sequence'],wait_until_reobserve_s=rows[-1]['v4']['recovery']['time_s']+op['recovery_after_s']),
  facts=['53.1s geometry refresh changed target XY 5.57cm and released the local front/orientation and dependent route.','New staging plan predicts visibility at final yaw 57.61deg; transit follows XY points and does not complete this orientation. Arrival at XY is 12.08deg, leaving 45.53deg to plan yaw.','Mapped transit with an established target does not enter the current-view recovery branch; crop persists until staging orientation.','Each view_turn is capped at 0.22rad with 4deg completion tolerance and counted once upon actual receiver application. Three completed actions rotated about 9deg each while crop remained.','Original full-object crop rejects before workarea extraction; at 64.5s raw X bounds [0,591], existing workarea bounds [82,565].','Stage-two surface support must be <=2s old. Last accepted support at 54.5s cannot supply the required fresh stopped front at 64.6s and onward.','Reverse capability was not selected: clipped side bearing selects turn first; body recovery starts only on blocked current circle, and the terminal archived circle is clear.','67.7s replan shifted goal only 1.04mm; 15.18mm endpoint distance exceeds 15mm tolerance and reissues -0.4rad/s before recovery cooldown expires.'],
  limits=['Planner final-yaw mismatch is an observed trigger, not proof that maintaining visibility would complete navigation.','Raw-mask depth support meets point-count threshold; that alone is not a complete geometry or body-motion certificate.','No alternate turn, reverse, navigation or target-update sequence was executed.'])
 (OUT/'evidence.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps(dict(passed=True,frames=len(metrics),mask_sources=len(masks),target_shift_m=result['target_geometry_update_distance_m'],late_goal_shift_m=result['late_replan']['goal_change_m'],navigation_runs=0,model_calls=0)))
if __name__=='__main__':main()
