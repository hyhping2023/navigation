"""Causal v22 map reconstruction; independent v23 old-state requests, unexecuted."""
import copy,hashlib,json,sys,time
from pathlib import Path
import numpy as np
from PIL import Image
O=Path(__file__).resolve().parent;R=O.parents[2]
C=R/'depth_method/candidates/rgbd-v4-target-centered-v23'
CASE=R/'classroom_scene/evaluations/kitchen20_sim62_transfer12_v22_20261117_v1/runs/kitchen20_12'
sys.path[:0]=[str(C/'source/depth_method'),str(C/'source/our_method')]
from femto_dev.navigation import NativeFrame
from femto_dev.stage2_slam import compose,inverse,relative
from rgbd_v3.transit_clearance import margin,path_deviation
from rgbd_v3.trajectory import path_clear
from rgbd_v4.route_policy import RoutePolicy
from rgbd_v4.route_memory import route_proof
from rgbd_v4.dual_map import DualRayMap
from rgbd_v4.view_refresh_policy import ViewReverseChecker
from rgbd_v4.workarea_view import WorkareaViewTrack
from rgbd_v4.surface_edge import StoppedEdge
from rgbd_v4.staging_plan import commit
read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def plain(v):
 if isinstance(v,np.ndarray):return v.tolist()
 if isinstance(v,np.generic):return v.item()
 raise TypeError(type(v).__name__)
class LoggedGraph:
 def update(self,row):
  d=row['slam'];self.correction_revision=d['correction_revision'];self.map_from_odom=np.asarray(d['map_from_odom'])
  self.maps=np.asarray(d['keyframe_map_poses']).reshape(-1,3);self.odoms=np.asarray(d['keyframe_odom_poses']).reshape(-1,3)
  self.anchor_id=max(0,len(self.maps)-1);self.navigation_pivot_diagnostic=row['v4']['pivot_reference']
  self.stationary_rotation=bool(self.navigation_pivot_diagnostic.get('enabled'))
  self.translation_handover_diagnostic=d.get('v4_translation_handover',{})
 def source_pose(self,a,p):return compose(inverse(self.map_from_odom),compose(self.maps[a],relative(self.odoms[a],p)))
 def translation_handover_ready(self,f):return self.translation_handover_diagnostic.get('ready',False)

def main():
 cfg=read(CASE/'derived_config.json');nav=cfg['development']['stage2_navigation']
 nav['revision']=nav['implementation_revision']=nav['v4']['revision']='rgbd-v4-target-centered-dev-v23'
 p=RoutePolicy(cfg,'board');g=LoggedGraph();p.odometry=g;p.grid=DualRayMap(cfg,g)
 p.checker=ViewReverseChecker(p.grid,p.settings['depth_v2']);p._initialize_goal()
 rows=list(map(json.loads,(CASE/'decisions.jsonl').open()));inputs={str((CASE/n).relative_to(R)):sha(CASE/n) for n in ['derived_config.json','decisions.jsonl']}
 start=time.monotonic();stationary=None;probes={};semantics=[];gate_fail=[];commands=0;snapshot_checks=0
 try:
  for seq,row in enumerate(rows):
   g.update(row);pose=np.asarray(row['estimated_pose_se2']);stamp=row['observation_time_s']
   if row['goal_category']!=p.category:
    p.category=row['goal_category'];p._initialize_goal()
   rgbp=CASE/'rgb'/f'{seq:06d}.png';dp=CASE/'depth_f32'/f'{seq:06d}.npy'
   for file in (rgbp,dp):inputs[str(file.relative_to(R))]=sha(file)
   f=NativeFrame(np.asarray(Image.open(rgbp).convert('RGB')),np.load(dp),stamp,stamp,stamp,seq)
   p.grid.focus_tiles={tuple(t) for t in row['map'].get('focus_tiles_at_integration',[])}
   p.grid.integrate(p.adapter.aligned_depth_grid(f),pose)
   p.checker.anchor=None if row['prior_anchor_se2'] is None else np.asarray(row['prior_anchor_se2'])
   p.stage=row['stage'];p.phase=row['v4']['phase'];p.current_applied=np.asarray(row['receiver_applied_vw']);p._local_stamp=stamp
   stopped=bool(np.max(abs(p.current_applied))<=.005);stationary=(stamp if stationary is None else stationary) if stopped else None
   response=CASE/'inference'/f'{seq:06d}.response.npz'
   if response.exists():
    inputs[str(response.relative_to(R))]=sha(response)
    with np.load(response) as z:
     ds=[dict(mask=m.copy(),score=float(s)) for m,s in zip(z['masks'],z['scores'])]
     for i,e in enumerate(json.loads(str(z['identity_evidence_json'].item()))):
      if e is not None:ds[i].update(identity_evidence=e,identity_part_mask=z['identity_part_masks'][i].copy())
    orientation=row['v4']['stage2_orientation'];since=orientation.get('observe_since_s') if orientation is not None else None
    p.target.view_refresh_allowed_since_s=(stationary if since is None else since) if stopped else None
    accepted=p.target.update_native(f,pose,ds)
    semantics.append(dict(sequence=seq,category=p.category,accepted=accepted,source=None if p.target.fix is None else p.target.fix['sequence']))
   cmd=np.asarray(row['command_vw']);p.checker.startup_rotation=row['stage']==1
   p.checker.exit_enabled=bool(row['stage']==3 and row['v3']['phase']=='exit' and row['v3']['exit_authorized'])
   p.checker.stage2_reverse_enabled=bool(row['stage']==2 and row['v4']['stage2_reverse']['active'])
   if cmd.any():
    commands+=1
    if not p.checker.certify_native_lease(pose,p.current_applied,cmd):gate_fail.append(dict(sequence=seq,reason=p.checker.last_reason))
   p.checker.stage2_reverse_enabled=False
   if seq in (799,876,880,909,975,1005,1028,1051,1059):
    # Each probe restarts from this ORIGINAL recorded state. It never consumes
    # an image as the consequence of any earlier proposed v23 command.
    p.stage=2;p.phase='transit';p.pending_category=None;p.recovery.reset();p.route_tracking=None
    p.transit_path=None;p._signed_path=None;p._reverse_route=False;p._lease_cache=None
    p.transit_brake_pending=False;p.committed_staging=None;p.staging_orientation=None;p.handover_scan=None
    p.checker.startup_rotation=False;p.checker.exit_enabled=False
    old=row['v4']['formal_staging_region']
    if old is not None:commit(p,f,pose,old['center'],old['predicted_entry_endpoint'][:2],old['yaw'],old['view_prediction'])
    circle=p._refresh_circle();item=dict(sequence=seq,time_s=stamp,recorded_status=row['status'],
      original_circle_clear=bool(circle.clear(pose)),circle_margin_m=margin(circle,pose),
      source_sequence=None if p.target.fix is None else p.target.fix['sequence'],no_action_executed=True)
    mp=CASE/'maps'/f'{seq:06d}.npz'
    if mp.exists():
     inputs[str(mp.relative_to(R))]=sha(mp)
     with np.load(mp) as a:
      known,occ=p.grid.layers();assert np.array_equal(known,a['single_free']) and np.array_equal(occ,a['single_occupied'])
     snapshot_checks+=1
    if seq in (799,1028):
     p.transit_path=np.asarray(row['v3']['transit_path']);p.transit_role='target'
     plan=p.committed_staging;item['recorded_route_deviation_m']=path_deviation(pose,p.transit_path)
     cmd=p._travel(f,pose,stopped)
     item.update(command=cmd,status=p.status,goal_preserved=p.committed_staging is plan,attempts=p.recovery.attempts)
     assert not cmd.any() and p.status=='v4_reconnect_route_from_current_pose' and p.committed_staging is plan
    elif seq==909:
     selected=p._select_body_recovery(f,pose);path=None if not selected else p.transit_path.copy()
     cmd=p._execute_action(f,pose,stopped) if selected else np.zeros(2)
     item.update(selected=selected,path=path,command=cmd,status=p.status,attempts=p.recovery.attempts,
       continuation=copy.deepcopy(p.recovery.continuation),native_body_and_all_early_brakes=bool(cmd.any() and p._gate(pose,cmd)),
       whole_recovery_body_path=False if path is None else path_clear(p.checker,np.column_stack((path,np.full(len(path),pose[2])))))
     assert selected and cmd[0]<0 and item['native_body_and_all_early_brakes'] and item['whole_recovery_body_path']
    elif seq in (975,1005):
     # Recreate the real prior failure as history, using only its past data.
     failed=rows[880];failure_pose=np.asarray(failed['estimated_pose_se2'])
     p.recovery.remember(g,failure_pose,np.asarray(rows[875]['v3']['transit_path']),88.,'v4_current_circle_observation_required',{})
     p.recovery.reject('v4_current_circle_observation_required',88.,failure_pose,old['center'],{})
     planned=p._select_dock(f,pose);path=None if not planned else p.transit_path.copy()
     cmd=p._transit_command(pose,p.transit_path,.04,endpoint_tolerance=p.op['target_endpoint_tolerance_m'],lookahead=.2)[0] if planned else np.zeros(2)
     pivot_blocked=p._waiting_for_pivot_reference(cmd) if cmd.any() else False
     cert=bool(cmd.any() and not pivot_blocked and p._gate(pose,cmd))
     item.update(planned=planned,path=path,command=cmd,pivot_reference_wait=pivot_blocked,
       native_body_and_all_early_brakes=cert,route_proof=route_proof(p.reserved_routes,path),
       route_recheck=copy.deepcopy(p.recovery.route_recheck),tracking=copy.deepcopy(p.route_tracking.last),
       goal=old['center'],attempts=p.recovery.attempts)
     assert planned and item['route_proof'] and len(path)>=3 and p.recovery.attempts==0
     assert np.allclose(path[-1],old['center']) and (cert or pivot_blocked)
    probes[str(seq)]=item
    (O/'probe_checkpoints.json').write_text(json.dumps(probes,indent=2,default=plain)+'\n')
   if seq%200==0:print(json.dumps(dict(causal_frames=seq+1,commands=commands,elapsed_s=time.monotonic()-start)),flush=True)
  # Independent posthoc diagnosis: these physical states never enter the policy.
  states=np.load(CASE/'states_eval_only.npy');localization=[];inputs[str((CASE/'states_eval_only.npy').relative_to(R))]=sha(CASE/'states_eval_only.npy')
  for seq in (876,1051):
   a=states[np.argmin(abs(states[:,0]-rows[seq-1]['observation_time_s']))];b=states[np.argmin(abs(states[:,0]-rows[seq]['observation_time_s']))]
   localization.append(dict(sequence=seq,estimated_step_m=float(np.linalg.norm(np.array(rows[seq]['estimated_pose_se2'])[:2]-np.array(rows[seq-1]['estimated_pose_se2'])[:2])),
     actual_step_m=float(np.linalg.norm(b[1:3]-a[1:3])),encoder_step_m=float(np.linalg.norm(rows[seq]['v4']['sensor_fusion']['delta'][:2])),posthoc_only=True,localization_fixed=False))
  result=dict(passed=not gate_fail,source_frames=len(rows),original_nonzero_commands=commands,original_gate_failures=gate_fail,
    exact_snapshot_checks=snapshot_checks,probes=probes,semantic_observations=len(semantics),semantic_results=semantics,
    localization_regressions=localization,source_manifest_sha256=sha(C/'source_sha256.json'),inputs_sha256=inputs,
    navigation_runs=0,model_calls=0,actuator_connected=False,policy_uses_GT=False,
    scope='Independent old-state component probes; future archived frames are not outcomes of candidate requests.',elapsed_s=time.monotonic()-start)
  (O/'current_state_probes.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,default=plain)+'\n')
  print(json.dumps(dict(passed=result['passed'],frames=len(rows),original_commands=commands,probes=list(probes),elapsed_s=result['elapsed_s'])),flush=True)
  assert result['passed'] and commands==878
 finally:p.shutdown()
if __name__=='__main__':main()
