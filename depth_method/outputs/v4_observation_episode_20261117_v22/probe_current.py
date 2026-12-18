"""Independent causal-map probes at archived v21 states, no new navigation."""
import copy,json,sys,time
from pathlib import Path
import numpy as np
from PIL import Image
from replay_failure import LoggedGraph,read,sha,plain
O=Path(__file__).resolve().parent;R=O.parents[2];C=R/'depth_method/candidates/rgbd-v4-target-centered-v22';CASE=R/'classroom_scene/evaluations/kitchen20_sim62_transfer12_v21_20261117_v1/runs/kitchen20_12'
from rgbd_v4.observation_policy import ObservationPolicy
from rgbd_v4.workarea_view import WorkareaViewTrack
from rgbd_v4.dual_map import DualRayMap
from rgbd_v4.view_refresh_policy import ViewReverseChecker
from rgbd_v4.surface_edge import StoppedEdge
from rgbd_v4.staging_plan import commit
from femto_dev.navigation import NativeFrame

def main():
 cfg=read(CASE/'derived_config.json');nav=cfg['development']['stage2_navigation'];nav['revision']=nav['implementation_revision']=nav['v4']['revision']='rgbd-v4-target-centered-dev-v22'
 p=ObservationPolicy(cfg,'board');g=LoggedGraph();p.odometry=g;p.grid=DualRayMap(cfg,g);p.checker=ViewReverseChecker(p.grid,p.settings['depth_v2']);p.target=WorkareaViewTrack(cfg,'board',p.adapter,g);p.edge=p._new_edge_reference();p.local_edge=StoppedEdge(cfg,p.adapter,g,p._new_edge_reference)
 rows=list(map(json.loads,(CASE/'decisions.jsonl').open()));inputs={str((CASE/n).relative_to(R)):sha(CASE/n) for n in ['derived_config.json','decisions.jsonl']};stationary=None;probes={};start=time.monotonic();pairs=[]
 try:
  for seq,row in enumerate(rows[:678]):
   g.update(row);pose=np.asarray(row['estimated_pose_se2']);stamp=row['observation_time_s'];rgbp=CASE/'rgb'/f'{seq:06d}.png';dp=CASE/'depth_f32'/f'{seq:06d}.npy'
   for path in (rgbp,dp):inputs[str(path.relative_to(R))]=sha(path)
   f=NativeFrame(np.asarray(Image.open(rgbp).convert('RGB')),np.load(dp),stamp,stamp,stamp,seq)
   p.grid.focus_tiles={tuple(t) for t in row['map'].get('focus_tiles_at_integration',[])};p.grid.integrate(p.adapter.aligned_depth_grid(f),pose)
   p.checker.anchor=np.asarray(row['prior_anchor_se2']) if row['prior_anchor_se2'] is not None else None;p.checker.startup_rotation=False
   p.stage=2;p.phase='transit';p.current_applied=np.asarray(row['receiver_applied_vw']);p._local_stamp=stamp
   stopped=bool(np.max(abs(p.current_applied))<=.005);stationary=(stamp if stationary is None else stationary) if stopped else None
   response=CASE/'inference'/f'{seq:06d}.response.npz'
   if response.exists():
    inputs[str(response.relative_to(R))]=sha(response)
    with np.load(response) as z:ds=[dict(mask=m.copy(),score=float(s)) for m,s in zip(z['masks'],z['scores'])]
    orientation=row['v4']['stage2_orientation'];since=orientation.get('observe_since_s') if orientation is not None else None
    p.target.view_refresh_allowed_since_s=(stationary if since is None else since) if stopped else None
    p.target.update_native(f,pose,ds)
   if seq in (597,599):
    p.recovery.reset();p._view_considered_sequence=-1;p.staging_orientation=dict(started_s=stamp,observe_since_s=None)
    old=row['v4']['formal_staging_region'];commit(p,f,pose,old['center'],old['predicted_entry_endpoint'][:2],old['yaw'],old['view_prediction'])
    selected=p._start_view_action(f,pose,p.target.latest_observation)
    cmd=p._execute_action(f,pose,stopped) if selected else np.zeros(2)
    probes['view_selection' if seq==597 else 'view_start']=dict(sequence=seq,time_s=stamp,selected=selected,command=cmd,native_body_and_all_early_brakes=bool(np.any(cmd) and p._gate(pose,cmd)),desired_heading_rad=old['yaw'],remaining_angle_rad=old['yaw']-pose[2],action=copy.deepcopy(p.recovery.active),attempts=p.recovery.attempts,status=p.status,pivot=g.navigation_pivot_diagnostic,no_action_executed=True)
    p.recovery.reset();p.staging_orientation=None;p.committed_staging=None
   if 645<=seq<=652:
    before=p.local_edge.reference;p.local_edge.observe(f,pose,p.target.latest_center(),stopped)
    if p.local_edge.reference is not None and before is not p.local_edge.reference:
     p._commit_surface_reference(p.local_edge.reference,f);pairs.append(copy.deepcopy(p.local_edge.last))
   if seq==652:
    p.recovery.reset();p._view_considered_sequence=-1;p.staging_orientation=dict(started_s=stamp,observe_since_s=None)
    cmd=p._orient_staging(f,pose,stopped)
    probes['fresh_front']=dict(sequence=seq,time_s=stamp,current_stopped=stopped,stage=p.stage,status=p.status,command=cmd,eligible=p.arrival_result.get('eligible',False),local_front=p.local_edge.last,edge=p.edge.diagnostics(pose,stamp),target=p.target.diagnostics(),native_body_and_all_early_brakes=bool(np.any(cmd) and p._gate(pose,cmd)),no_action_executed=True)
    p.staging_orientation=None
   if seq==677:
    p.recovery.reset();p.recovery.reject('v22_wait_for_associated_front',67.6,pose,None,{})
    cmd=p._travel(f,pose,stopped)
    probes['cooldown']=dict(sequence=seq,command=cmd,status=p.status,pending=p.recovery.pending is not None,no_action_executed=True)
   if seq in (597,599,652,677):
    (O/'current_probe_checkpoints.json').write_text(json.dumps(probes,indent=2,default=plain)+'\n')
   if seq%200==0:print(json.dumps(dict(causal_frames=seq+1,elapsed_s=time.monotonic()-start)),flush=True)
  assert not np.any(probes['view_selection']['command']) and not probes['view_selection']['pivot']['enabled']
  assert probes['view_start']['selected'] and probes['view_start']['native_body_and_all_early_brakes']
  assert probes['view_start']['attempts']==0 and probes['view_start']['remaining_angle_rad']>.22
  assert probes['fresh_front']['local_front']['ready'] and probes['fresh_front']['native_body_and_all_early_brakes']
  assert not probes['fresh_front']['eligible'] and probes['fresh_front']['stage']==2
  assert not np.any(probes['cooldown']['command']) and probes['cooldown']['pending']
  result=dict(passed=True,scope='Independent old-state components: old future frames are not the outcome of candidate actions',navigation_runs=0,model_calls=0,source_frames=678,source_manifest_sha256=sha(C/'source_sha256.json'),inputs_sha256=inputs,probes=probes,local_pairs=pairs)
  (O/'current_state_probes.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,default=plain)+'\n');print(json.dumps(probes,default=plain),flush=True)
 finally:p.shutdown()
if __name__=='__main__':main()
