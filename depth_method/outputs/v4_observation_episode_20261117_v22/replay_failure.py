"""Independent original-state probes; subsequent old frames are not new action outcomes."""
import hashlib,json,math,sys,time
from pathlib import Path
import numpy as np
from PIL import Image
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2]
C=ROOT/'depth_method/candidates/rgbd-v4-target-centered-v22'
CASE=ROOT/'classroom_scene/evaluations/kitchen20_sim62_transfer12_v19_20261116_v1/runs/kitchen20_12'
sys.path[:0]=[str(C/'source/depth_method'),str(C/'source/our_method')]
from femto_dev.navigation import NativeFrame
from femto_dev.stage2_slam import compose,inverse,relative
from rgbd_v4.observation_policy import ObservationPolicy as UnifiedWorkareaPolicy
from rgbd_v4.observation_config import REVISION
from rgbd_v4.unified_config import RETIRED_PROFILE,RETIRED_SETTINGS
from rgbd_v4.associated_surface import AssociatedSurfaceEdge
from rgbd_v4.workarea_view import WorkareaViewTrack as SurfaceRegionTrack
from rgbd_v4.surface_edge import StoppedEdge
from rgbd_v4.dual_map import DualRayMap
from rgbd_v4.view_refresh_policy import ViewReverseChecker

def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def plain(v):
 if isinstance(v,np.ndarray):return v.tolist()
 if isinstance(v,np.generic):return v.item()
 raise TypeError(type(v).__name__)
class LoggedGraph:
 def update(self,row):
  data=row['slam'];self.correction_revision=data['correction_revision']
  self.map_from_odom=np.asarray(data['map_from_odom']);self.maps=np.asarray(data['keyframe_map_poses']).reshape(-1,3)
  self.odoms=np.asarray(data['keyframe_odom_poses']).reshape(-1,3);self.anchor_id=max(0,len(self.maps)-1)
  self.navigation_pivot_diagnostic=row['v4']['pivot_reference'];self.stationary_rotation=bool(self.navigation_pivot_diagnostic.get('enabled'))
  self.translation_handover_diagnostic=data.get('v4_translation_handover',{})
 def source_pose(self,anchor,pose):return compose(inverse(self.map_from_odom),compose(self.maps[anchor],relative(self.odoms[anchor],pose)))
 def translation_handover_ready(self,frame):return self.translation_handover_diagnostic.get('ready',False)

def configuration():
 config=read(CASE/'derived_config.json');nav=config['development']['stage2_navigation']
 nav['revision']=nav['implementation_revision']=nav['v4']['revision']=REVISION
 for k in RETIRED_PROFILE:nav['v4'].pop(k,None)
 for k in RETIRED_SETTINGS:nav['operable'].pop(k,None)
 return config

def main():
 started=time.monotonic();config=configuration();p=UnifiedWorkareaPolicy(config,'board');graph=LoggedGraph()
 p.odometry=graph;p.grid=DualRayMap(config,graph);p.checker=ViewReverseChecker(p.grid,p.settings['depth_v2'])
 p.target=SurfaceRegionTrack(config,'board',p.adapter,graph);p.edge=p._new_edge_reference()
 p.local_edge=StoppedEdge(config,p.adapter,graph,p._new_edge_reference)
 rows=[json.loads(s) for s in (CASE/'decisions.jsonl').open()]
 inputs={str(x.relative_to(ROOT)):sha(x) for x in (CASE/'decisions.jsonl',CASE/'derived_config.json')}
 observations=[];samples=[];stationary=None;arrival=None;recovery=None
 try:
  for seq,row in enumerate(rows[:1066]):
   graph.update(row);pose=np.asarray(row['estimated_pose_se2']);stamp=row['observation_time_s']
   rgbp=CASE/'rgb'/f'{seq:06d}.png';dp=CASE/'depth_f32'/f'{seq:06d}.npy'
   for path in (rgbp,dp):inputs[str(path.relative_to(ROOT))]=sha(path)
   f=NativeFrame(np.asarray(Image.open(rgbp).convert('RGB')),np.load(dp),stamp,stamp,stamp,seq)
   p.grid.focus_tiles={tuple(t) for t in row['map'].get('focus_tiles_at_integration',[])}
   p.grid.integrate(p.adapter.aligned_depth_grid(f),pose)
   p.checker.anchor=np.asarray(row['prior_anchor_se2']) if row['prior_anchor_se2'] is not None else None
   p.checker.startup_rotation=False
   stopped=bool(np.max(np.abs(row['receiver_applied_vw']))<=.005)
   stationary=(stamp if stationary is None else stationary) if stopped else None
   response=CASE/'inference'/f'{seq:06d}.response.npz'
   if seq<=792 and response.exists():
    inputs[str(response.relative_to(ROOT))]=sha(response)
    with np.load(response) as d:
     detections=[dict(mask=m.copy(),score=float(s)) for m,s in zip(d['masks'],d['scores'])]
     for i,e in enumerate(json.loads(str(d['identity_evidence_json'].item()))):
      if e is not None:detections[i].update(identity_evidence=e,identity_part_mask=d['identity_part_masks'][i].copy())
    orientation=row['v4']['stage2_orientation']
    p.target.view_refresh_allowed_since_s=(orientation.get('observe_since_s') if orientation is not None else stationary) if stopped else None
    accepted=p.target.update_native(f,pose,detections)
    observations.append(dict(sequence=seq,accepted=accepted,association=p.target.association_diagnostics.copy(),surface=p.target.diagnostics()['surface_source']))
   if seq in (570,780,785,790):
    ref=AssociatedSurfaceEdge(config,p.adapter,graph,p.target)
    ref.update(f,pose,p.target.latest_center())
    samples.append(dict(sequence=seq,edge=ref.diagnostics(pose,stamp)))
   if seq==785:
    # Enter the held local reference only after the actual complete stopped pair.
    assert stopped and p.target.fix['sequence']==785 and p.target.confirmed(stamp)
    assert p.target.association_diagnostics['confirmation_sequences']==[780,785]
    p.target.begin_local_reference(stamp)
   if 780<=seq<=792:
    before=p.local_edge.reference
    p.local_edge.observe(f,pose,p.target.latest_center(),stopped)
    if p.local_edge.reference is not None and p.local_edge.reference is not before:p._commit_surface_reference(p.local_edge.reference,f)
   if seq==792:
    p.stage=3;p.phase='entry_turn';p.current_applied=np.asarray(row['receiver_applied_vw']);p._local_stamp=stamp
    p.edge_diagnostic=p.edge.diagnostics(pose,stamp)
    cmd=p._align(f,pose,stopped)
    arrival=dict(sequence=seq,time_s=stamp,recorded_status=row['status'],candidate_status=p.status,
      arrived=p.terminal,arrival=p.arrival_result,edge=p.edge_diagnostic,local_pair=p.local_edge.last,
      command_vw=cmd,native_body_and_all_early_brakes=p._gate(pose,cmd),
      target_track=p.target.diagnostics(),surface_source=p.target.diagnostics()['surface_source'],
      planning_and_local_reference_identical=p.edge is p.local_edge.reference,
      complete_view_confirmation_sequences=[780,785],local_reference_source_sequence=p.target.local_reference['sequence'],
      no_action_executed=True)
    print(json.dumps(dict(arrival_probe=arrival),default=plain),flush=True)
    assert not p.terminal and not p.arrival_result['eligible']
    assert cmd[0]==0 and cmd[1]>0 and arrival['native_body_and_all_early_brakes']
   if seq==1065:
    # Independent original old state; never integrate a candidate action result.
    p.stage=2;p.phase='transit';p.current_applied=np.asarray(row['receiver_applied_vw']);p.recovery.reset()
    p.transit_path=None;p._signed_path=None;p._lease_cache=None;p._reverse_route=False
    circle=p._refresh_circle();clear=circle.clear(pose)
    selected=p._select_body_recovery(f,pose)
    path=None if not selected else p.transit_path.copy()
    cmd=p._execute_action(f,pose,stopped) if selected else np.zeros(2)
    certificate=bool(selected and np.any(cmd) and p._gate(pose,cmd))
    recovery=dict(sequence=seq,time_s=stamp,current_circle_clear=clear,selected=selected,path=path,
      path_length_m=None if path is None else float(np.linalg.norm(path[-1]-path[0])),
      endpoint_circle_clear=False if path is None else circle.clear(path[-1],p.op['target_endpoint_tolerance_m']),
      returned_command_vw=cmd,native_body_and_all_early_brakes=certificate,status=p.status,
      attempts=p.recovery.attempts,budget=p.recovery.diagnostics(),
      localization_handover_record=graph.translation_handover_diagnostic,no_action_executed=True)
    print(json.dumps(dict(recovery_probe=recovery),default=plain),flush=True)
   if seq%200==0:print(json.dumps(dict(causal_frames=seq+1,elapsed_s=time.monotonic()-started)),flush=True)
  result=dict(passed=bool(arrival and not arrival['arrived'] and recovery['selected'] and recovery['native_body_and_all_early_brakes']),
   scope='Independent recorded-state components; no alternative navigation trajectory.',navigation_runs=0,model_calls=0,
   GT_policy_input=False,future_frames_used=False,source_frames=1066,
   source_manifest_sha256=sha(C/'source_sha256.json'),arrival_probe=arrival,recovery_probe=recovery,
   semantic_observations=len(observations),accepted_sequences=[r['sequence'] for r in observations if r['accepted']],
   observations=observations,edge_samples=samples,inputs_sha256=inputs,elapsed_s=time.monotonic()-started,
   limitations='Original estimated poses and causal map integration are used. Localization is not rerun. New requests were not executed; later archived observations are not their consequences.')
  (OUT/'failure_replay.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,default=plain)+'\n')
  assert result['passed']
 finally:p.shutdown()
if __name__=='__main__':main()
