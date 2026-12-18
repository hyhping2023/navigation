"""Replay same archived observations through the new track, without actuators."""
import sys,json,copy
from pathlib import Path
import numpy as np
from PIL import Image
O=Path(__file__).resolve().parent;R=O.parents[2];C=R/'depth_method/candidates/rgbd-v4-target-centered-v25'
CASE=R/'classroom_scene/evaluations/kitchen20_sim62_transfer12_v23_20261117_v1/runs/kitchen20_12'
sys.path[:0]=[str(C/'source/depth_method'),str(C/'source/our_method')]
from femto_dev.navigation import NativeFrame,NativeAdapter
from femto_dev.stage2_slam import compose,inverse,relative
from rgbd_v4.faucet_track import FaucetRegionTrack
from rgbd_v4.policy import TargetCenteredPolicy
from types import SimpleNamespace
class Graph:
 def update(self,r):
  d=r['slam'];self.map_from_odom=np.asarray(d['map_from_odom']);self.maps=np.asarray(d['keyframe_map_poses']).reshape(-1,3);self.odoms=np.asarray(d['keyframe_odom_poses']).reshape(-1,3);self.anchor_id=max(0,len(self.maps)-1)
 def source_pose(self,a,p):return compose(inverse(self.map_from_odom),compose(self.maps[a],relative(self.odoms[a],p)))
rows=list(map(json.loads,(CASE/'decisions.jsonl').open()));cfg=json.loads((CASE/'derived_config.json').read_text());cfg['development']['stage2_navigation']['revision']='rgbd-v4-target-centered-dev-v25'
g=Graph();track=FaucetRegionTrack(cfg,'sink',NativeAdapter(cfg),g);out=[];since=None
for r in rows:
 if r['leg']!=1:continue
 g.update(r);pose=np.array(r['estimated_pose_se2']);seq=r['observation_sequence'];stamp=r['observation_time_s'];stopped=max(abs(np.array(r['receiver_applied_vw'])))<=.005
 since=(stamp if since is None else since) if stopped else None
 p=CASE/'inference'/f'{seq:06d}.response.npz'
 if not p.exists():continue
 f=NativeFrame(np.asarray(Image.open(CASE/'rgb'/f'{seq:06d}.png').convert('RGB')),np.load(CASE/'depth_f32'/f'{seq:06d}.npy'),stamp,stamp,stamp,seq)
 with np.load(p) as z:
  ds=[dict(mask=m.copy(),score=float(s)) for m,s in zip(z['masks'],z['scores'])]
  for i,e in enumerate(json.loads(str(z['identity_evidence_json'].item()))):
   if e is not None:ds[i].update(identity_evidence=e,identity_part_mask=z['identity_part_masks'][i].copy())
  track.identity_landmarks=(seq,stamp,[dict(mask=m.copy(),score=float(s),label='faucet') for m,s in zip(z['identity_landmark_masks'],z['identity_landmark_scores'])])
 track.view_refresh_allowed_since_s=since
 source=SimpleNamespace(frame=f,task_epoch=1,category='sink',anchor=g.anchor_id,odom_pose=tuple(pose))
 result=dict(source=source,detections=ds,identity_landmarks=track.identity_landmarks[2],relevance_scores={})
 track.identity_landmarks=None
 owner=SimpleNamespace(semantic_worker=SimpleNamespace(poll=lambda:[result]),v3=cfg['development']['stage2_navigation']['v3'],
  atlas=SimpleNamespace(observe=lambda *a:None,coverage=lambda *a:np.ones(1,bool)),epoch=1,category='sink',target=track,
  bearing_guide=SimpleNamespace(observe=lambda *a:None),odometry=g,semantic_records=[],semantic_last_submission=stamp)
 before=track.fix
 TargetCenteredPolicy.update_semantics(owner,f,pose)
 accepted=track.fix is not before

 out.append(dict(sequence=seq,accepted=accepted,reason=track.association_diagnostics.get('reason'),source=None if track.fix is None else track.fix['sequence'],
  calibration=None if track.faucet_calibration is None else track.faucet_calibration['sequence'],anchor=copy.deepcopy(track.faucet_diagnostic),
  surface=None if track.surface_source is None else track.surface_source['sequence'],view=None if track.latest_observation is None else {k:track.latest_observation[k] for k in ['complete_view','metric_ready','completeness_basis']}))
print(json.dumps(out[-26:],indent=2));(O/'actual_entry_replay.json').write_text(json.dumps(dict(passed=any(r['calibration'] for r in out),observations=out,model_calls=0,navigation_runs=0,scope='Actual TargetCenteredPolicy polling entry with archived same-frame observations; later images are not consequences of candidate actions.'),indent=2)+'\n')
