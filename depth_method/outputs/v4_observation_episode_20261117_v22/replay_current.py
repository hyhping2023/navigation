"""Tracker-only replay on actual v21 observations; poses remain the OLD run."""
import copy,hashlib,json,sys
from pathlib import Path
import numpy as np
from PIL import Image
O=Path(__file__).resolve().parent;R=O.parents[2];C=R/'depth_method/candidates/rgbd-v4-target-centered-v22';CASE=R/'classroom_scene/evaluations/kitchen20_sim62_transfer12_v21_20261117_v1/runs/kitchen20_12'
sys.path[:0]=[str(C/'source/depth_method'),str(C/'source/our_method')]
from femto_dev.navigation import NativeAdapter,NativeFrame
from femto_dev.stage2_slam import compose,inverse,relative
from rgbd_v4.associated_surface import SurfaceRegionTrack
from rgbd_v4.workarea_view import WorkareaViewTrack
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def plain(v):
 if isinstance(v,np.ndarray):return v.tolist()
 if isinstance(v,np.generic):return v.item()
 raise TypeError(type(v).__name__)
class LoggedGraph:
 def update(self,d):
  self.map_from_odom=np.asarray(d['map_from_odom']);self.maps=np.asarray(d['keyframe_map_poses']).reshape(-1,3);self.odoms=np.asarray(d['keyframe_odom_poses']).reshape(-1,3);self.anchor_id=max(0,len(self.maps)-1)
 def source_pose(self,anchor,pose):return compose(inverse(self.map_from_odom),compose(self.maps[anchor],relative(self.odoms[anchor],pose)))
def main():
 config=read(CASE/'derived_config.json');rows=list(map(json.loads,(CASE/'decisions.jsonl').open()));g=LoggedGraph();a=NativeAdapter(config)
 tracks=dict(v21=SurfaceRegionTrack(config,'board',a,g),v22=WorkareaViewTrack(config,'board',a,g));stationary=None;observations=[];inputs={str((CASE/n).relative_to(R)):sha(CASE/n) for n in ['derived_config.json','decisions.jsonl']}
 for i,r in enumerate(rows):
  stopped=np.max(np.abs(r['receiver_applied_vw']))<=.005;stationary=(r['observation_time_s'] if stationary is None else stationary) if stopped else None
  f=CASE/'inference'/f'{i:06d}.response.npz'
  if not f.exists():continue
  rgbp=CASE/'rgb'/f'{i:06d}.png';dp=CASE/'depth_f32'/f'{i:06d}.npy'
  for p in [f,rgbp,dp]:inputs[str(p.relative_to(R))]=sha(p)
  g.update(r['slam']);stamp=r['observation_time_s'];pose=np.asarray(r['estimated_pose_se2']);frame=NativeFrame(np.asarray(Image.open(rgbp).convert('RGB')),np.load(dp),stamp,stamp,stamp,i)
  with np.load(f) as z:ds=[dict(mask=m.copy(),score=float(s)) for m,s in zip(z['masks'],z['scores'])]
  ori=r['v4']['stage2_orientation'];since=(ori.get('observe_since_s') if ori is not None else stationary) if stopped else None
  item=dict(sequence=i,time_s=stamp,stopped=bool(stopped))
  for name,t in tracks.items():
   t.view_refresh_allowed_since_s=(stationary if name=='v22' and since is None and stopped else since);accepted=t.update_native(frame,pose,ds)
   item[name]=dict(accepted=bool(accepted),association=t.association_diagnostics.copy(),latest=copy.deepcopy(t.latest_observation),surface=t.diagnostics()['surface_source'],source=None if t.fix is None else t.fix['sequence'],extent_source=None if getattr(t,'view_extent',None) is None else t.view_extent['sequence'])
  observations.append(item)
 result=dict(passed=True,navigation_runs=0,model_calls=0,ground_truth_used=False,scope='Module replay at archived poses; not a new trajectory or arrival proof',inputs_sha256=inputs,observations=len(observations),details=observations)
 result['accepted_sequences']={k:[r['sequence'] for r in observations if r[k]['accepted']] for k in tracks}
 result['new_surface_after_545']=[r['sequence'] for r in observations if r['sequence']>545 and r['v22']['surface'] is not None and r['v22']['surface']['sequence']==r['sequence']]
 assert result['accepted_sequences']['v21']==[355,530]
 (O/'current_observation_replay.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,default=plain)+'\n')
 print(json.dumps({k:v for k,v in result.items() if k not in ['inputs_sha256','details']}))
 for r in observations:
  if r['sequence'] in [530,550,595,640,645,650,680]:print(json.dumps(dict(sequence=r['sequence'],latest=r['v22']['latest'],association=r['v22']['association']),default=plain))
if __name__=='__main__':main()
