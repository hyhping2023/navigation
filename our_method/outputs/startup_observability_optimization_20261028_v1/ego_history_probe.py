import sys,json,math,numpy as np
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from rgbnav.lidar_map import LidarMap
from rgbnav.startup_information import body_gaps,area
from rgbnav.startup_egress import StartupEgressChecker
from rgbnav.ray_refinement import clip_polygon
from scripts.replay_ray_refinement import RayReplay
results=[]
for name in ['startup_escape_20261028_v12','startup_information_20261028_v1']:
 r=ROOT/'outputs'/name;src=r/'workers/worker_02/policy_outputs/episode_001_sink';rows=[json.loads(x) for x in (src/'predictions.jsonl').read_text().splitlines()];cfg=json.loads((r/'manifest.json').read_text())['adapter_config'];row=rows[-1];ray=RayReplay(src,rows,cfg);g=LidarMap(cfg)
 with np.load(src/f"frame_{row['frame']:06d}.npz") as d:
  for n in g.FIELDS:setattr(g,n,d[n].copy())
  g.origin=d['origin'].copy();g.time=row['time_s'];g.uncertainty_m=float(d['pose_uncertainty_m']);g.ray_refinement=ray.context(row,d);b=d['map_from_base'].copy()
 pose=np.r_[b[:2,3],np.arctan2(b[1,0],b[0,0])];c=StartupEgressChecker(g,[0.,0.]);gaps=body_gaps(c,pose,-.02);history=[]
 for x in rows:
  if x['reason']!='startup_observation_new_scan_ready':continue
  with np.load(src/f"frame_{x['frame']:06d}.npz") as d:b=d['map_from_base'].copy()
  history.append(np.r_[b[:2,3],np.arctan2(b[1,0],b[0,0])])
 values=[]
 for shrink in [0.,.005,.01,.015,.02]:
  remaining=[p.copy() for _,p,_ in gaps]
  for q in history:
   cs,sn=np.cos(q[2]),np.sin(q[2]);rot=np.array([[cs,-sn],[sn,cs]]);a,b,c0,d=cfg['robot']['footprint_xy_m'];a+=shrink;b+=shrink;c0-=shrink;d-=shrink;following=[]
   for poly in remaining:
    inside=poly
    for normal,offset in (([1.,0.],a),([-1.,0.],-c0),([0.,1.],b),([0.,-1.],-d)):
     normal=rot@normal;offset+=float(normal@q[:2]);outside=clip_polygon(inside,-normal,-offset)
     if area(outside)>1e-12:following.append(outside)
     inside=clip_polygon(inside,normal,offset)
   remaining=following
  values.append(dict(shrink_m=shrink,uncovered_area_m2=sum(area(p) for p in remaining)))
 result=dict(evaluation=name,time_s=g.time,gap_area_m2=sum(size for _,_,size in gaps),stopped_body_poses=len(history),values=values);results.append(result);print(json.dumps(result),flush=True)
(ROOT/'outputs/startup_observability_optimization_20261028_v1/ego_history_probe_results.json').write_text(json.dumps(results,indent=2)+'\n')
