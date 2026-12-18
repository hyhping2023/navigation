from pathlib import Path
import sys,json,types,numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from rgbnav.lidar_map import LidarMap
from rgbnav.startup_egress import StartupEgressChecker
from scripts.replay_ray_refinement import RayReplay
from rgbnav.startup_route_shortcuts import shorten,route_metrics
from rgbnav.arc_planner import checked_arc_prefix
src=ROOT/'outputs/startup_escape_20261028_v12/workers/worker_02/policy_outputs/episode_001_sink'
rows=[json.loads(s) for s in (src/'predictions.jsonl').read_text().splitlines()];row=min(rows,key=lambda x:abs(x['time_s']-9.8));cfg=json.loads((ROOT/'config/method.json').read_text());ray=RayReplay(src,rows,cfg);g=LidarMap(cfg)
with np.load(src/f"frame_{row['frame']:06d}.npz") as d:
 for n in g.FIELDS:setattr(g,n,d[n].copy())
 g.origin=d['origin'].copy();g.time=row['time_s'];g.uncertainty_m=float(d['pose_uncertainty_m']);g.ray_refinement=ray.context(row,d);b=d['map_from_base'].copy()
pose=np.r_[b[:2,3],np.arctan2(b[1,0],b[0,0])];checker=StartupEgressChecker(g,[0.,0.]);active=row['controller_state']['adaptive_startup']['active_observation'];left=.2-active['reverse_distance_m'];sign=-1
s=(ROOT/'rgbnav/startup_route.py').read_text().replace('q[0]/.015','q[0]/.005').replace('q[1]/.015','q[1]/.005').replace('q[2]/.10)%63','q[2]/.05)%126').replace('reverse/.02','reverse/.01').replace('(.025,-.02)','(.01,-.01)').replace('(0.,-.10,.10,-.20,.20)','(0.,-.04,.04,-.08,.08)').replace('[(0.,-.12),(0.,.12)]','[(0.,-.06),(0.,.06)]').replace('5000 if precise','8000 if precise').replace('(30. if precise','(45. if precise')
m=types.ModuleType('rgbnav._subcm_probe');m.__package__='rgbnav';exec(compile(s,'<subcm-readonly-probe>','exec'),m.__dict__);r=m.StartupRoute(cfg);path=r.spatial_plan(checker,pose,.53,left,2-active['reverse_actions'],sign,precise=True)
result=dict(scope='Read-only finer search on already executed C1 map; no physical execution and no control changes',source=str(src),time_s=g.time,pose=pose.tolist(),position_key_resolution_m=.005,yaw_key_resolution_rad=.05,primitive_distance_m=.01,info=r.info,path=None)
if path is not None:
 path,details=shorten(checker,path,r.goals,.53,left,2-active['reverse_actions'],sign);result.update(path=path.tolist(),metrics=route_metrics(path,sign),shortcut=details,full_edges_checked=checked_arc_prefix(checker,path)[1] is None);r.begin(path,g.time);cmd,why=r.command(checker,pose,np.zeros(2),g.time,.53,left);result.update(first_command=cmd.tolist(),first_command_reason=why)
(ROOT/'outputs/startup_escape_optimization_20261028_v1/subcm127_probe_results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2),flush=True)
