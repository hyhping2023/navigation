import sys,json,types,math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from rgbnav.lidar_map import LidarMap
from rgbnav.startup_egress import StartupEgressChecker
from rgbnav.startup_observation import StartupObservation
from rgbnav.startup_route_shortcuts import route_metrics,compress
from scripts.replay_ray_refinement import RayReplay
from rgbnav.arc_planner import checked_arc_prefix
source=ROOT/'outputs/startup_escape_20261028_v11/workers/worker_01/policy_outputs/episode_001_sink'
rows=[json.loads(x) for x in (source/'predictions.jsonl').read_text().splitlines()]
config=json.loads((ROOT/'config/method.json').read_text())
row=next(x for x in rows if abs(x['time_s']-9.8)<.01)
g=LidarMap(config);ray=RayReplay(source,rows,config)
with np.load(source/f"frame_{row['frame']:06d}.npz") as data:
 for name in g.FIELDS:setattr(g,name,data[name].copy())
 g.origin=data['origin'].copy();g.time=row['time_s'];g.uncertainty_m=float(data['pose_uncertainty_m'])
 g.ray_refinement=ray.context(row,data);base=data['map_from_base'].copy()
pose=np.r_[base[:2,3],np.arctan2(base[1,0],base[0,0])];checker=StartupEgressChecker(g,[0.,0.])
module=types.ModuleType('rgbnav._frontier_probe');module.__package__='rgbnav'
code=(ROOT/'rgbnav/startup_route.py').read_text().replace('if found is None:return None','self.probe_nodes=nodes\n        if found is None:return None')
exec(compile(code,'<readonly-c1-probe>','exec'),module.__dict__)
r=module.StartupRoute(config);active=row['controller_state']['adaptive_startup']['active_observation']
path=r.plan(checker,pose,.6,.2-active['reverse_distance_m'],2-active['reverse_actions'],-1,time_left=9.7)
print('fullpath',path,'info',r.info,flush=True)
if path is not None:raise SystemExit
nodes=r.probe_nodes;goals=r.goals;initial=float(np.linalg.norm(goals-pose[:2],axis=1).min())
options=[]
for i,(q,parent,cost,travel,rev,direction,blocks) in enumerate(nodes):
 reduction=initial-float(np.linalg.norm(goals-q[:2],axis=1).min())
 if travel<.02 or travel>.10 or reduction<.01:continue
 route=[];j=i
 while j>=0:route.append(nodes[j][0]);j=nodes[j][1]
 route=compress(np.array(route[::-1]));m=route_metrics(route,-1)
 if m['seconds']>5.:continue
 options.append((reduction-.02*m['seconds'],reduction,route,m))
ob=StartupObservation(config);before=ob.site_value(checker,pose);tested=[]
for rank,reduction,route,m in sorted(options,key=lambda x:x[0],reverse=True)[:12]:
 r.begin(route,g.time);cmd,why=r.command(checker,pose,np.zeros(2),g.time,.6,.2-active['reverse_distance_m'])
 tested.append(dict(reduction_m=reduction,path=route.tolist(),metrics=m,end_site=ob.site_value(checker,route[-1]),native_command=cmd.tolist(),native_reason=why,all_edges_checked=checked_arc_prefix(checker,route)[1] is None))
result=dict(case='task_000127_a00',time_s=g.time,current_pose=pose.tolist(),source=str(source),full_route_info=r.info,base_site=before,reachable_nodes=len(nodes),candidate_frontiers=len(options),tested=tested)
(ROOT/'outputs/startup_escape_optimization_20261028_v1/frontier_probe_results.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2),flush=True)
