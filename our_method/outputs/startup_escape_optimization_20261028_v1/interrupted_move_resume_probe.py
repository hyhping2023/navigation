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

first=next(x for x in rows if abs(x['time_s']-8.9)<.01)
with np.load(source/f"frame_{first['frame']:06d}.npz") as data:b=data['map_from_base'].copy()
start=np.r_[b[:2,3],np.arctan2(b[1,0],b[0,0])]
ob=StartupObservation(config);ob.kind='translation';ob.sign=-1.;ob.length=.02;ob.start=start;ob.reverse_distance=row['controller_state']['adaptive_startup']['active_observation']['reverse_distance_m']
command=ob.choose_command(checker,pose,np.zeros(2),.6)
progress=-float((pose[:2]-start[:2])@[math.cos(start[2]),math.sin(start[2])]);left=.02-progress
result=dict(time_s=g.time,current_pose=pose.tolist(),start_pose=start.tolist(),remaining_m=left,short_remaining_sweep=checker.motion(pose,[-left,0.],1.),safe_native_resume=None if command is None else command.tolist(),full_2cm_sweep=checker.motion(pose,[-.02,0.],1.))
print(json.dumps(result,indent=2))
(ROOT/'outputs/startup_escape_optimization_20261028_v1/interrupted_move_resume_probe.json').write_text(json.dumps(result,indent=2))
