"""Local planning probe from the original start on an already observed map; no simulated motion."""
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np

OUT = Path(__file__).resolve().parent
CASE = OUT / 'trial/runs/kitchen20_12'
ROOT = OUT / 'trial/frozen_source'
sys.path[:0]=[str(ROOT/'depth_method'),str(ROOT/'our_method')]
from rgbd_v3.geometry import CircleMap
from rgbd_v3.policy import translation_cover
from rgbd_v3.transit_clearance import ReservedRoutes
from rgbd_v4.route_memory import RouteBudget, RoutePlanner
from rgbd_v5.memory import Sighting
from rgbd_v5.policy import MemoryNavigationPolicy

snapshot=CASE/'maps/000705.npz'
cfg=json.loads((CASE/'derived_config.json').read_text())
settings=cfg['development']['stage2_navigation']
with np.load(snapshot) as z:
    circle=CircleMap(z['full_height_free'],z['occupied_2d'],z['origin'],float(z['resolution']),
                     float(z['v3_circle_radius_m']),(z['prior_anchor'],.5))
    assert np.array_equal(circle.allowed,z['v3_circle_center_free'])
    objects=json.loads(str(z['v5_semantic_objects_json']))
    origin=z['prior_anchor']
graph=SimpleNamespace(correction_revision=0,source_pose=lambda anchor,pose:pose)
p=object.__new__(MemoryNavigationPolicy)
p.op=settings['operable']
p.v3=settings['v3']
p.odometry=graph
p.recall_events=[]
cover=translation_cover(cfg['execution']['control_hz'],p.v3['transit_speed_m_s'],p.v3['exploration_speed_m_s'])
routes=ReservedRoutes(circle,p.v3['transit_tracking_reserve_m']+cover)
p._planning_circle=lambda:RoutePlanner(routes,RouteBudget(p.op),graph,70.5)
probes=[]
for label in ('board','sink','fridge'):
    p.prior_sights=[]
    for row in objects:
        if row['label']!=label or row['center_xy'] is None: continue
        view=np.array(row['view_xy']);center=np.array(row['center_xy'])
        sight=Sighting(label,0,np.array([*view,0.]),row['sequence'],row['time_s'],row['bearing_rad'],
                       np.array([*(center-view),0.]),row['score'],row['observations'])
        p.prior_sights.append((row['id'],sight))
    p.recall=None
    p.tried=set()
    selected=p._choose_recall(SimpleNamespace(sequence=705,time_s=70.5),origin)
    path=p.transit_path if selected else None
    probes.append(dict(label=label, selected=selected, path=None if path is None else np.asarray(path).tolist(),
        path_m=0. if path is None else float(np.linalg.norm(np.diff(path,axis=0),axis=1).sum()),
        source_sequence=None if not selected else p.recall['sight'].sequence))
result=dict(snapshot_sequence=705,query_pose=origin.tolist(),registered_circle_grid_exact=True,
            using_parent_tracking_reserve_m=routes.reserve,executed_motion=False,probes=probes)
(OUT/'region_route_probe.json').write_text(json.dumps(result,indent=2)+'\n')
print([(r['label'],r['selected'],round(r['path_m'],2)) for r in probes])
