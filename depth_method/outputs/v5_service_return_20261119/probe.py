"""Check the selected service-side return route and earlier brake opportunity on archived data."""
from pathlib import Path
from types import SimpleNamespace
import json,sys
import numpy as np
out=Path(__file__).resolve().parent
root=out/'trial/frozen_source'
sys.path[:0]=[str(root/'depth_method'),str(root/'our_method')]
from rgbd_v3.geometry import CircleMap
from rgbd_v3.transit_clearance import ReservedRoutes
from rgbd_v3.policy import translation_cover
from rgbd_v4.route_memory import RoutePlanner,RouteBudget
from rgbd_v5.memory import ObjectMemory,Sighting
from rgbd_v5.policy import MemoryNavigationPolicy
from rgbd_v4.target import base_points

old=out.with_name('v5_memory_return_20261119')/'trial/runs/kitchen20_12'
last=out.with_name('v5_memory_viewpoint_return_20261119')/'trial/runs/kitchen20_12'
cfg=json.loads((old/'derived_config.json').read_bytes())
graph=SimpleNamespace(source_pose=lambda a,p:np.asarray(p),correction_revision=0)
p=object.__new__(MemoryNavigationPolicy)
p.op=cfg['development']['stage2_navigation']['operable']
p.v3=cfg['development']['stage2_navigation']['v3']
p.odometry=graph
memory=ObjectMemory(cfg)
p.grid=SimpleNamespace(semantic_memory=memory)
arrival=next(r for l in (old/'decisions.jsonl').open() if (r:=json.loads(l))['observation_sequence']==708)
pose=np.array(arrival['estimated_pose_se2'])
target=np.array(arrival['measured_target']['center'])
app=arrival['v4']['actual_entry_trace'][0]
memory.remember_arrival(Sighting('board',0,pose,650,65.,0.,base_points(target[None,:],pose)[0],.9),
                        graph,dict(anchor=0,pose=app,sequence=0),dict(anchor=0,pose=pose,sequence=708))
with np.load(old/'maps/001390.npz') as z:
    pos=z['pose'].copy()
    circle=CircleMap(z['full_height_free'],z['occupied_2d'],z['origin'],float(z['resolution']),float(z['v3_circle_radius_m']),(z['prior_anchor'],.5))
    assert np.array_equal(circle.allowed,z['v3_circle_center_free'])
    mark=next(o for o in json.loads(str(z['v5_semantic_objects_json'])) if o['sequence']==779 and o['label']=='board')
view=np.array([*mark['view_xy'],0.]);new=np.array([*mark['center_xy'],0.])
memory.merge(Sighting('board',0,view,779,77.9,mark['bearing_rad'],base_points(new[None,:],view)[0],mark['score']),graph,set())
routes=ReservedRoutes(circle,p.v3['transit_tracking_reserve_m']+translation_cover(cfg['execution']['control_hz'],p.v3['transit_speed_m_s'],p.v3['exploration_speed_m_s']))
p._planning_circle=lambda:RoutePlanner(routes,RouteBudget(p.op),graph,139.)
p.tried=set();p.no_route={};p.recall_events=[];p.prior_sights=list(enumerate(memory.entries))
assert p._choose_recall(SimpleNamespace(sequence=1390,time_s=139.),pos)
event=p.recall_events[0]
assert event['from_service'] and event['service_sequence']==708 and event['source_sequence']==779
dist=np.linalg.norm(np.diff(p.transit_path,axis=0),axis=1).sum()
rows=[]
for line in (last/'decisions.jsonl').open():
    r=json.loads(line)
    if r['leg']!=1 or r['stage']!=3 or r['status']!='v37_basin_center_and_range_approach':continue
    a=r['v4']
    gap=a['range'].get('front_gap_m',100.)
    if a['arrival'].get('eligible') and .225<gap<=p.sink_stop_gap_m:
        rows.append(dict(seq=r['observation_sequence'],time_s=r['observation_time_s'],gap_m=gap))
assert rows
res=dict(scope='historical snapshots, no new motion',return_event=event,path_m=float(dist),
         arrival_pose=pose.tolist(),stored_entry_pose=app,former_sink_additional_stop_opportunities=rows)
(out/'replay.json').write_text(json.dumps(res,indent=2)+'\n')
print(event,'route m',dist,'eligible frames',len(rows),rows[-1])
