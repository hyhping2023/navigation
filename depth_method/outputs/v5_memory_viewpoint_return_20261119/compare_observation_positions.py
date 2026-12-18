"""Re-evaluate the first run's return handover using each prepared controller and its own sources."""
from pathlib import Path
from types import SimpleNamespace
import json
import subprocess
import sys

import numpy as np

OUT = Path(__file__).resolve().parent
OLD = OUT.with_name('v5_memory_return_20261119')


def probe(trial):
    root = trial/'frozen_source'
    sys.path[:0] = [str(root/'depth_method'),str(root/'our_method')]
    from rgbd_v3.geometry import CircleMap
    from rgbd_v3.policy import translation_cover
    from rgbd_v3.transit_clearance import ReservedRoutes
    from rgbd_v4.route_memory import RouteBudget,RoutePlanner
    from rgbd_v5.memory import Sighting
    from rgbd_v5.policy import MemoryNavigationPolicy

    case=OLD/'trial/runs/kitchen20_12'
    cfg=json.loads((case/'derived_config.json').read_text())
    with np.load(case/'maps/001390.npz') as z:
        pose=z['pose']
        circle=CircleMap(z['full_height_free'],z['occupied_2d'],z['origin'],float(z['resolution']),
                         float(z['v3_circle_radius_m']),(z['prior_anchor'],.5))
        assert np.array_equal(circle.allowed,z['v3_circle_center_free'])
        rows=json.loads(str(z['v5_semantic_objects_json']))
    settings=cfg['development']['stage2_navigation']
    p=object.__new__(MemoryNavigationPolicy)
    p.op,p.v3=settings['operable'],settings['v3']
    graph=SimpleNamespace(correction_revision=0,source_pose=lambda anchor,pose:pose)
    p.odometry=graph
    cover=translation_cover(cfg['execution']['control_hz'],p.v3['transit_speed_m_s'],p.v3['exploration_speed_m_s'])
    routes=ReservedRoutes(circle,p.v3['transit_tracking_reserve_m']+cover)
    p._planning_circle=lambda:RoutePlanner(routes,RouteBudget(p.op),graph,139.)
    p.prior_sights=[]
    for r in rows:
        if r['label']!='board':
            continue
        view=np.array(r['view_xy'])
        point=None if r['center_xy'] is None else np.array([*(np.array(r['center_xy'])-view),0.])
        p.prior_sights.append((r['id'],Sighting('board',0,np.array([*view,0.]),r['sequence'],r['time_s'],
                                               r['bearing_rad'],point,r['score'],r['observations'])))
    p.tried=set()
    p.recall_events=[]
    assert p._choose_recall(SimpleNamespace(sequence=1390,time_s=139.),pose)
    path=p.transit_path
    return dict(origin=pose.tolist(),viewpoint=p.recall_events[-1]['viewpoint'],
                source_sequence=p.recall['sight'].sequence,
                path_m=0. if path is None else float(np.linalg.norm(np.diff(path,axis=0),axis=1).sum()),
                route=None if path is None else path.tolist())


if __name__=='__main__':
    if len(sys.argv)>1:
        print(json.dumps(probe(Path(sys.argv[1]))))
    else:
        runs=[json.loads(subprocess.check_output([sys.executable,__file__,str(folder/'trial')])) for folder in (OLD,OUT)]
        assert runs[0]['source_sequence']==runs[1]['source_sequence']==779
        assert runs[0]['path_m']==0 and runs[1]['path_m']>1
        data=dict(snapshot_sequence=1390,original=runs[0],observed_view=runs[1],executed_motion=False)
        (OUT/'observation_position_probe.json').write_text(json.dumps(data,indent=2)+'\n')
        print(json.dumps(data))
