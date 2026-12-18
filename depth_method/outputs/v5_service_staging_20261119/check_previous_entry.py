"""Re-evaluate the original centered staging locations on the previous run's recorded map."""
import json
import sys
from pathlib import Path
import numpy as np

out = Path(__file__).resolve().parent
base = out/'trial/frozen_source'
sys.path[:0] = [str(base/'depth_method'), str(base/'our_method')]
from rgbd_v3.geometry import CircleMap
from rgbd_v3.transit_clearance import ReservedRoutes
from rgbd_v3.policy import translation_cover
from rgbd_v4.endpoint_staging import centered_lateral
from rgbd_v5.policy import MemoryNavigationPolicy

case = out.with_name('v5_service_return_20261119')/'trial/runs/kitchen20_12'
policy = MemoryNavigationPolicy(json.loads((case/'derived_config.json').read_bytes()), 'board')
row = next(r for l in (case/'decisions.jsonl').open()
           if (r:=json.loads(l))['observation_sequence']==1707)
assert row['status']=='v4_no_reachable_facing_region' and row['v4']['local_surface_edge']['ready']
with np.load(case/'maps/001705.npz') as z:
    circle = CircleMap(z['full_height_free'],z['occupied_2d'],z['origin'],float(z['resolution']),
                       float(z['v3_circle_radius_m']),(z['prior_anchor'],.5))
    assert np.array_equal(circle.allowed,z['v3_circle_center_free'])
    memory = next(x for x in json.loads(str(z['v5_semantic_objects_json']))
                  if x['label']=='board' and x['service_view'] is not None)
reserve = policy.v3['transit_tracking_reserve_m'] + translation_cover(
    policy.config['execution']['control_hz'],policy.v3['transit_speed_m_s'],policy.v3['exploration_speed_m_s'])
routes = ReservedRoutes(circle, reserve)
p = np.array(row['estimated_pose_se2'])
t = np.array(row['measured_target']['center'])
edge = row['v4']['workarea_edge']
n, side = np.array(edge['normal']), np.array(edge['tangent'])
front = max(box['center'][0]+box['size'][0]/2 for box in policy.config['robot']['collision_boxes_base'])
gap = policy.v4['desired_gap_m']
goal = t[:2]+n*((np.array(edge['point'])-t[:2])@n + front + gap)
ideal = centered_lateral(t,goal,edge['yaw'],side,policy.target.rgb_from_base)
checks = [dict(staging_gap=g,lateral=ideal+offset,within_lateral_limit=abs(ideal+offset)<=.3,
               clear=bool(routes.clear(goal+side*(ideal+offset)+n*(g-gap))))
          for g in (.40,.45,.50) for offset in (0.,-.02,.02,-.04,.04)]
dist_entry = float(np.linalg.norm(p[:2]-memory['service_view']['approach'][:2]))
dist_obj = float(np.linalg.norm(t[:2]-memory['center_xy']))
assert dist_entry <= policy.op['target_endpoint_tolerance_m'] and dist_obj <= policy.v4['instance_association_radius_m']
result = dict(archived_case='v5_service_return_20261119',scope='previous physical run, saved map and current geometry; no new motion',
              map_sequence=1705,decision_sequence=1707,status=row['status'],
              current_center_sequence=row['measured_target']['sequence'],current_depth_points=row['measured_target']['depth_points'],
              current_surface_pair=row['v4']['local_surface_edge']['sequences'],
              service_sequence=memory['service_view']['sequence'],current_to_service_entry_m=dist_entry,
              confirmed_to_remembered_object_m=dist_obj,current_circle_clear=bool(circle.clear(p)),
              candidate_clear_count=sum(c['clear'] and c['within_lateral_limit'] for c in checks),
              candidate_count=len(checks),candidates=checks)
(out/'previous_entry.json').write_text(json.dumps(result,indent=2)+'\n')
print(dist_entry,dist_obj,result['candidate_clear_count'],len(checks))
