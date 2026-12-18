"""Track the selected return path on its causal occupancy grid using the v4 finite-route controller."""
from pathlib import Path
import json, math, sys
import numpy as np

out=Path(__file__).resolve().parent
source=out/'trial/frozen_source'
sys.path[:0]=[str(source/'depth_method'),str(source/'our_method')]
from rgbd_v3.geometry import CircleMap
from rgbd_v3.transit_clearance import ReservedRoutes,margin,path_deviation
from rgbd_v3.transit_following import speed_cap
from rgbd_v3.policy import translation_cover
from rgbd_v4.route_tracking import RouteTracking
from rgbdnav.planning import wrap
from rgbd_v4.dual_map import DualRayMap
from rgbd_v4.navigation_checker import ViewReverseChecker
case=out.with_name('v5_memory_return_20261119')/'trial/runs/kitchen20_12'
cfg=json.loads((case/'derived_config.json').read_bytes())
geometry=DualRayMap(cfg)
checker=ViewReverseChecker(geometry,cfg['development']['stage2_navigation']['depth_v2'])
with np.load(case/'maps/001390.npz') as z:
    geometry.origin=z['origin'].copy()
    base_time=float(z['time_s'])
    checker.anchor=z['prior_anchor'].copy()
    geometry.occupied[:,:,0]=z['occupied_2d']
    geometry.hit_z[:]=z['single_obstacle_height_m']
    certified=z['v4_longterm_free'] & z['full_height_free'] & ~z['occupied_2d']
    # The earliest possible observation time is 0; use it for all persistent cells.
    # Drop every local-only or dirty cell, and preserve every current obstacle.
    geometry.stable_free_at[:,:,0][certified]=0.
    geometry.dirty_mask[:,:,0]=z['v3_dirty_map_cells']
    assert geometry.resolution==float(z['resolution'])

    pose=z['pose'].copy()
    circle=CircleMap(z['full_height_free'],z['occupied_2d'],z['origin'],float(z['resolution']),float(z['v3_circle_radius_m']),(z['prior_anchor'],.5))
    assert np.array_equal(circle.allowed,z['v3_circle_center_free'])
    board=next(o for o in json.loads(str(z['v5_semantic_objects_json'])) if o['sequence']==779 and o['label']=='board')
nav=cfg['development']['stage2_navigation']
v3=nav['v3']
op=nav['operable']
rate=cfg['execution']['control_hz']
reserve=v3['transit_tracking_reserve_m']+translation_cover(rate,v3['transit_speed_m_s'],v3['exploration_speed_m_s'])
routes=ReservedRoutes(circle,reserve)
with (case/'decisions.jsonl').open() as stream:
    first,second=(json.loads(next(stream))['observation_time_s'] for _ in range(2))
rate=1.0/(second-first)
path=np.array(json.loads((out/'observation_position_probe.json').read_bytes())['observed_view']['route'])
tracker=RouteTracking(path,routes,v3['clearance_following'])
applied=np.zeros(2);distance=0.;worst=0.;linear_frames=0;position_done=None
checks=0;rejected=[]
for tick in range(2000):
    speed=speed_cap(margin(circle,pose),v3['transit_speed_m_s'],v3['clearance_following'])
    cmd,done=tracker.command(pose,speed,routes,not np.any(applied),endpoint_tolerance=op['target_endpoint_tolerance_m'],lookahead=.2)
    if done:
        if position_done is None:position_done=tick
        dx,dy=np.array(board['center_xy'])-pose[:2]
        error=wrap(math.atan2(dy,dx)-pose[2])
        if abs(error)<=op['staging_yaw_rad']:break
        cap=nav['v4']['center_angular_speed_rad_s']
        cmd=np.array([0.,np.clip(1.5*error,-cap,cap)])
    geometry.time=base_time+tick/rate
    if np.any(cmd):
        checks+=1
        if not checker.certify_native_lease(pose,applied,cmd):
            rejected.append(dict(tick=tick,reason=checker.last_reason,xyyaw=pose.tolist()))
    v,w=cmd
    heading=pose[2]+.5*w/rate
    pose[:2]+=v/rate*np.array([math.cos(heading),math.sin(heading)])
    pose[2]=wrap(pose[2]+w/rate)
    applied=cmd
    distance+=abs(v)/rate
    linear_frames+=int(abs(v)>1e-10)
    worst=max(worst,path_deviation(pose,path))
    assert circle.clear(pose)
else:
    raise RuntimeError('Kinematic route did not finish')
result=dict(scope='causal map, original route tracker, ideal differential drive and exact odometry; no PhysX or navigation execution',
            navigation_runs=0,source_sequence=779,map_sequence=1390,source_route_length_m=float(np.linalg.norm(np.diff(path,axis=0),axis=1).sum()),
            path_distance_m=distance,linear_command_frames=linear_frames,elapsed_model_s=tick/rate,
            final_xyyaw=pose.tolist(),endpoint_error_m=float(np.linalg.norm(pose[:2]-path[-1])),
            bearing_error_deg=float(np.degrees(abs(error))),max_route_deviation_m=worst,all_sampled_centers_map_clear=True,proposed_native_leases=checks,rejected_native_leases=rejected,
            static_braking_passed=not rejected,only_preexisting_persistent_free_cells=True,persistent_timestamp_lower_bound_s=0.)
(out/'local_route_tracking.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
