"""A route may change without changing its measured-map destination.

The horizontal envelope is a visibility prediction from a complete RGB mask
and its measured median depth. It neither proves future visibility nor creates
obstacle/free cells, identity evidence, or a measured centre for a clipped mask.
"""
import math
import numpy as np
from rgbdnav.contracts import transform
from .target import base_points, world_points
from .endpoint_staging import optical_point


def capture_extent(track, frame, pose):
    association=track.association_diagnostics
    if not association.get('accepted') or not association.get('horizontal_complete'):
        return
    bounds=association.get('bounds')
    if bounds is None or track.source is None or track.fix is None:return
    optical=transform(track.source['point'][None,:],track.rgb_from_base)[0]
    if not np.isfinite(optical).all() or optical[2]<=0:return
    k=track.adapter.kr;z=float(optical[2]);v=float(association['center_y'])
    # Retain actual full horizontal mask limits, not just its centre/quantiles.
    rays=np.array([[(u+.5-k[0,2])*z/k[0,0],(v+.5-k[1,2])*z/k[1,1],z]
        for u in (bounds[0],bounds[2])])
    points=transform(rays,np.linalg.inv(track.rgb_from_base))
    source=track.source
    track.view_extent=dict(anchor=source['anchor'],pose=source['pose'].copy(),
        points=points,sequence=int(frame.sequence),time_s=float(frame.time_s),
        source_kind='complete_mask_rays_at_measured_median_depth',
        prediction_only=True,free_space_authority=False)


def predicted_extent(track, point, yaw, border):
    source=getattr(track,'view_extent',None)
    if source is None:return dict(available=False,reason='no_complete_extent',penalty=1.)
    pose=track.odometry.source_pose(source['anchor'],source['pose'])
    world=world_points(source['points'],pose)
    optical=np.array([optical_point(p,point,yaw,track.rgb_from_base) for p in world])
    if not np.isfinite(optical).all() or np.any(optical[:,2]<=0):
        return dict(available=True,reason='extent_behind_camera',fits=False,penalty=2.,
            source_sequence=source['sequence'],source_time_s=source['time_s'])
    k=track.adapter.kr;width=track.config['development']['rgb']['width']
    projected=(optical@k.T)[:,0]/optical[:,2]/width
    lo,hi=float(projected.min()),float(projected.max())
    violation=max(0.,border-lo)+max(0.,hi-(1-border))
    return dict(available=True,reason='predicted_full_mask_extent',fits=violation<=0,
        horizontal_bounds_fraction=[lo,hi],penalty=float(violation),
        source_sequence=source['sequence'],source_time_s=source['time_s'],
        prediction_only=True,free_space_authority=False)


def commit(policy, frame, pose, point, endpoint, yaw, view, *, edge_referenced=True, offset_approach=None):
    anchor=int(policy.odometry.anchor_id)
    record=dict(anchor=anchor,pose=np.asarray(pose,float).copy(),
        point=base_points(np.array([[*point,0.]]),pose)[0],
        endpoint=base_points(np.array([[*endpoint,0.]]),pose)[0],
        relative_yaw=float(math.remainder(yaw-pose[2],2*math.pi)),
        committed_s=float(frame.time_s),source_sequence=policy.target.fix['sequence'],
        source_time_s=policy.target.fix['time_s'],view_prediction=view,
        plan_id=policy.staging_plan_generation+1,edge_referenced=bool(edge_referenced))
    if offset_approach is not None:
        record['offset_approach']=dict(offset_approach)
    policy.staging_plan_generation+=1;policy.committed_staging=record
    policy.staging_plan_events.append(dict(event='committed',time_s=float(frame.time_s),
        plan_id=record['plan_id'],center=np.asarray(point).tolist()))
    policy.staging_plan_events=policy.staging_plan_events[-32:]
    return resolve(policy)


def resolve(policy):
    record=policy.committed_staging
    if record is None:return None
    pose=policy.odometry.source_pose(record['anchor'],record['pose'])
    point=world_points(record['point'][None,:],pose)[0,:2]
    endpoint=world_points(record['endpoint'][None,:],pose)[0,:2]
    yaw=math.remainder(pose[2]+record['relative_yaw'],2*math.pi)
    region=dict(center=point.tolist(),yaw=float(yaw),edge_referenced=record.get('edge_referenced',True),
        purpose='formal_staging',plan_id=record['plan_id'],
        committed_s=record['committed_s'],source_sequence=record['source_sequence'],
        source_time_s=record['source_time_s'],predicted_entry_endpoint=[*endpoint,float(yaw)],
        view_prediction=record['view_prediction'])
    if 'offset_approach' in record:region['offset_approach']=dict(record['offset_approach'])
    return region


def release(policy, reason, stamp):
    if policy.committed_staging is not None:
        policy.staging_plan_events.append(dict(event='released',time_s=float(stamp),
            plan_id=policy.committed_staging['plan_id'],reason=reason))
        policy.staging_plan_events=policy.staging_plan_events[-32:]
    policy.committed_staging=None


def reconnect(policy, frame, pose):
    region=resolve(policy)
    if region is None:return False
    point=np.asarray(region['center']);circle=policy._planning_circle()
    if not circle.clear(point):
        release(policy,'current_map_blocks_committed_staging',frame.time_s)
        return False
    if policy.recovery.blocked(point,frame.time_s):
        release(policy,'current_safety_recovery_blocks_committed_staging',frame.time_s)
        return False
    path=circle.plan(pose,point)
    if path is None:
        # No path is a reason to stop/observe, not permission to silently move
        # the destination using a new semantic centre.
        policy.staging_plan_events.append(dict(event='route_unavailable',
            time_s=float(frame.time_s),plan_id=region['plan_id']))
        policy.staging_plan_events=policy.staging_plan_events[-32:]
        return False
    policy.transit_path=path;policy.transit_role='target'
    policy.staging_heading=region['yaw'];policy.staging_region=region
    policy.staging_plan_events.append(dict(event='route_reconnected',
        time_s=float(frame.time_s),plan_id=region['plan_id'],center=region['center']))
    policy.staging_plan_events=policy.staging_plan_events[-32:]
    return True
