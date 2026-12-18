"""Check a current-pose stop and final turn without searching another route.

Only estimated C1 pose, current occupancy and estimated target inputs are
accepted. This certificate is not arrival: stopped current images must still
confirm the target. The original scan timestamp is never renewed.
"""
import math
import numpy as np

from .clearance_recovery import RecoveryChecker
from .curvature_map import advance
from .motion_lease import discrete_motion_commands,leased_motion_safe
from .waypoint_navigator import wrap


def current_edge_parking(navigator,grid,pose,target,t,front,*,standoff_slack_m=.15):
    if (front is None or not front.get('edge_alignment_confirmed')
            or not target.confirmed(t) or not getattr(target,'object_position_verified',False)
            or not navigator.precision_quality_good):return None
    config=navigator.config;settings=config['edge_alignment'];normal=np.asarray(front['normal_xy'])
    if not 0.<=t-front.get('range_sensor_time_s',-1e6)<=settings.get('candidate_memory_s',settings['confirmation_memory_s']):
        return None
    tangent=np.array([-normal[1],normal[0]]);center=np.asarray(front['center_xy'])
    lateral_limit=settings.get('current_pose_lateral_tolerance_m',settings['capture_lateral_tolerance_m'])
    checker=RecoveryChecker(grid);velocity=navigator.safety_velocity
    minimum=max(min(config['axis_docking']['standoffs_m']),navigator.depth_guard_floor,
        front.get('minimum_target_standoff_m',0.))
    # Most travel frames are far from a parking pose. Reject these before
    # doing a full brake/turn query, using a conservative stop-distance bound.
    reach=(velocity[0]**2/(2*config['execution']['linear_acceleration_m_s2'])
        +abs(velocity[0])/config['execution']['control_hz']+.02)
    rough=np.asarray(pose[:2])-center
    if (not minimum-.015-reach<=rough@normal<=minimum+standoff_slack_m+reach
            or abs(rough@tangent)>lateral_limit+reach):return None
    if not leased_motion_safe(checker,pose,velocity,[0.,0.]):return None
    stopped=np.asarray(pose,float).copy()
    for command in discrete_motion_commands(config['execution'],velocity,[0.,0.],0.):
        stopped=advance(stopped,command,1./config['execution']['control_hz'])
    offset=stopped[:2]-center;distance=float(offset@normal);lateral=float(offset@tangent)
    if (not minimum-.015<=distance<=minimum+standoff_slack_m
            or abs(lateral)>lateral_limit):return None
    bearing=math.atan2(target.center[1]-stopped[1],target.center[0]-stopped[0])
    if 0.<=t-getattr(target,'visual_last_seen',-1e6)<.6:
        bearing=pose[2]+target.bearing_error(pose,t)
    # If heading and visual constraints cannot intersect within the allowed
    # trim, being near a target is insufficient to stop here.
    if abs(wrap(bearing-front['heading_rad']))>settings['visual_bearing_tolerance_rad']+settings['maximum_visual_trim_rad']:
        return None
    if not navigator.parking_turn_clear(grid,stopped,front['heading_rad']):return None
    return dict(goal=np.r_[stopped[:2],front['heading_rad']],standoff_m=distance,
        lateral_m=lateral,full_braking_checked=True,full_final_turn_checked=True,
        ordinary_margin_m=checker.margin,edge_source_time_s=front['range_sensor_time_s'])
