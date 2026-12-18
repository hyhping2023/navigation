"""Known-space mobility and bounded posture feedback for inspection waypoints.

Uses estimated online maps/poses only. Proposals never replace live command
braking, fresh semantic checks, or the independent task scoring contract.
"""
import math
import numpy as np
from .clearance_recovery import RecoveryChecker
from .curvature_map import advance
from .waypoint_navigator import wrap


def observation_departure(grid, pose, *, endpoint_precheck=True):
    pose=np.asarray(pose,float)
    if pose.shape!=(3,) or not np.isfinite(pose).all():
        return None,dict(reason='invalid_inspection_pose')
    checker=RecoveryChecker(grid)
    if not checker.batch_poses([pose],require_known=True).all():
        return None,dict(reason='inspection_body_not_known_free')
    attempts=0
    primitives=[(0.,0.)]+[(length,angle) for length in (.2,.35,.65) for angle in (0.,-.4,.4)]
    for length,angle in primitives:
        end=advance(pose,[length,angle],1.)
        if endpoint_precheck and not checker.batch_poses([end],require_known=True).all():continue
        if length and not checker.motion(pose,[length,angle],1.):continue
        for turn in (-math.pi/2,math.pi/2):
            attempts+=1
            oriented=advance(end,[0.,turn],1.)
            finish=advance(oriented,[.2,0.],1.)
            if endpoint_precheck and not checker.batch_poses([oriented,finish],require_known=True).all():continue
            if not checker.motion(end,[0.,turn],1.):continue
            if not checker.motion(oriented,[.2,0.],1.):continue
            path=[pose.copy()]
            if length:path.append(end)
            path.extend((oriented,finish))
            return np.array(path),dict(reason='checked_observation_departure_reserved',
                margin_m=checker.margin,fully_known=True,forward_only=True,
                forward_prefix_m=length,forward_prefix_angle_rad=angle,
                reserved_turn_rad=turn,departure_distance_m=.2,attempts=attempts,
                arrival_permission=False,occupancy_unchanged=True)
    return None,dict(reason='inspection_endpoint_has_no_checked_departure',
        margin_m=checker.margin,fully_known=True,attempts=attempts,arrival_permission=False)


class StoppedAlignment:
    def __init__(self,config,*,timeout_s=2.5):
        self.config=config;self.timeout=timeout_s;self.started=None

    def command(self,pose,velocity,heading,time_s):
        pose=np.asarray(pose,float);velocity=np.asarray(velocity,float)
        if (pose.shape!=(3,) or velocity.shape!=(2,) or not np.isfinite(pose).all()
                or not np.isfinite(velocity).all() or not np.isfinite(heading) or not np.isfinite(time_s)):
            return np.zeros(2),dict(complete=False,failure='invalid_stopped_alignment_state')
        if self.started is None:self.started=time_s
        error=wrap(heading-pose[2])
        if abs(error)<=.02 and max(abs(velocity))<=.005:
            return np.zeros(2),dict(complete=True,heading_error_rad=error,arrival_permission=False)
        if time_s-self.started>self.timeout:
            return np.zeros(2),dict(complete=False,failure='stopped_alignment_timeout',heading_error_rad=error)
        if abs(velocity[0])>.005:
            return np.zeros(2),dict(complete=False,reason='brake_translation_before_alignment',heading_error_rad=error)
        acceleration=self.config['execution']['angular_acceleration_rad_s2']
        interval=1./self.config['execution']['observation_hz']
        available=max(0.,abs(error)-.01)
        speed=max(0.,math.sqrt((acceleration*interval)**2+2*acceleration*available)-acceleration*interval)
        speed=min(.45,speed)
        rate=math.copysign(speed,error) if abs(error)>.015 else 0.
        return np.array([0.,rate]),dict(complete=False,reason='actual_stopped_pose_alignment',
            heading_error_rad=error,command_reaction_interval_s=interval,arrival_permission=False)
