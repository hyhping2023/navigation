"""Bounded extra frontal view, before committing a final docking axis.

Explicitly enabled by V7.5 r2; frozen r1 sources remain in its snapshot. Rotation
can confirm a full frontal silhouette center; it never counts as metric stereo.
The caller must validate every returned command and braking tail on live maps.
"""
import math
import numpy as np


def wrap(angle):return math.atan2(math.sin(angle),math.cos(angle))


class FrontalConfirmation:
    def __init__(self,*,maximum_seconds=2.5,turn_rad=.08):
        self.maximum_seconds=maximum_seconds;self.turn_rad=turn_rad;self.reset()

    def reset(self):
        self.used=False;self.active=False;self.started=None;self.heading=None
        self.phase='idle';self.result=None

    def start(self,time_s,pose,camera,front,*,confirmed,pose_good,horizontal_support=None):
        if (self.used or self.active or not confirmed or not pose_good or front is None
                or not front.get('plane_ready') or front.get('geometry_ready')
                or front.get('metric_geometry_sources',0)<3
                or len(front.get('metric_center_source_times_s',[]))!=1
                or not 0.<=time_s-front['metric_center_source_times_s'][0]<.6):return False
        delta=np.asarray(camera[:2,3])-front['center_xy'];distance=float(np.linalg.norm(delta))
        incidence=float(delta@front['normal_xy']/max(distance,1e-8))
        if not .4<=distance<=2. or incidence<.97:return False
        bearing=wrap(math.atan2(-delta[1],-delta[0])-pose[2])
        # Turn towards the object in the image to preserve its full extent.
        sign=math.copysign(1.,bearing if abs(bearing)>.01 else 1.);turn=self.turn_rad
        if horizontal_support is not None:
            left,right,fx,cx,width=horizontal_support
            limits={-1.:math.atan((left-cx)/fx)-math.atan((4.-cx)/fx),
                1.:math.atan((width-5.-cx)/fx)-math.atan((right-cx)/fx)}
            if min(turn,.9*limits[sign])<.07:sign=-sign
            turn=min(turn,.9*limits[sign])
            if turn<.07:return False
        self.used=self.active=True;self.started=float(time_s);self.phase='brake'
        self.heading=wrap(pose[2]+sign*turn)
        return True

    def command(self,time_s,pose,velocity,front,*,confirmed,pose_good):
        if not self.active:return None
        if not confirmed or not pose_good:
            self.active=False;self.result='lost_target_or_pose';return None
        if front is not None and front.get('geometry_ready'):
            self.active=False;self.result='center_confirmed';return None
        if time_s-self.started>=self.maximum_seconds:
            self.active=False;self.result='bounded_observation_expired';return None
        velocity=np.asarray(velocity)
        if self.phase=='brake':
            if np.max(abs(velocity))>.005:return np.zeros(2),'metric_frontal_observation_brake'
            self.phase='peek'
        error=wrap(self.heading-pose[2])
        if abs(error)<=.008:
            self.phase='hold';return np.zeros(2),'metric_frontal_wait_for_new_view'
        speed=math.copysign(min(.35,math.sqrt(3.*max(0.,abs(error)-.004))),error)
        return np.array([0.,speed]),'metric_frontal_small_view_change'
