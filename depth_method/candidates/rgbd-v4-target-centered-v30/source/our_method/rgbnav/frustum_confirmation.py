"""Acquire independent full-target views after actual actuator braking.

All view poses refer to the source image's calibrated camera. The controller
requests observations; only the ordinary metric front memory can confirm an
axis. Rotation never increases the number of metric stereo sources.
"""
import math
import numpy as np
from .geometry import camera_intrinsics,base_from_camera
from .frustum_view_plan import plan_views,wrap


class FrustumConfirmation:
    def __init__(self,config):
        self.config=config;self.settings=config['docking_transitions']
        self.K=camera_intrinsics(config['camera']);self.base_camera=base_from_camera(config['camera'])
        self.reset()

    def reset(self):
        self.active=self.used=False;self.started=None;self.heading=None
        self.phase='idle';self.result=None;self.source_view=None
        self.observation_started=None;self.at_view_s=None;self.view_index=0
        self.poses=np.empty((0,3));self.plan_info={}

    def start(self,time_s,pose,camera,front,*,confirmed,pose_good,source_view):
        if (self.used or self.active or not confirmed or not pose_good or front is None or source_view is None
                or not front.get('plane_ready') or front.get('geometry_ready')
                or front.get('metric_geometry_sources',0)<3
                or len(front.get('metric_center_source_times_s',[]))!=1
                or source_view['time_s'] not in front['metric_center_source_times_s']
                or not 0.<=time_s-source_view['time_s']<.6):return False
        delta=np.asarray(camera[:2,3])-front['center_xy'];distance=float(np.linalg.norm(delta))
        if not .4<=distance<=2. or float(delta@front['normal_xy']/max(distance,1e-8))<.97:return False
        v,u=np.nonzero(source_view['mask'])
        if len(u)<80 or u.min()<=3 or u.max()>=source_view['mask'].shape[1]-4:return False
        self.source_view={k:source_view[k].copy() if isinstance(source_view[k],np.ndarray) else source_view[k]
            for k in ('mask','camera','time_s')}
        self.active=self.used=True;self.started=float(time_s);self.phase='brake'
        self.plan_info=dict(reason='wait_for_measured_stopped_pose',source_time_s=float(source_view['time_s']))
        return True

    def finish(self,reason):
        self.active=False;self.result=reason
        return None

    def command(self,time_s,pose,velocity,front,*,confirmed,pose_good,turn_clear):
        if not self.active:return None
        if not confirmed or not pose_good:return self.finish('lost_target_or_pose')
        if front is not None and front.get('geometry_ready'):return self.finish('center_confirmed')
        if front is None or not front.get('plane_ready') or front.get('metric_geometry_sources',0)<3:
            return self.finish('metric_plane_unavailable')
        velocity=np.asarray(velocity)
        if self.phase=='brake':
            if time_s-self.started>self.settings.get('frustum_brake_seconds',1.5):
                return self.finish('frontal_braking_timeout')
            if np.max(abs(velocity))>.005:return np.zeros(2),'metric_frontal_observation_brake'
            self.observation_started=float(time_s)
            self.poses,info=plan_views(self.source_view['mask'],self.source_view['camera'],pose,
                self.base_camera,self.K,front['normal_xy'],front['metric_plane_offset_m'],turn_clear,
                margin_px=self.settings.get('frustum_margin_px',8.),
                separation_rad=self.settings.get('frustum_separation_rad',.075),prefer_pair=True)
            self.plan_info=dict(info,source_time_s=float(self.source_view['time_s']),stopped_pose=np.asarray(pose).tolist())
            if self.poses is None:
                self.poses=np.empty((0,3));return self.finish(info['reason'])
            self.phase='move';self.heading=float(self.poses[0,2])
        if time_s-self.observation_started>=self.settings.get('frustum_observation_seconds',4.):
            return self.finish('bounded_observation_expired')
        error=wrap(self.heading-pose[2]);tolerance=self.settings.get('frustum_heading_tolerance_rad',.004)
        if self.phase=='observe':
            if abs(error)>tolerance or abs(velocity[1])>.02:
                self.phase='move';self.at_view_s=None
            else:
                sources=front.get('metric_center_source_times_s',[])
                fresh=any(stamp>=self.at_view_s for stamp in sources)
                expired=time_s-self.at_view_s>=self.settings.get('frustum_view_wait_seconds',.8)
                if (fresh or expired) and self.view_index+1<len(self.poses):
                    self.view_index+=1;self.heading=float(self.poses[self.view_index,2]);self.phase='move'
                    self.at_view_s=None;error=wrap(self.heading-pose[2])
                else:return np.zeros(2),'metric_frontal_wait_for_new_view'
        if abs(error)<=tolerance:
            if abs(velocity[1])<=.02:
                self.phase='observe';self.at_view_s=float(time_s)
            return np.zeros(2),'metric_frontal_settle_at_planned_view'
        acceleration=self.config['execution']['angular_acceleration_rad_s2']
        interval=1./self.config['execution']['observation_hz']
        available=max(0.,abs(error)-tolerance*.5)
        speed=max(0.,math.sqrt((acceleration*interval)**2+2*acceleration*available)-acceleration*interval)
        speed=min(self.settings.get('frustum_turn_speed_rad_s',.45),speed)
        return np.array([0.,math.copysign(speed,error)]),'metric_frontal_source_relative_view_change'
