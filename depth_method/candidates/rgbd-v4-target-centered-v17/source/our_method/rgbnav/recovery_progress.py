"""A new bounded recovery episode requires verified normal task progress.

This helper cannot authorize motion, change a footprint or clear obstacles.
It grants at most one renewal after each successful restoration of ordinary
padding. The caller must supply ordinary command/braking validation and
reliable estimated poses, then still replan/recheck the actual recovery.
"""
import math
import numpy as np


class RecoveryProgressBudget:
    def __init__(self,*,distance_m=.6,forward_seconds=2.,target_progress_m=.3,
                 new_area_m2=.35,maximum_speed_m_s=.35):
        self.distance=distance_m;self.seconds=forward_seconds
        self.target_progress=target_progress_m;self.new_area=new_area_m2
        self.maximum_speed=maximum_speed_m_s;self.armed=False;self.renewals=0

    def begin(self,stamp,pose,*,target_xy=None,known_area_m2=0.):
        self.armed=True;self.target=None if target_xy is None else np.asarray(target_xy,float).copy()
        self._window(stamp,pose,known_area_m2)

    def _window(self,stamp,pose,area):
        self.anchor=self.previous=np.asarray(pose,float).copy();self.last_time=float(stamp)
        self.area=float(area);self.forward_time=0.;self.forward_distance=0.
        self.range_at_start=None if self.target is None else float(np.linalg.norm(self.anchor[:2]-self.target))

    def observe(self,stamp,pose,*,forward_velocity,ordinary_checked,pose_good,known_area_m2):
        pose=np.asarray(pose,float)
        if not self.armed:return False,dict(reason='no_unspent_completed_recovery_episode')
        if (pose.shape!=(3,) or not np.isfinite(pose).all() or not math.isfinite(stamp)
                or not math.isfinite(forward_velocity) or not math.isfinite(known_area_m2)):
            self.armed=False
            return False,dict(reason='invalid_progress_evidence',authorizes_movement=False)
        dt=stamp-self.last_time;step=float(np.linalg.norm(pose[:2]-self.previous[:2]))
        valid=(0.<dt<=.25 and step<=self.maximum_speed*dt+.04
            and pose_good and ordinary_checked)
        if not valid:
            self._window(stamp,pose,known_area_m2)
            return False,dict(reason='normal_progress_window_reset')
        if forward_velocity>=.015:
            self.forward_time+=dt;self.forward_distance+=step
        self.previous=pose.copy();self.last_time=float(stamp)
        displacement=float(np.linalg.norm(pose[:2]-self.anchor[:2]))
        target_gain=(0. if self.target is None else self.range_at_start-float(np.linalg.norm(pose[:2]-self.target)))
        area_gain=known_area_m2-self.area
        ready=(self.forward_time>=self.seconds-1e-8 and self.forward_distance>=self.distance-1e-8
            and displacement>=self.distance-1e-8
            and (target_gain>=self.target_progress or area_gain>=self.new_area))
        info=dict(reason='new_progress_supported_recovery_episode' if ready else 'insufficient_normal_task_progress',
            forward_seconds=self.forward_time,forward_distance_m=self.forward_distance,
            net_displacement_m=displacement,target_range_gain_m=target_gain,new_known_area_m2=area_gain,
            authorizes_movement=False,changes_safety_margin=False)
        if ready:self.armed=False;self.renewals+=1
        return ready,info
