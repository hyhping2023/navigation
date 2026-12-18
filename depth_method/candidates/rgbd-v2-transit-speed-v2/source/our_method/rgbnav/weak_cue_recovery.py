"""Suspend only an unconfirmed, unreobserved cue; continue the task search.

Negative views do not prove that an object is absent or occluded. This helper
only prevents a failed tentative cue from terminating the whole search. It
does not declare arrival, override a failed braking gate, or alter geometry.
New positive source evidence or real target confirmation can reactivate it.
"""
import math
import numpy as np


class WeakCueRecovery:
    def __init__(self):
        self.source=None;self.views=[];self.blocked_sources=set()

    @staticmethod
    def stamp(hint):
        stamp=None if hint is None else hint.get('last_seen_s')
        return float(stamp) if isinstance(stamp,(int,float)) and math.isfinite(stamp) else None

    def record(self,hint,observation):
        source=self.stamp(hint)
        if source is None:return False
        if source!=self.source:self.source=source;self.views=[]
        if not observation or observation.get('result')!='fresh_view_exhausted':return False
        checks=observation.get('checks',[]);start=observation.get('observation_started_s',math.inf)
        if (start<source or not checks or any(c.get('count',1)!=0 or not c.get('source_pose_good')
                or c.get('time_s',-math.inf)<start for c in checks)):
            return False
        pose=np.asarray(observation.get('actual_pose',[]),float)
        if pose.shape!=(3,) or not np.isfinite(pose).all():return False
        for old in self.views:
            turn=abs(math.atan2(math.sin(pose[2]-old[2]),math.cos(pose[2]-old[2])))
            if np.linalg.norm(pose[:2]-old[:2])<.035 and turn<.06:return False
        self.views.append(pose.copy());return True

    def may_resume_search(self,hint,*,confirmed,failure,zero_command_checked):
        return bool(not confirmed and failure in ('docking_route_blocked','navigation_stalled')
            and zero_command_checked and self.stamp(hint)==self.source and len(self.views)>=2)

    def suspend(self,hint):
        source=self.stamp(hint)
        if source is not None:self.blocked_sources.add(source)

    def allowed(self,hint,*,confirmed=False):
        return bool(confirmed or self.stamp(hint) not in self.blocked_sources)
