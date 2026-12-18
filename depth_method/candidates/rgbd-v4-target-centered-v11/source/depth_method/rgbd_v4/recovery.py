"""One bounded recovery budget, with remembered failed destinations."""
import math
import numpy as np

class Recovery:
    def __init__(self,settings):self.p=settings;self.reset()
    def reset(self):
        self.failed=[];self.pending=None;self.attempts=0;self.last={}
    def blocked(self,point,stamp):
        self.failed=[r for r in self.failed if stamp-r['time_s']<self.p['recovery_route_blacklist_s']]
        return any(np.linalg.norm(np.asarray(point)[:2]-r['point'])<.16 for r in self.failed)
    def reject(self,reason,stamp,pose,destination,diagnostic):
        if self.pending is None:
            self.pending=dict(reason=reason,time_s=stamp,pose=np.asarray(pose).copy())
            if destination is not None:self.failed.append(dict(point=np.asarray(destination)[:2].copy(),time_s=stamp,reason=reason))
        self.last=dict(reason=reason,time_s=stamp,diagnostic=diagnostic,attempt=self.attempts,
            rejected_destination=None if destination is None else np.asarray(destination).tolist())
    def begin(self,pose,stamp,bearing):
        if self.pending is None:return None
        if stamp-self.pending['time_s']<self.p['recovery_after_s']:return None
        if self.attempts>=self.p['maximum_recoveries']:return 'exhausted'
        self.attempts+=1;self.pending=None
        sign=1. if bearing is None or bearing>=0 else -1.
        self.last.update(action='bounded_reobserve',attempt=self.attempts,started_s=stamp,
            target_yaw=float(pose[2]+sign*self.p['reobserve_yaw_rad']))
        return self.last['target_yaw']
    def diagnostics(self):
        return dict(self.last,pending=self.pending is not None,
            rejected_destinations=[dict(r,point=r['point'].tolist()) for r in self.failed])
