"""Continuous covering envelopes for constant-twist primitives and native brakes."""
from dataclasses import replace
from collections import OrderedDict
import math
from types import SimpleNamespace
import numpy as np
from rgbdnav.planning import advance
from .body_model import BodyModel
from .contracts import Query,State
from .layered_map import LayeredMap


class SweptChecker:
    def __init__(self,layers,execution,translation_step=.0125,yaw_step=.025):
        if translation_step<=0 or yaw_step<=0:raise ValueError('Positive sweep steps required')
        self.layers=layers;self.execution=execution
        self.translation_step=translation_step;self.yaw_step=yaw_step
        self.envelopes=OrderedDict();self.last_query=None
        self.grid=SimpleNamespace(config={'execution':execution},
                                  resolution=layers.snapshot.resolution[0] if layers.snapshot else .05)
        self.last_reason='not_checked'
        self.pose_checks=0;self.motion_checks=0

    def _envelope(self,extra_xy):
        s=self.layers.snapshot
        if s is None:return self.layers
        key=(id(s),float(extra_xy))
        if key not in self.envelopes:
            body=self.layers.body
            boxes=[dict(name=b.name,center=b.center,
                        size=[b.size[0]+2*extra_xy,b.size[1]+2*extra_xy,b.size[2]])
                   for b in body.boxes]
            expanded=BodyModel(boxes,body.margin)
            layer=LayeredMap(expanded,self.layers.heading_bins)
            layer.update(replace(s,version=replace(s.version,body=expanded.signature)))
            self.envelopes[key]=layer
            while len(self.envelopes)>32:self.envelopes.popitem(last=False)
        self.envelopes.move_to_end(key)
        return self.envelopes[key]

    def assess(self,pose,extra_xy=0.,evaluation_time_s=None):
        self.pose_checks+=1
        query=self._envelope(extra_xy).check_body(pose,evaluation_time_s)
        self.last_query=query;self.last_reason=query.reason
        return query

    def motion(self,pose,command,duration,evaluation_time_s=None):
        pose=np.asarray(pose,float);command=np.asarray(command,float)
        if (pose.shape!=(3,) or command.shape!=(2,) or not np.isfinite([*pose,*command,duration]).all() or
                command[0]<0 or duration<0):
            raise ValueError('A finite forward motion is required')
        self.motion_checks+=1
        count=max(1,int(math.ceil(abs(command[0])*duration/self.translation_step)),
                  int(math.ceil(abs(command[1])*duration/self.yaw_step)))
        dt=duration/count
        # Each time belongs to a nearest sample at distance <= dt/2.
        # Integrating |v|+r|w| bounds displacement of EVERY body point.
        # Expanding XY by this bound covers the entire intervening sweep.
        extra=(abs(command[0])+self.layers.body.radius*abs(command[1]))*dt/2
        layer=self._envelope(extra)
        for t in np.linspace(0.,duration,count+1):
            stamp=(layer.snapshot.time_s+t if evaluation_time_s is None and layer.snapshot else evaluation_time_s)
            query=layer.check_body(advance(pose,command,t),stamp)
            self.last_query=query;self.last_reason=query.reason;self.pose_checks+=1
            if not query.valid:return False,query
        return True,self.last_query

    def batch_poses(self,poses,**kwargs):
        # The native braking sampler contains adjacent 30 Hz endpoints.
        # Cover the maximum point displacement between its endpoints, using
        # the registered stage-2 maxima, without shrinking the original body.
        hz=float(self.execution['control_hz'])
        extra=(.12+self.layers.body.radius*.4)/(2*hz)
        return np.asarray([self.assess(q,extra,getattr(self,'lease_evaluation_time',None)).valid for q in poses],bool)

    def certify_lease(self,pose,previous,requested):
        from rgbnav.motion_lease import leased_motion_safe
        from femto_dev.stage2_horizon import lease_horizon
        previous=np.asarray(previous,float);requested=np.asarray(requested,float)
        if (previous.shape!=(2,) or requested.shape!=(2,) or
                not np.isfinite([previous,requested]).all() or
                requested[0]<0 or requested[0]>.12 or abs(requested[1])>.4 or
                abs(previous[0])>.12 or abs(previous[1])>.4):
            return False
        s=self.layers.snapshot
        if s is None:return False
        horizon,_=lease_horizon(self.execution,previous,requested)
        if s.valid_until_s<s.time_s+horizon:
            self.last_query=Query(State.PENDING,'v2_evidence_does_not_cover_braking_horizon',version=s.version)
            return False
        self.lease_evaluation_time=s.time_s+horizon
        try:return bool(leased_motion_safe(self,pose,previous,requested))
        finally:self.lease_evaluation_time=None

