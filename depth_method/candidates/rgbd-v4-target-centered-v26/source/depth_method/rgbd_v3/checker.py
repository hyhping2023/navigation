"""Unchanged measured geometry, with bounded signed exit sweep certification."""
import math
import numpy as np
from rgbdnav.planning import advance
from rgbd_v2.full_height_map import FullHeightChecker
from rgbd_v2.lease_verification import certify_native_lease


class RetraceChecker(FullHeightChecker):
    exit_enabled=False

    def motion(self,pose,command,duration,details=False,evaluation_time_s=None):
        pose=np.asarray(pose,float);command=np.asarray(command,float)
        if command.shape!=(2,) or pose.shape!=(3,) or not np.isfinite([*pose,*command,duration]).all():
            raise ValueError('Finite SE2 exit motion required')
        if command[0]>=0:
            return super().motion(pose,command,duration,details,evaluation_time_s)
        if not self.exit_enabled or command[0]<-.03 or abs(command[1])>.2 or duration<0:
            raise ValueError('Negative motion requires bounded stage-three retrace authority')
        search=self.grid.config['development']['stage2_navigation']['search']
        count=max(1,math.ceil(abs(command[0])*duration/search['sweep_translation_step_m']),
                  math.ceil(abs(command[1])*duration/search['sweep_yaw_step_rad']))
        extra=(abs(command[0])+self.body.radius*abs(command[1]))*duration/(2*count)
        active=self._with_extra(extra)
        stamp=self.grid.time+duration if evaluation_time_s is None else evaluation_time_s
        for t in np.linspace(0.,duration,count+1):
            report=active.assess(advance(pose,command,t),evaluation_time_s=stamp)
            if not report['valid']:
                self.last_report=report;self.last_reason=report['reason']
                return (False,report) if details else False
        self.last_report=report;self.last_reason='v3_reverse_rectangular_sweep'
        return (True,None) if details else True

    def certify_native_lease(self,pose,previous,requested):
        requested,previous=np.asarray(requested,float),np.asarray(previous,float)
        if requested.shape!=(2,) or previous.shape!=(2,) or not np.isfinite([requested,previous]).all():return False
        if requested[0]>=0:return super().certify_native_lease(pose,previous,requested)
        if (not self.exit_enabled or not -.03<=requested[0]<0 or abs(requested[1])>.2 or
                abs(previous[0])>.15 or abs(previous[1])>.6 or self.startup_rotation):return False
        return self._signed_lease(pose,previous,requested)

    def _signed_lease(self,pose,previous,requested):
        speed_bound=max(.12,abs(float(requested[0])),abs(float(previous[0])))
        extra=(speed_bound+self.body.radius*.6)/(2*self.grid.config['execution']['control_hz'])
        active=self._with_extra(extra)
        valid=certify_native_lease(active,pose,previous,requested)
        self.last_report=active.last_report
        self.last_reason='v3_reverse_lease_and_all_early_brakes' if valid else active.last_reason
        return bool(valid)

    def stats(self):
        result=super().stats()
        result.update(reverse_scope='stage3_entry_and_executed_transit_tail_retrace_only',scoped_exit_enabled=self.exit_enabled)
        return result
