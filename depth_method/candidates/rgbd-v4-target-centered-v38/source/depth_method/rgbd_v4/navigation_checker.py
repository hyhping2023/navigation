"""Current signed-motion checker; original body/braking implementation retained."""
import numpy as np
from rgbd_v3.checker import RetraceChecker

class ViewReverseChecker(RetraceChecker):
    stage2_reverse_enabled=False

    def certify_native_lease(self,pose,previous,requested):
        requested,previous=np.asarray(requested,float),np.asarray(previous,float)
        if not self.stage2_reverse_enabled or requested.shape!=(2,) or requested[0]>=0:
            return super().certify_native_lease(pose,previous,requested)
        speed=self.grid.config['development']['stage2_navigation']['v3']['exploration_speed_m_s']
        if (previous.shape!=(2,) or not np.isfinite([requested,previous]).all() or
            not -speed<=requested[0]<0 or abs(requested[1])>.4 or
            abs(previous[0])>.15 or abs(previous[1])>.6 or self.startup_rotation):return False
        valid=self._signed_lease(pose,previous,requested)
        if valid:self.last_reason='v18_stage2_reverse_lease_and_all_early_brakes'
        return valid

    def stats(self):
        result=super().stats()
        result.update(reverse_scope='stage3_retrace_or_v18_short_stage2_route',
            scoped_stage2_reverse_enabled=self.stage2_reverse_enabled)
        return result

