"""Stop a rejected native batch at its first failed body-volume proof."""
import numpy as np
from femto_dev.stage2_horizon import HorizonChecker,lease_horizon
from rgbnav.motion_lease import leased_motion_safe


class FailFastHorizonChecker(HorizonChecker):
    def batch_poses(self,poses,**kwargs):
        # Unchecked suffix entries stay false. No successful certificate can
        # skip a pose or any of the original native early-braking branches.
        envelope=getattr(self.checker,'batch_envelope_cover',None)
        if envelope is not None and envelope(poses,self.time_s,self.budget_m):
            return np.ones(len(poses),bool)
        results=np.zeros(len(poses),bool)
        for index,pose in enumerate(poses):
            assess=getattr(self.checker,'assess_execution',self.checker.assess)
            report=assess(pose,evaluation_time_s=self.time_s,evaluation_budget_m=self.budget_m)
            results[index]=report['valid']
            if not report['valid']:
                self.checker.last_report=report;self.checker.last_reason=report['reason']
                return results
        return results


def certify_native_lease(checker,pose,previous,requested):
    seconds,budget=lease_horizon(checker.grid.config['execution'],previous,requested)
    wrapped=FailFastHorizonChecker(checker,checker.grid.time+seconds,checker.grid.pose_budget+budget)
    valid=leased_motion_safe(wrapped,pose,previous,requested)
    checker.last_reason=wrapped.last_reason
    return bool(valid)
