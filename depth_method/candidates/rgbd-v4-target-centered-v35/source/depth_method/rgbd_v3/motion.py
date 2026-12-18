"""Circular clearance for the full actuator lease and every early brake."""
import numpy as np
from rgbnav.motion_lease import leased_motion_safe


def circle_lease_safe(checker,circle,pose,previous,requested):
    class CircleLease:
        grid=checker.grid
        last_reason='not_checked'
        def batch_poses(self,poses,**kwargs):
            # Cover interpolation between 30 Hz samples. All native rectangle
            # and measurement-age checks run separately before this check.
            extra=max(abs(previous[0]),abs(requested[0]))/self.grid.config['execution']['control_hz']/2
            return np.array([circle.clear(q,extra) for q in poses])
    return bool(leased_motion_safe(CircleLease(),pose,previous,requested))
