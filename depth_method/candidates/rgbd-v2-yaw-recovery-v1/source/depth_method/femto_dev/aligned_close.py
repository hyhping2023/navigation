"""Nearfield board docking with a tighter measured-normal heading tolerance."""
import math
import numpy as np
from .close_approach import CloseApproachPolicy,load_close
from rgbdnav.planning import wrap


def load_aligned_close():
    config=load_close()
    config['development']['close_approach'].update(
        yaw_tolerance_rad=.012,heading_deadband_rad=.004,
        heading_rate_limit_rad_s=.20,profile='close_aligned_v2')
    return config


class AlignedClosePolicy(CloseApproachPolicy):
    def _precision(self,pose,goal):
        forward=np.array([math.cos(goal[2]),math.sin(goal[2])])
        left=np.array([-forward[1],forward[0]])
        delta=goal[:2]-pose[:2]
        position_done=(abs(delta@forward)<=self.close['longitudinal_tolerance_m'] and
                       abs(delta@left)<=self.close['lateral_tolerance_m'])
        if not position_done:return super()._precision(pose,goal)
        # Keep the accepted stand-off while aligning to the observed support
        # plane. This turn still requires the full sweep and braking gates.
        error=wrap(goal[2]-pose[2])
        rate=0. if abs(error)<self.close['heading_deadband_rad'] else float(
            np.clip(1.5*error,-self.close['heading_rate_limit_rad_s'],self.close['heading_rate_limit_rad_s']))
        return self._gate_actions(pose,goal,0.,rate)

    def step_native(self,frame,applied_vw=(0.,0.)):
        result=super().step_native(frame,applied_vw)
        result.update(goal_profile='closer_board_aligned_v2',
                      heading_tolerance_rad=self.close['yaw_tolerance_rad'])
        if self.target.fix is not None:
            result['measured_normal_heading_error_rad']=abs(wrap(
                self.target.goal()[2]-result['estimated_pose_se2'][2]))
        return result
