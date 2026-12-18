"""Original arrival geometry, with tracking reserve for a committed endpoint."""
import math
import numpy as np
from rgbdnav.planning import wrap


def assess(pose, measured_goal, standoff, position_reserve=0., yaw_reserve=0.):
    pose, goal = np.asarray(pose), np.asarray(measured_goal)
    heading = np.array([math.cos(goal[2]), math.sin(goal[2])])
    delta = pose[:2]-goal[:2]
    gap = float(standoff-delta@heading)
    lateral = abs(float(delta@np.array([-heading[1], heading[0]])))
    yaw = abs(wrap(pose[2]-goal[2]))
    valid = (.075+position_reserve <= gap <= .18-position_reserve and
             lateral <= .08-position_reserve and yaw <= math.radians(3)-yaw_reserve)
    return dict(valid=bool(valid), front_gap_m=gap, lateral_m=lateral, yaw_error_rad=yaw,
                position_reserve_m=position_reserve, yaw_reserve_rad=yaw_reserve)
