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


def entry_endpoints(pose, measured_goal, standoff, position_reserve, yaw_reserve):
    """Original centre first, then bounded lateral endpoints toward actual pose.

    These are proposals only. Complete rectangular path and live braking
    checks remain mandatory. No map or target measurement is changed.
    """
    pose, goal = np.asarray(pose, float), np.asarray(measured_goal, float)
    if not np.isfinite(pose).all() or not np.isfinite(goal).all():
        return []
    tangent = np.array([-math.sin(goal[2]), math.cos(goal[2])])
    limit = .08-position_reserve-1e-9
    if limit <= 0.:
        return []
    nearest = float(np.clip((pose[:2]-goal[:2])@tangent, -limit, limit))
    endpoints = []
    for offset in (0., nearest, nearest/2):
        candidate = goal.copy()
        candidate[:2] += offset*tangent
        if not assess(candidate, goal, standoff, position_reserve, yaw_reserve)['valid']:
            continue
        if not any(np.allclose(candidate, old, atol=1e-10, rtol=0.) for old in endpoints):
            endpoints.append(candidate)
    return endpoints
