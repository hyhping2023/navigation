"""Confirm a previously identified RGB facade using only local C1 returns."""
import math
import numpy as np
from .lidar_contracts import base_points


def laser_pose_quality(geometry, time_s, settings):
    if not getattr(geometry,'tracked',False):
        return False
    diagnostics = getattr(geometry, 'lidar_diagnostics', None) or {}
    stamp = getattr(geometry, 'lidar_time_s', -1e6)
    return bool(diagnostics.get('accepted') and 0. <= time_s-stamp <= .15
        and diagnostics.get('inliers', 0) >= settings.get('precision_min_inliers', 120)
        and diagnostics.get('rmse_m', math.inf) <= settings.get('precision_max_icp_rmse_m', .012)
        and diagnostics.get('condition', math.inf) <= settings.get('precision_max_condition', 15.))


def confirm_laser_front(front, geometry, config, time_s):
    if front is None or not front.get('geometry_ready'):
        return None
    result=fit_laser_support_candidate(front,geometry,config,time_s)
    if result is not None:result['range_source']='current_C1_returns_on_verified_RGB_axis'
    return result


def fit_laser_support_candidate(front, geometry, config, time_s, *, normal_radius_m=.12,tangent_radius_m=.20):
    """Fit a planning hypothesis; never promote its geometry_ready flag."""
    if (front is None or not laser_pose_quality(geometry, time_s, config['axis_docking'])):
        return None
    local, _ = base_points(geometry.lidar_points, config)
    transform = geometry.map_from_base
    points = local[:, :2]@transform[:2, :2].T+transform[:2, 3]
    normal = np.asarray(front['normal_xy'])
    tangent = np.array([-normal[1], normal[0]])
    center = np.asarray(front['center_xy'])
    delta = points-center
    selected = points[(abs(delta@tangent) <= tangent_radius_m) & (abs(delta@normal) <= normal_radius_m)]
    if len(selected) < 10:
        return None
    for _ in range(3):
        centered = selected-selected.mean(0)
        _, vectors = np.linalg.eigh(centered.T@centered/len(selected))
        fitted = vectors[:, 0]
        if fitted@normal < 0.:
            fitted = -fitted
        residual = abs(selected@fitted-np.median(selected@fitted))
        selected = selected[residual <= .03]
        if len(selected) < 10:
            return None
    if (fitted@normal < math.cos(.18) or np.ptp(selected@tangent) < .10):
        return None
    offset = float(np.median((selected-center)@normal))
    fitted_offset = float(np.median(selected@fitted))
    residual = selected@fitted-fitted_offset
    rms = float(np.sqrt(np.mean(residual**2)))
    if rms > .025:
        return None
    result = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in front.items()}
    result.update(center_xy=center+(fitted_offset-fitted@center)*fitted,
        normal_xy=fitted,heading_rad=math.atan2(-fitted[1],-fitted[0]),
        range_source='current_C1_returns_on_candidate_support_axis',
        range_sensor_time_s=float(geometry.lidar_time_s), laser_plane_points=len(selected),
        laser_plane_rmse_m=rms, laser_normal_offset_m=offset)
    return result
