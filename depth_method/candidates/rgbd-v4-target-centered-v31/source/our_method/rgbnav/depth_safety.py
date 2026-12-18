"""Conservative RGB-depth column evidence and shared clearance recovery checks."""
import math
import numpy as np
from scipy.ndimage import minimum_filter1d
from .curvature_map import ArcChecker, advance


def shadow_free_points(points, camera_xy, obstacle_xy, resolution):
    """Do not clear a ground column behind a nearer obstacle at any height."""
    if not len(points) or not len(obstacle_xy):
        return np.ones(len(points), bool)
    bins = 720
    def polar(xy):
        delta = np.asarray(xy)-camera_xy
        angle = (np.arctan2(delta[:, 1], delta[:, 0])+math.pi)/(2*math.pi)
        return np.floor(angle*bins).astype(int) % bins, np.linalg.norm(delta, axis=1)
    hit_bins, hit_range = polar(obstacle_xy)
    nearest = np.full(bins, np.inf)
    np.minimum.at(nearest, hit_bins, hit_range)
    nearest = minimum_filter1d(nearest, size=7, mode='wrap')
    ray_bins, ray_range = polar(points)
    return ray_range < nearest[ray_bins]-resolution


def conservative_obstacles(xy, camera_xy, settings, resolution):
    """Cover a depth-scale interval, rather than treating its point estimate as exact.

    This is a heuristic uncertainty envelope, not a calibrated confidence bound.
    It uses only the current RGB estimate and its calibrated camera transform.
    """
    xy = np.asarray(xy, float).reshape(-1, 2)
    if not len(xy):
        return xy
    maximum = float(np.linalg.norm(xy-camera_xy, axis=1).max())
    samples = max(2, int(math.ceil((1-settings['depth_lower_scale'])*maximum/resolution))+1)
    scales = np.linspace(settings['depth_lower_scale'], 1., samples)
    return (camera_xy+(xy[:, None]-camera_xy)*scales[None, :, None]).reshape(-1, 2)


def clearance_gap(checker, pose):
    cells = checker.cells_under_body(np.asarray(pose[:2]), float(pose[2]), 0.)
    if cells is None:
        return 0.
    return max(0., float(checker.clearance[tuple(cells.T)].min())-checker.grid.resolution*.5)


def clearance_escape(grid, pose, command, duration=.8, previous=None):
    """Relax preferred padding only while moving away; keep the physical body safe."""
    settings = grid.config['navigation_safety']
    checker = ArcChecker(grid)
    checker.margin = settings['escape_hard_margin_m']
    if previous is not None and not reachable_prefix(checker, pose, previous, command, duration):
        return False
    if not checker.controls(pose, np.asarray(command)[None], duration):
        return False
    poses = [advance(pose, command, t) for t in np.linspace(0., duration, 7)]
    gaps = np.array([clearance_gap(checker, q) for q in poses])
    return bool(gaps[-1] > gaps[0]+.01 and np.all(np.diff(gaps) >= -grid.resolution*.51))


def command_horizon(command, settings):
    """Authoritative normal-motion horizon, independent of optional telemetry."""
    return .35 if abs(command[0]) < 1e-8 else settings['prediction_horizon_s']


def reachable_prefix(checker, pose, previous, requested, horizon):
    """Include the actuator's deceleration before checking the braking tail."""
    acceleration = np.array([checker.grid.config['execution']['linear_acceleration_m_s2'],
                             checker.grid.config['execution']['angular_acceleration_rad_s2']])
    previous = np.asarray(previous, float).copy()
    requested = np.asarray(requested, float)
    commands = []
    for _ in range(max(2, int(math.ceil(horizon/.05)))):
        following = previous+np.clip(requested-previous, -acceleration*.05, acceleration*.05)
        commands.append((previous+following)*.5)
        previous = following
    return checker.controls(pose, np.asarray(commands), .05)


def zero_command_stopping_pose(pose, previous, config, horizon=.35):
    """Endpoint of the exact zero-prefix/braking model, not a safety grant.

    Only use after reachable_prefix has checked the same current map and
    velocity. Recovery is planned here provisionally, then replanned from the
    measured stopped pose before execution. Match controls' final mean speed.
    """
    acceleration = np.array([config['execution']['linear_acceleration_m_s2'],
        config['execution']['angular_acceleration_rad_s2']])
    velocity = np.asarray(previous, float).copy()
    q = np.asarray(pose, float).copy()
    for _ in range(max(2, int(math.ceil(horizon/.05)))):
        following = velocity + np.clip(-velocity, -acceleration*.05, acceleration*.05)
        average = (velocity + following)*.5
        q = advance(q, average, .05)
        velocity = following
    velocity = average
    for _ in range(50):
        if np.max(abs(velocity)) < 1e-8:
            break
        following = np.sign(velocity)*np.maximum(0., abs(velocity)-acceleration*.05)
        q = advance(q, (velocity+following)*.5, .05)
        velocity = following
    return q
