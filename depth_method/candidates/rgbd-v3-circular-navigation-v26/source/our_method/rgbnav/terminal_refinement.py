"""Optional station refinement; leaves the frozen R16 navigator unchanged."""
import itertools
import json
import math
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from .relative_pose import matrix, goal_error, wrap
from .lidar_geometry import match_scan
from .geometry import base_from_camera
from .lidar_contracts import LidarGeometry
from .lidar_map import LidarMap
from .curvature_map import ArcChecker, advance
from .motion_lease import leased_motion_safe


def servo(error):
    x, y, heading = error
    distance = math.hypot(x, y)
    if distance < .018:
        return np.array([0., np.clip(1.7*heading, -.45, .45)]) if abs(heading) > .035 else np.zeros(2)
    alpha = float(wrap(math.atan2(y, x)))
    direction = 1
    if abs(alpha) > math.pi/2:
        alpha = float(wrap(alpha-math.pi))
        direction = -1
    beta = float(wrap(heading-alpha))
    return np.array([direction*min(.10, .7*distance)*max(0., math.cos(alpha)),
                     np.clip(2.4*alpha-.7*beta, -.55, .55)])


class StationScan:
    def __init__(self, config, ranges):
        self.config = config
        mask = json.loads((Path(__file__).resolve().parents[1]/config['lidar']['self_occlusion_file']).read_text())
        self.angles = np.asarray(mask['angles_rad'])
        self.self_range = np.array([r if r is not None else np.inf for r in mask['self_range_m']])
        self.reference = self.points(ranges)
        self.pose = None

    def points(self, ranges):
        ranges = np.asarray(ranges, float)
        own = np.isfinite(self.self_range) & (abs(ranges-self.self_range) <= .031)
        valid = np.isfinite(ranges) & (ranges >= .05) & (ranges <= 5.) & ~own
        angles, radius = self.angles[valid], ranges[valid]
        return np.column_stack((radius*np.cos(angles), radius*np.sin(angles))) + np.asarray(
            self.config['lidar']['base_from_lidar_translation_m'])[:2]

    def estimate(self, ranges):
        points = self.points(ranges)
        seeds = [self.pose] if self.pose is not None else itertools.product([-.18, 0., .18], [-.18, 0., .18], [-.25, 0., .25])
        options = []
        for seed in seeds:
            pose, info = match_scan(points, self.reference, np.asarray(seed))
            if info['accepted']:
                score = info['rmse_m'] + .025*(1-info['inliers']/max(1, len(points)))
                options.append((score, pose, info))
        if not options:
            return None, dict(accepted=False, reason='station_registration_failed')
        _, self.pose, info = min(options, key=lambda x: x[0])
        return self.pose.copy(), info

    def geometry(self, ranges, pose, stamp):
        r = np.asarray(ranges)
        points = np.column_stack((r*np.cos(self.angles), r*np.sin(self.angles), np.zeros(len(r)))).astype(np.float32)
        transform = matrix(pose)
        return LidarGeometry(depth_m=np.full((480, 640), np.nan, np.float32),
            map_from_camera=transform@base_from_camera(self.config['camera']), map_from_base=transform,
            tracked=True, inliers=len(self.points(r)), source='laser_icp', lidar_points=points,
            lidar_time_s=stamp, lidar_diagnostics=dict(accepted=True, reason='registered_station_scan'))


class StationSafety:
    def __init__(self, config, registration, reference):
        self.reg = registration
        self.grid = LidarMap(config)
        self.grid.update(self.reg.geometry(reference, np.zeros(3), 0.), 0.)

    def update(self, ranges, pose, stamp):
        self.grid.update(self.reg.geometry(ranges, pose, stamp+1.), stamp+1.)

    def command(self, pose, previous, requested):
        checker = ArcChecker(self.grid)
        safe = leased_motion_safe(checker, pose, previous, requested)
        return (np.asarray(requested) if safe else np.zeros(2)), dict(passed=bool(safe),
            reason=checker.last_reason, margin_m=checker.margin,
            model='R16_rectangle_lease_and_all_early_brakes', single_scan_plane_only=True)


class TerminalMPC:
    """6s nonlinear shooting MPC with bounded controls and a 30Hz actuator ramp.

    The objective ranks plans. An exact footprint sweep rejects unsafe plans;
    the shared command lease gate additionally checks the executed prefix.
    """
    def __init__(self):
        self.plan = None
        self.knots = 10
        self.substeps = 6
        self.dt = .1

    def rollout(self, pose, previous, plan):
        velocity = np.asarray(previous, float).copy()
        controls = []
        ramp = np.arange(1, self.substeps*3+1)[:, None] * [.02, .05]
        for requested in plan:
            commands = velocity + np.clip(requested-velocity, -ramp, ramp)
            controls.append(commands)
            velocity = commands[-1]
        controls = np.concatenate(controls)
        turn = controls[:, 1]/30
        heading = pose[2] + np.cumsum(turn)
        middle = heading-turn*.5
        length = controls[:, 0]/30*np.sinc(turn/(2*np.pi))
        poses = np.column_stack((pose[0]+np.cumsum(length*np.cos(middle)),
            pose[1]+np.cumsum(length*np.sin(middle)), wrap(heading)))
        return poses[2::3], controls[2::3]

    def command(self, pose, previous, checker=None):
        if checker is not None and not checker.batch_poses([pose]).all():
            self.plan = None
            return np.zeros(2), dict(reason='current_padded_footprint_blocked', horizon_s=6., candidates=0)
        # Seeds include turns and short reverse arcs to expose lateral motion
        # to the local shooting solver even from an initially straight pose.
        guide = []
        q = np.asarray(pose).copy()
        for _ in range(self.knots):
            velocity = servo(goal_error(q))
            guide.append(velocity)
            q = advance(q, velocity, .6)
        seeds = [np.asarray(guide)]
        if self.plan is not None:
            seeds.append(np.vstack((self.plan[1:], [0., 0.])))
        side = -np.sign(pose[1]) or 1.
        for direction in [1., -1.]:
            seed = np.zeros((self.knots, 2))
            seed[:, 0] = direction*.06
            seed[:3, 1] = direction*side*.4
            seed[3:7, 1] = -direction*side*.4
            seeds.append(seed)
        def residual(flat):
            plan = flat.reshape(-1, 2)
            poses, _ = self.rollout(pose, previous, plan)
            # Cost in metric pose space; heading retains the taught final yaw.
            terminal = poses[-1] / [.025, .025, .045]
            running = poses[5::6] / [.30, .30, 1.2]
            smooth = np.diff(np.vstack((previous, plan)), axis=0) / [.20, 1.2]
            return np.r_[terminal, running.ravel(), .25*smooth.ravel(), .05*(plan/[.1, .6]).ravel()]
        lower = np.tile([-.1, -.6], self.knots)
        upper = -lower
        candidates = []
        for seed in seeds:
            fit = least_squares(residual, np.clip(seed.ravel(), lower+1e-7, upper-1e-7),
                bounds=(lower, upper), max_nfev=18, ftol=.01, xtol=.005, gtol=.01)
            score = float(np.sum(residual(fit.x)**2))
            candidates.append((score, fit.x.reshape(-1, 2)))
        for score, plan in sorted(candidates, key=lambda item: item[0]):
            poses, controls = self.rollout(pose, previous, plan)
            if checker is not None and not checker.batch_poses(poses).all():
                continue
            self.plan = plan
            return plan[0].copy(), dict(reason='terminal_shooting_mpc', cost=score,
                predicted_terminal_pose=poses[-1].tolist(), horizon_s=6., candidates=len(candidates))
        self.plan = None
        return np.zeros(2), dict(reason='no_safe_terminal_plan', horizon_s=6., candidates=len(candidates))
