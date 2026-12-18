"""Bounded turn-then-forward escape using the existing hard footprint margin.

Only used when ordinary padded navigation is blocked. The complete proposed
route must be observed free, and it must end inside the normal padding layer.
No occupancy evidence or unknown mask is changed.
"""
import math
import numpy as np
from rgbnav.curvature_map import ArcChecker, advance
from rgbnav.depth_safety import clearance_gap
from rgbnav.waypoint_navigator import wrap


class RecoveryChecker(ArcChecker):
    def batch_poses(self, poses, *, margin=None, require_known=True, kind='move'):
        return super().batch_poses(poses, margin=margin, require_known=True, kind=kind)


class ClearanceRecovery:
    def __init__(self, config):
        self.config = config
        self.reset()

    def reset(self):
        self.active = False
        self.attempts = 0
        self.path = np.empty((0, 3))
        self.stage = 'idle'
        self.last_info = {}

    @property
    def margin(self):
        return self.config['navigation_safety']['escape_hard_margin_m']

    def endpoint_checker(self, grid):
        checker = ArcChecker(grid)
        practical = self.config.get('practical_motion', {})
        if practical.get('buffered_scan_recovery'):
            checker.margin += practical['planning_extra_margin_m']
        return checker

    def plan(self, grid, pose, time_s):
        if self.active:
            return True
        if self.attempts >= 2:
            return False
        normal = self.endpoint_checker(grid)
        hard = RecoveryChecker(grid)
        hard.margin = self.margin
        pose = np.asarray(pose, float)
        # A valid ordinary start can still be trapped by its padded rotation
        # sweep. Require the complete physical body to be known free first.
        if not hard.batch_poses([pose], require_known=True)[0]:
            return False
        candidates = []
        for angle in (0., -.4, .4, -.8, .8, -1.2, 1.2, -1.57, 1.57, -math.pi, math.pi):
            turn = np.array([advance(pose, (0., angle), t) for t in np.linspace(0., 1., max(2, int(abs(angle)/.025)+1))])
            if not hard.batch_poses(turn, require_known=True).all():
                continue
            oriented = turn[-1]
            for distance in (.2, .35):
                drive = np.array([advance(oriented, (distance, 0.), t)
                    for t in np.linspace(0., 1., int(distance/.02)+2)])
                if not hard.batch_poses(drive, require_known=True).all():
                    continue
                end = drive[-1]
                normal_valid=(bool(normal.batch_poses([end],require_known=True).all())
                    if self.config.get('docking_transitions',{}).get('enabled') else normal.pose(end[:2], end[2])[0])
                if not normal_valid:
                    continue
                gap = clearance_gap(normal, end)
                if gap < clearance_gap(normal, pose)+.035:
                    continue
                cost = distance+.12*abs(angle)-1.5*min(.3, gap)
                candidates.append((cost, end, np.array([pose, oriented, end])))
        if not candidates:
            self.last_info = dict(reason='no_known_free_turn_forward_escape')
            return False
        _, self.goal, self.path = min(candidates, key=lambda q: q[0])
        self.active = True
        self.attempts += 1
        self.started = time_s
        self.stage = 'turn'
        self.settle_started = None
        self.last_info = dict(reason='known_free_escape_to_normal_padding', hard_margin_m=self.margin,
            normal_margin_m=normal.margin, endpoint=self.goal.tolist(), attempts=self.attempts,
            maximum_seconds=9., maximum_forward_distance_m=.35, reverse_used=False)
        return True

    def command(self, grid, pose, time_s):
        if not self.active:
            return np.zeros(2), 'clearance_recovery_inactive'
        if time_s-self.started > 9.:
            self.active = False
            self.stage = 'failed'
            return np.zeros(2), 'clearance_recovery_timeout'
        error = wrap(self.goal[2]-pose[2])
        if self.stage == 'turn':
            if abs(error) > .04:
                speed = min(.8, math.sqrt(3.*max(0., abs(error)-.012)))
                return np.array([0., math.copysign(speed, error)]), 'clearance_rotate_before_forward'
            self.stage = 'settle'
            self.settle_started = time_s
        if self.stage == 'settle':
            if time_s-self.settle_started < .3:
                return np.zeros(2), 'clearance_rotation_braking'
            self.stage = 'forward'
        delta = self.goal[:2]-pose[:2]
        distance = float(np.linalg.norm(delta))
        tolerance=.035
        normal_ready=True
        if self.config.get('docking_transitions',{}).get('enabled'):
            normal_ready=bool(self.endpoint_checker(grid).batch_poses([pose],require_known=True).all())
            if not normal_ready:tolerance=.01
        if distance <= .035 and normal_ready:
            self.active = False
            self.stage = 'completed'
            return np.zeros(2), 'clearance_normal_padding_reached'
        angle = wrap(math.atan2(delta[1], delta[0])-pose[2])
        if abs(angle) > .4:
            self.active = False
            self.stage = 'failed'
            return np.zeros(2), 'clearance_route_deviation'
        if distance<=.01 and not normal_ready:
            self.active=False;self.stage='failed'
            return np.zeros(2),'clearance_endpoint_not_in_normal_known_space'
        speed = min(.12, math.sqrt(1.2*max(0., distance-tolerance)))
        return np.array([speed, np.clip(2*angle, -.25, .25)]), 'clearance_forward_to_open_space'
