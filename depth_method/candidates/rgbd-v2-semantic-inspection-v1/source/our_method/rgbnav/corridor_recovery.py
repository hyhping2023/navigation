"""Bounded forward curves out of a preferred-padding deadlock.

This is an explicit recovery transaction, using the existing hard margin.
Every padded rectangle must be observed free, including RGB low-obstacle
vetoes; an endpoint must regain ordinary padding and improved clearance.
Ordinary navigation margins, occupancy and arrival requirements are unchanged.
"""
import math
import numpy as np

from .clearance_recovery import ClearanceRecovery, RecoveryChecker
from .curvature_map import advance
from .depth_safety import clearance_gap
from .waypoint_navigator import wrap


class ForwardCorridorRecovery(ClearanceRecovery):
    def reset(self):
        super().reset()
        self.curved = False
        self.cursor = 0
        self.travelled = 0.
        self.previous_pose = None

    def plan(self, grid, pose, time_s):
        if self.active:
            return True
        if super().plan(grid, pose, time_s):
            self.curved = False
            return True
        if self.attempts >= 2:
            return False
        maximum = float(self.config['docking_transitions']['recovery_corridor_max_distance_m'])
        if not .35 < maximum <= .9:
            raise ValueError('Forward recovery corridor must be bounded inside(0.35,0.9]m')
        pose = np.asarray(pose, float)
        hard = RecoveryChecker(grid)
        hard.margin = self.margin
        ordinary = RecoveryChecker(grid)
        if not hard.batch_poses([pose], require_known=True).all():
            return False
        initial_gap = clearance_gap(ordinary, pose)
        lengths = sorted(set(v for v in (.35, .5, .65, .8, maximum) if v <= maximum))
        candidates = []
        for length in lengths:
            for angle in (0., -.1, .1, -.2, .2, -.4, .4, -.6, .6):
                path = np.array([advance(pose, [length, angle], t)
                    for t in np.linspace(0., 1., int(math.ceil(length / .01)) + 1)])
                if not hard.batch_poses(path, require_known=True).all():
                    continue
                end = path[-1]
                if not ordinary.batch_poses([end], require_known=True).all():
                    continue
                gap = clearance_gap(ordinary, end)
                if gap < initial_gap + .035:
                    continue
                candidates.append((length + .12 * abs(angle) - 1.5 * min(.3, gap), path, length, angle, gap))
        if not candidates:
            self.last_info = dict(reason='no_complete_known_free_forward_corridor')
            return False
        _, self.path, length, angle, gap = min(candidates, key=lambda c: c[0])
        self.goal = self.path[-1].copy()
        self.active = self.curved = True
        self.attempts += 1
        self.started = time_s
        self.stage = 'curve'
        self.settle_started = None
        self.cursor = 0
        self.travelled = 0.
        self.previous_pose = pose.copy()
        self.last_info = dict(reason='known_free_forward_corridor_to_normal_padding',
            planner='bounded_known_free_forward_corridor_recovery', hard_margin_m=self.margin,
            normal_margin_m=ordinary.margin, endpoint=self.goal.tolist(), attempts=self.attempts,
            maximum_seconds=9., maximum_forward_distance_m=maximum, selected_distance_m=length,
            selected_angle_rad=angle, endpoint_clearance_m=gap, full_sweep_checked=True,
            require_known_space=True, reverse_used=False, occupancy_unchanged=True)
        return True

    def command(self, grid, pose, time_s):
        if not self.curved or not self.active:
            return super().command(grid, pose, time_s)
        pose = np.asarray(pose, float)
        self.travelled += float(np.linalg.norm(pose[:2] - self.previous_pose[:2]))
        self.previous_pose = pose.copy()
        if time_s - self.started > 9. or self.travelled > self.last_info['maximum_forward_distance_m'] + .03:
            self.active = False
            self.stage = 'failed'
            return np.zeros(2), 'clearance_forward_corridor_budget_exhausted'
        normal_ready = bool(RecoveryChecker(grid).batch_poses([pose], require_known=True).all())
        if self.stage == 'curve_settle':
            if time_s - self.settle_started < .4:
                return np.zeros(2), 'clearance_forward_corridor_braking'
            self.active = False
            self.stage = 'completed' if normal_ready else 'failed'
            return np.zeros(2), ('clearance_normal_padding_reached' if normal_ready
                else 'clearance_endpoint_not_in_normal_known_space')
        distances = np.linalg.norm(self.path[self.cursor:, :2] - pose[:2], axis=1)
        nearest = self.cursor + int(distances.argmin())
        if distances.min() > .06:
            self.active = False
            self.stage = 'failed'
            return np.zeros(2), 'clearance_forward_corridor_deviation'
        self.cursor = nearest
        remaining = float(np.linalg.norm(self.goal[:2] - pose[:2]))
        if remaining <= .025 and normal_ready:
            self.stage = 'curve_settle'
            self.settle_started = time_s
            return np.zeros(2), 'clearance_forward_corridor_braking'
        if remaining <= .01 and not normal_ready:
            self.active = False
            self.stage = 'failed'
            return np.zeros(2), 'clearance_endpoint_not_in_normal_known_space'
        look_index = min(len(self.path) - 1, self.cursor + 12)
        delta = self.path[look_index, :2] - pose[:2]
        angle = wrap(math.atan2(delta[1], delta[0]) - pose[2])
        if abs(angle) > .4:
            self.active = False
            self.stage = 'failed'
            return np.zeros(2), 'clearance_forward_corridor_heading_deviation'
        a = self.config['execution']['linear_acceleration_m_s2']
        interval = 1. / self.config['execution']['observation_hz']
        available = max(0., remaining - .015)
        speed = min(.12, max(0., math.sqrt((a * interval) ** 2 + 2 * a * available) - a * interval))
        curvature = 2 * math.sin(angle) / max(.06, float(np.linalg.norm(delta)))
        if abs(curvature) > 1e-8:
            speed = min(speed, .3 / abs(curvature))
        return np.array([speed, speed * curvature]), 'clearance_follow_forward_corridor'
