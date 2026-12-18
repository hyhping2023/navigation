"""Small, leased startup retreats along an executed C1-localized approach.

This controller owns its reverse permission. It never grants reverse permission
to the ordinary forward trajectory follower or certifies a completed panorama.
"""
import math

import numpy as np

from .curvature_map import advance
from .motion_lease import discrete_motion_commands, leased_motion_safe
from .waypoint_navigator import wrap


class StartupReverse:
    stages = ('reverse_brake', 'reverse_retreat', 'reverse_observe')

    def __init__(self, config):
        self.config = config
        self.settings = config.get('startup_reverse_reobserve', {})
        self.enabled = bool(self.settings.get('enabled'))
        self.trail = []
        self.attempts = 0
        self.distance = 0.
        self.active = False
        self.start = None
        self.goal_distance = 0.
        self.previous_xy = None
        self.stopped_since = None
        self.observe_since = None
        self.observations = 0
        self.last_observation = -math.inf
        self.offered_at = None
        self.offered = np.zeros(2)
        self.last_reason = 'not_requested'

    def record_forward(self, pose, velocity):
        if not self.enabled or self.active:
            return
        pose = np.asarray(pose, float)
        if not self.trail:
            self.trail.append(pose.copy())
        elif velocity[0] > .005:
            distance = np.linalg.norm(pose[:2] - self.trail[-1][:2])
            if distance > .04:
                # Discontinuous localization cannot certify a swept approach.
                self.trail = [pose.copy()]
            elif distance >= .002:
                self.trail.append(pose.copy())
                self.trail = self.trail[-256:]

    def on_trail(self, poses):
        if len(self.trail) < 2:
            return False
        points = np.asarray(poses, float).reshape(-1, 3)[:, :2]
        trail = np.asarray(self.trail)[:, :2]
        a, delta = trail[:-1], np.diff(trail, axis=0)
        norm = np.sum(delta * delta, axis=1)
        along = np.clip(np.sum((points[:, None] - a) * delta, axis=2)
                        / np.maximum(norm, 1e-12), 0., 1.)
        nearest = a + along[..., None] * delta
        return bool((np.linalg.norm(points[:, None] - nearest, axis=2).min(axis=1) <= .02).all())

    def progress(self, pose):
        direction = np.array([math.cos(self.start[2]), math.sin(self.start[2])])
        delta = np.asarray(pose)[:2] - self.start[:2]
        return -float(delta @ direction), float(delta @ np.array([-direction[1], direction[0]]))

    def begin(self, checker, pose, t, remaining_distance):
        self.offered_at = None
        if (not self.enabled or self.active or self.attempts >= self.settings['maximum_attempts']
                or len(self.trail) < 2):
            self.last_reason = 'no_remaining_reverse_attempt_or_executed_approach'
            return False
        direction = np.array([math.cos(pose[2]), math.sin(pose[2])])
        # Endpoints must lie inside the actually executed longitudinal extent;
        # the lateral trail tolerance must not extend an unseen rear endpoint.
        extent = (np.asarray(self.trail)[:, :2] - pose[:2]) @ direction
        for distance in self.settings['distances_m']:
            if (distance > remaining_distance - .005
                    or self.distance + distance > self.settings['maximum_total_reverse_m'] + 1e-9
                    or distance > -extent.min() - .005):
                continue
            path = np.array([advance(pose, [-distance, 0.], u)
                             for u in np.linspace(0., 1., int(math.ceil(distance / .01)) + 1)])
            if not self.on_trail(path) or not checker.motion(pose, [-distance, 0.], 1.):
                continue
            self.start = np.asarray(pose, float).copy()
            self.goal_distance = float(distance)
            self.path = path
            self.active = True
            self.attempts += 1
            self.started = t
            self.stopped_since = self.observe_since = None
            self.observations = 0
            self.last_observation = -math.inf
            self.previous_xy = self.start[:2].copy()
            self.last_reason = 'brake_before_reverse'
            return True
        self.last_reason = 'no_checked_5_to_10cm_executed_approach'
        return False

    def bounded_command(self, pose, previous, command, remaining_distance):
        if not self.active or command[0] >= 0. or abs(command[1]) > 1e-9:
            return False
        progress, lateral = self.progress(pose)
        if abs(lateral) > .02 or abs(wrap(pose[2] - self.start[2])) > .08:
            return False
        execution = self.config['execution']
        sequence = discrete_motion_commands(execution, previous, command,
            execution['command_lease_s'] + 1. / execution['control_hz'])
        q = np.asarray(pose, float).copy()
        poses = [q.copy()]
        travel = 0.
        for velocity in sequence:
            travel += abs(velocity[0]) / execution['control_hz']
            q = advance(q, velocity, 1. / execution['control_hz'])
            poses.append(q.copy())
        return bool(self.progress(q)[0] <= self.goal_distance + 1e-9
                    and self.distance + travel <= self.settings['maximum_total_reverse_m'] + 1e-9
                    and travel <= remaining_distance and self.on_trail(poses))

    def permits(self, checker, pose, previous, command, t, remaining_distance):
        return bool(self.enabled and self.active and self.offered_at == t
                    and np.allclose(command, self.offered, atol=1e-9, rtol=0.)
                    and abs(command[0]) <= self.settings['speed_m_s'] + 1e-9
                    and self.bounded_command(pose, previous, command, remaining_distance)
                    and leased_motion_safe(checker, pose, previous, command))

    def step(self, stage, checker, pose, previous, t, remaining_distance, *, scan_time=None, scan_valid=True):
        self.offered_at = None
        previous = np.asarray(previous, float)
        scan_time = t if scan_time is None else scan_time
        fresh = scan_valid and 0. <= t - scan_time <= .15
        if self.previous_xy is not None:
            self.distance += float(np.linalg.norm(pose[:2] - self.previous_xy))
        self.previous_xy = np.asarray(pose)[:2].copy()
        stopped = np.max(abs(previous)) <= .005
        if stage == 'reverse_brake':
            if not stopped or not fresh:
                self.stopped_since = None
            elif self.stopped_since is None:
                self.stopped_since = t
            elif t - self.stopped_since >= self.settings['settle_s']:
                stage = 'reverse_retreat'
            self.last_reason = 'brake_before_reverse'
        if stage == 'reverse_retreat':
            progress, _ = self.progress(pose)
            self.last_reason = 'reverse_distance_reached'
            if (fresh and t - self.started < self.settings['timeout_s']
                    and progress < self.goal_distance - .008):
                for speed in (self.settings['speed_m_s'], .04, .02):
                    command = np.array([-min(speed, self.settings['speed_m_s']), 0.])
                    if (self.bounded_command(pose, previous, command, remaining_distance)
                            and leased_motion_safe(checker, pose, previous, command)):
                        self.offered_at = t
                        self.offered = command.copy()
                        self.last_reason = 'startup_reverse_reobserve_drive'
                        return stage, command, self.last_reason
                self.last_reason = 'reverse_route_or_full_braking_changed'
            elif t - self.started >= self.settings['timeout_s']:
                self.last_reason = 'reverse_timeout'
            stage = 'reverse_observe'
        if stage == 'reverse_observe':
            if not stopped or not fresh:
                self.observe_since = None
                self.observations = 0
            else:
                if self.observe_since is None:
                    self.observe_since = t
                if scan_time >= self.observe_since and scan_time > self.last_observation:
                    self.observations += 1
                    self.last_observation = scan_time
                if (t - self.observe_since >= self.settings['observe_s']
                        and self.observations >= 3):
                    self.active = False
                    # Only the executed part of the approach remains available.
                    direction = np.array([math.cos(pose[2]), math.sin(pose[2])])
                    self.trail = [q for q in self.trail if (q[:2] - pose[:2]) @ direction < -.002]
                    self.trail.append(np.asarray(pose).copy())
                    return 'seek_viewpoint', np.zeros(2), 'startup_reverse_fresh_scan_ready'
            return stage, np.zeros(2), 'startup_reverse_stop_and_reobserve'
        return stage, np.zeros(2), 'startup_reverse_brake_and_settle'

    def diagnostics(self):
        return dict(enabled=self.enabled, attempts=self.attempts, distance_m=self.distance,
                    active=self.active, executed_approach_samples=len(self.trail),
                    target_distance_m=self.goal_distance, stopped_observations=self.observations,
                    last_reason=self.last_reason)
