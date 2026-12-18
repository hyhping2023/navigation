"""Bounded observation of an unconfirmed, measured target position."""
import math
import numpy as np
from rgbdnav.planning import wrap
from .trajectory import transit_command
from .transit_clearance import margin
from .transit_following import speed_cap


class CandidateInspection:
    def __init__(self, settings):
        self.settings = settings
        self.epoch = None
        self.started = None
        self.moves = 0
        self.phase = 'idle'
        self.hold_since = None
        self.source_sequence = None
        self.reason = None

    def finish(self, policy, reason):
        if policy.transit_role == 'candidate_observation':
            policy.transit_path = None
            policy.transit_role = None
        self.phase = 'finished'
        self.reason = reason

    def command(self, policy, frame, pose, stopped):
        if self.epoch != policy.epoch:
            self.__init__(self.settings)
            self.epoch = policy.epoch
        if self.phase == 'finished':
            return None
        fix = policy.target.fix
        if fix is None or 'center' not in fix:
            return None
        center = np.asarray(fix['center'], float)
        valid = (center.shape == (3,) and np.isfinite(center).all() and
                 fix.get('finite_surface_validated', False) and
                 0 <= frame.time_s-fix['time_s'] <= self.settings['source_age_s'])
        if not valid:
            if self.started is not None:
                self.finish(policy, 'candidate_stale_or_invalid')
            return None
        if self.started is None:
            self.started = frame.time_s
            self.phase = 'face'
            policy.transit_path = None
            policy.transit_role = 'candidate_observation'
        self.source_sequence = fix['sequence']
        if frame.time_s-self.started >= self.settings['maximum_s']:
            self.finish(policy, 'observation_budget_exhausted')
            return None
        circle = policy._planning_circle()
        if self.phase == 'move' and policy.transit_path is not None:
            command, done = transit_command(pose, policy.transit_path,
                speed_cap(margin(policy._refresh_circle(),pose),policy.v3['exploration_speed_m_s'],
                          policy.v3['clearance_following']), endpoint_tolerance=.04)
            if done:
                if not stopped:
                    return np.zeros(2)
                policy.transit_path = None
                self.phase = 'face'
                self.hold_since = None
            elif policy._waiting_for_pivot_reference(command):
                return np.zeros(2)
            elif command.any() and policy._gate(pose, command):
                policy.status = 'v3_candidate_observation_approach'
                return command
            else:
                policy.transit_path = None
                self.phase = 'face'
                self.hold_since = None
                policy.status = 'v3_candidate_observation_path_rejected'
                return np.zeros(2)
        delta = center[:2]-pose[:2]
        distance = float(np.linalg.norm(delta))
        if distance < .05:
            self.finish(policy, 'candidate_has_no_usable_bearing')
            return None
        yaw = math.atan2(delta[1], delta[0])
        error = wrap(yaw-pose[2])
        if abs(error) > self.settings['heading_tolerance_rad']:
            self.phase = 'face'
            self.hold_since = None
            command = np.array([0., np.clip(1.5*error, -.3, .3)])
            if policy._waiting_for_pivot_reference(command):
                return np.zeros(2)
            policy.status = 'v3_face_unconfirmed_metric_candidate'
            return command if policy._gate(pose, command) else np.zeros(2)
        policy.status = 'v3_candidate_fresh_observation_hold'
        self.phase = 'hold'
        if not stopped:
            self.hold_since = None
            return np.zeros(2)
        if self.hold_since is None:
            self.hold_since = frame.time_s
        if frame.time_s-self.hold_since < self.settings['hold_s']:
            return np.zeros(2)
        if self.moves >= self.settings['maximum_moves']:
            self.finish(policy, 'candidate_not_confirmed_after_bounded_views')
            return None
        # The candidate ranks a short observation prefix; it never supplies
        # free cells, a docking pose, a confirmed identity, or reverse authority.
        for length in (self.settings['prefix_m'], .18, .10):
            if distance-length < self.settings['minimum_target_range_m']:
                continue
            endpoint = pose[:2]+delta/distance*length
            path = circle.plan(pose, endpoint)
            if path is None or len(path) < 2:
                continue
            if np.linalg.norm(np.diff(path, axis=0), axis=1).sum() > self.settings['maximum_route_m']:
                continue
            policy.transit_path = path
            policy.transit_role = 'candidate_observation'
            self.moves += 1
            self.phase = 'move'
            self.hold_since = None
            policy.status = 'v3_candidate_observation_prefix_planned'
            return np.zeros(2)
        self.finish(policy, 'no_certified_candidate_observation_prefix')
        return None

    def diagnostics(self):
        return dict(phase=self.phase, started_s=self.started, moves=self.moves,
            source_sequence=self.source_sequence, hold_since_s=self.hold_since,
            reason=self.reason, free_space_authority=False, docking_authority=False)
