"""Committed positional subgoals with live, independently certified commands.

The old route supplies a fixed reference, never permission to run open-loop.
Every proposed arc goes through current localization, sweep and brake checks.
Only straight portions of measured task connectors are consumed here; a bend
or terminal heading is handed back to the task policy after a stopped view.
"""
import math
import numpy as np
from rgbdnav.planning import wrap


class ContinuousTransit:
    def __init__(self, settings):
        self.settings = dict(settings)
        cruise = settings.get('cruise_speed_m_s', .12)
        baseline = settings.get('unlocalized_target_baseline')
        if baseline is not None and baseline != dict(cruise_speed_m_s=.12,maximum_distance_m=.6,lookahead_m=.3):
            raise ValueError('Unknown-target travel must retain the original baseline')
        if (settings.get('fixed_tracking_lookahead_for_localized_target') not in (None,True) or
                settings.get('fixed_tracking_lookahead_for_localized_target') and baseline is None):
            raise ValueError('Fixed tracking lookahead needs the explicit target-qualified speed policy')
        if (settings.get('revision') != 'rgbd-v2-continuous-transit-v1' or
                not isinstance(cruise, (int, float)) or isinstance(cruise, bool) or
                not math.isfinite(cruise) or not 0 < cruise <= .15 or
                not 0.15 <= settings['maximum_distance_m'] <= 0.9 or
                not 0.1 <= settings['lookahead_m'] <= 0.4 or
                not 0.015 <= settings['arrival_distance_m'] <= 0.05 or
                not 0.02 <= settings['maximum_cross_track_m'] <= 0.10 or
                not 0.015 <= settings['blend_turn_rad'] <= 0.18 or
                not 0.1 <= settings['hold_s'] <= 0.6 or
                not 2 <= settings['minimum_hold_frames'] <= 6 or
                not 5 <= settings['maximum_s'] <= 24 or
                not 0 < settings['maximum_live_shift_m'] <= 0.15 or
                not 0 < settings['maximum_live_yaw_rad'] <= 0.18 or
                not 0.5 <= settings['transit_semantic_period_s'] <= 2.0):
            raise ValueError('Explicit bounded continuous transit settings required')
        self.active = None
        self.serial = 0
        self.last = dict(status='idle', motion_authority=False)

    def reset(self, reason):
        self.active = None
        self.last = dict(self.last, status=reason, active=False, motion_authority=False)

    def begin(self, route, pose, goal, role, live_goal, stamp, sequence, geometry_epoch):
        reasons=('task_pose_connection', 'certified_task_pose_prefix')
        if self.settings.get('allow_certified_blocked_prefix',False):
            reasons+=('certified_task_pose_prefix_before_blocker',)
        if (self.active is not None or not route or route.get('proposal_only', False) or
                route.get('reason') not in reasons or
                not route.get('commands') or role not in ('exploration', 'semantic_support_approach',
                    'target_corridor_entry', 'target_approach', 'target_pending_evidence_approach',
                    'target_observation_approach', 'target_staging_approach')):
            return False
        commands = np.asarray(route['commands'], float)
        path = np.asarray(route['path'], float)
        if len(path) != len(commands) + 1:
            return False
        forward = np.flatnonzero(commands[:, 0] > 0)
        if not len(forward):
            return False
        first = int(forward[0])
        if abs(commands[first, 1]) > 1e-8:
            return False
        end = first + 1
        while end < len(commands) and commands[end, 0] > 0 and abs(commands[end, 1]) <= 1e-8:
            end += 1
        origin = path[first, :2].copy()
        delta = path[end, :2] - origin
        length = float(np.linalg.norm(delta))
        if length < 0.08 or np.linalg.norm(pose[:2] - origin) > 0.06:
            return False
        direction = delta / length
        baseline = self.settings.get('unlocalized_target_baseline')
        localized_fast = baseline is not None and live_goal is not None and role != 'exploration'
        travel = baseline if baseline is not None and not localized_fast else self.settings
        length = min(length, travel['maximum_distance_m'])
        heading = math.atan2(direction[1], direction[0])
        checkpoint = np.array([*(origin + length * direction), heading])
        self.serial += 1
        self.active = dict(identifier=self.serial, origin=origin, direction=direction, length=length,
            checkpoint=checkpoint, task_goal=np.asarray(goal).copy(), role=role,
            live_goal=None if live_goal is None else np.asarray(live_goal).copy(),
            started=float(stamp), source_sequence=int(sequence), geometry_epoch=int(geometry_epoch),
            route_map_revision=route['map_revision'], progress=0., phase='turn',
            cruise_speed_m_s=travel.get('cruise_speed_m_s',.12),lookahead_m=travel['lookahead_m'],
            localized_target_fast=localized_fast,
            hold_since=None, hold_sequences=[], arrival_time=None)
        self._diagnostic('committed')
        return True

    def _diagnostic(self, status, **extra):
        a = self.active
        if a is not None:
            self.last = dict(status=status, active=True, identifier=a['identifier'], phase=a['phase'],
                checkpoint_se2=a['checkpoint'].tolist(), task_goal_se2=a['task_goal'].tolist(),
                role=a['role'], progress_m=a['progress'], committed_distance_m=a['length'],
                source_sequence=a['source_sequence'], geometry_epoch=a['geometry_epoch'],
                reference_map_revision=a['route_map_revision'], motion_authority=False, **extra)
            self.last.update(speed_policy=('localized_target_fast' if a['localized_target_fast'] else
                'unlocalized_target_baseline' if self.settings.get('unlocalized_target_baseline') else 'legacy'),
                cruise_speed_limit_m_s=a['cruise_speed_m_s'],tracking_lookahead_m=a['lookahead_m'])

    def context_valid(self, stamp, geometry_epoch, live_goal):
        a = self.active
        if a is None:
            return False
        reason = None
        if geometry_epoch != a['geometry_epoch']:
            reason = 'geometry_changed'
        elif stamp - a['started'] > self.settings['maximum_s']:
            reason = 'bounded_transit_time_elapsed'
        elif a['live_goal'] is not None:
            if live_goal is None:
                reason = 'target_no_longer_available'
            elif (np.linalg.norm(np.asarray(live_goal)[:2]-a['live_goal'][:2]) > self.settings['maximum_live_shift_m'] or
                    abs(wrap(live_goal[2]-a['live_goal'][2])) > self.settings['maximum_live_yaw_rad']):
                reason = 'measured_target_changed'
        elif live_goal is not None:
            reason = 'new_target_acquired'
        if reason:
            self.reset(reason)
            return False
        return True

    def command(self, pose, stamp, sequence, stopped, certify):
        """Return None only when task planning should resume; zero is a stop."""
        a = self.active
        if a is None:
            return None
        p = self.settings
        pose = np.asarray(pose)
        delta = pose[:2] - a['origin']
        along = float(delta @ a['direction'])
        cross = float(np.linalg.norm(delta-along*a['direction']))
        a['progress'] = max(a['progress'], min(max(0., along), a['length']))
        remaining = float(np.linalg.norm(a['checkpoint'][:2]-pose[:2]))
        if cross > p['maximum_cross_track_m'] or along > a['length'] + p['arrival_distance_m']:
            self.reset('route_deviation')
            return np.zeros(2)
        if a['phase'] == 'hold' or remaining <= p['arrival_distance_m']:
            if a['phase'] != 'hold':
                a['phase'] = 'hold'
                a['arrival_time'] = stamp
            if stopped:
                if a['hold_since'] is None:
                    a['hold_since'] = stamp
                if sequence not in a['hold_sequences']:
                    a['hold_sequences'].append(sequence)
                if (stamp-a['hold_since'] >= p['hold_s']-1e-8 and
                        len(a['hold_sequences']) >= p['minimum_hold_frames']):
                    self.reset('checkpoint_observed')
                    return None
            else:
                a['hold_since'] = None
                a['hold_sequences'] = []
            self._diagnostic('checkpoint_stopped_observation', remaining_m=remaining)
            return np.zeros(2)
        target_s = max(0., along) + a['lookahead_m']
        extrapolated = bool(a['localized_target_fast'] and p.get('fixed_tracking_lookahead_for_localized_target'))
        if not extrapolated: target_s = min(a['length'], target_s)
        # This virtual point supplies heading only. Arrival is still the real
        # checkpoint; every actual arc and braking tail must be certified.
        aim = a['origin'] + target_s*a['direction'] - pose[:2]
        error = wrap(math.atan2(aim[1], aim[0])-pose[2])
        forward = (abs(error) <= p['blend_turn_rad'] if a['phase'] == 'turn' else abs(error) <= 0.45)
        if forward:
            # Decelerate only at this checkpoint, not each planner sample.
            cruise = min(a['cruise_speed_m_s'], max(0.015, 1.2*(remaining-p['arrival_distance_m']/2)))
            curvature = 2*math.sin(error)/max(float(np.linalg.norm(aim)), 0.08)
            for speed in sorted(set([cruise, min(cruise, .08), min(cruise, .04)]), reverse=True):
                command = np.array([speed, float(np.clip(speed*curvature, -.4, .4))])
                if certify(command):
                    a['phase'] = 'drive'
                    self._diagnostic('continuous_forward', remaining_m=remaining,
                        cross_track_m=cross, heading_error_rad=error,
                        heading_reference_extrapolated=extrapolated,
                        current_command_certified=True)
                    return command
        # A large initial rotation is intentional. Once driving, an unsafe
        # arc or large deviation goes back to planning instead of micro-turns.
        if a['phase'] == 'turn' and abs(error) > .015:
            turn = np.array([0., float(np.clip(1.5*error, -.3, .3))])
            if certify(turn):
                self._diagnostic('initial_heading', heading_error_rad=error,
                                 current_command_certified=True)
                return turn
        self.reset('current_motion_not_certified')
        return np.zeros(2)
