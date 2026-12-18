"""Laser navigation: forward cruise, a latched parking point, then fast rotation."""
import math
import numpy as np
from .v61_navigator import V61Navigator
from .v6_navigator import V6Navigator
from .curvature_map import ArcChecker, advance
from .depth_safety import clearance_escape, clearance_gap, reachable_prefix
from .forward_controller import ForwardRouteController
from .clearance_recovery import ClearanceRecovery, RecoveryChecker
from .object_front import front_errors
from .waypoint_navigator import wrap


class V71Navigator(V61Navigator):
    def __init__(self, config):
        super().__init__(config)
        self.controller = ForwardRouteController(config)

    @property
    def forward(self):
        return self.config['forward_navigation']

    @property
    def preferred_parking_distance(self):
        return self.alignment['preferred_standoff_m']

    @property
    def safety_velocity(self):
        return self.last_command

    def blocked_alignment_step(self, grid, pose, desired, error, time_s, info):
        return None

    def command_checker(self, grid):
        return ArcChecker(grid)

    def reset(self):
        super().reset()
        self.controller = ForwardRouteController(self.config)
        self.parking_anchor = None
        self.parking_front = None
        self.parking_corrections = 0
        self.heading_corrections = 0
        self.parking_verify_started = None
        self.reverse_distance = 0.
        self._previous_output_time = None
        self.route_progress_recoveries = 0
        self.clearance_recovery = ClearanceRecovery(self.config)

    def remaining_route_length(self, pose):
        if len(self.path_se2) < 2:
            return 0.
        cursor = min(self.controller.cursor, len(self.path_se2)-2)
        a, b = self.path_se2[cursor:cursor+2, :2]
        delta = b-a
        fraction = np.clip((pose[:2]-a)@delta/max(delta@delta, 1e-12), 0., 1.)
        return float((1.-fraction)*np.linalg.norm(delta)
            + np.linalg.norm(np.diff(self.path_se2[cursor+1:, :2], axis=0), axis=1).sum())

    def rolling_ready(self, pose):
        """Commit short safe prefixes before selecting another route.

        A fixed 35cm replan radius exceeds some budgeted 20-25cm routes.
        Scale it by executable route length and require measured progress;
        do not restart a planned rotation before it has been performed.
        """
        if self.goal is None or not len(self.path_se2):
            return False
        if self.controller.cursor >= len(self.path_se2)-1 and len(self.path_se2)>1:
            return True
        length = float(np.linalg.norm(np.diff(self.path_se2[:, :2], axis=0), axis=1).sum())
        if length < .02:
            return abs(wrap(self.goal[2]-pose[2])) <= .07
        threshold = min(self.forward['rolling_replan_distance_m'], max(.035, length*.30))
        # A loop can end beside its start while most of the route is unexecuted.
        # Measure remaining arclength from the follower's committed segment;
        # projecting onto a later, nearby segment would skip the turn as well.
        remaining = self.remaining_route_length(pose)
        progress = max(0., length-remaining)
        return (np.linalg.norm(self.goal[:2]-pose[:2]) <= threshold
            and remaining <= threshold
            and progress >= min(.08, length*.4))

    def _escape(self, grid, pose):
        # Reverse is exclusively a short clearance recovery, never a route.
        checker = ArcChecker(grid)
        options = []
        for v in (self.safety['escape_speed_m_s'], -self.safety['escape_speed_m_s']):
            if v < 0 and self.reverse_distance >= self.forward['recovery_reverse_budget_m']:
                continue
            for w in (0., -.22, .22):
                command = np.array([v, w])
                if clearance_escape(grid, pose, command, previous=self.last_command):
                    gap = clearance_gap(checker, advance(pose, command, .8))
                    options.append((gap+(.015 if v > 0 else 0.), command))
        forward = [item for item in options if item[1][0] > 0.]
        if forward:
            return max(forward, key=lambda x: x[0])[1]
        if self._begin_clearance_recovery(grid, pose):
            return self.clearance_recovery.command(grid, pose, self.time_s)[0]
        return max(options, key=lambda x: x[0])[1] if options else None

    def _begin_clearance_recovery(self, grid, pose):
        if self.station_phase in ('settle', 'align', 'observe') or not self.forward.get('turn_forward_clearance_recovery', False):
            return False
        if not self.clearance_recovery.plan(grid, pose, self.time_s):
            return False
        self.path_se2 = self.clearance_recovery.path.copy()
        self.path = self.path_se2[:, :2]
        self.goal = self.clearance_recovery.goal.copy()
        self.plan_start = pose.copy()
        self.plan_id += 1
        self.plan_info = dict(planner='bounded_known_free_turn_then_forward_recovery',
            recovery_hard_margin_m=self.clearance_recovery.margin, full_sweep_checked=True)
        self.parking = False
        self.parking_anchor = self.parking_front = None
        self.navigation_phase = self.mode = 'clearance_recovery'
        self.station_phase = 'recovery'
        self.station_reserved = False
        self.goal_role = 'clearance_recovery'
        self.station_heading = self.goal[2]
        return True

    def _clearance_recovery_step(self, grid, pose, info):
        command, reason = self.clearance_recovery.command(grid, pose, self.time_s)
        info['clearance_recovery_details'] = dict(self.clearance_recovery.last_info,
            stage=self.clearance_recovery.stage)
        if not self.clearance_recovery.active:
            self.goal = self.plan_start = None
            self.path_se2 = np.empty((0, 3))
            self.path = self.path_se2[:, :2]
            self.navigation_phase = 'cruise'
            self.station_phase = 'travel' if self.scan_complete else 'initial_scan'
            self.mode = 'approach' if self.scan_complete else 'initial_scan'
            self.idle_anchor = pose.copy()
            self.last_effective_motion_s = self.time_s
            self.progress_phase = None
            self.controller.reset()
            if self.clearance_recovery.stage == 'failed' and self.clearance_recovery.attempts >= 2:
                return self.output(command, reason, info, failure='clearance_recovery_exhausted')
        return self.output(command, reason, info)

    def replan(self, grid, pose, target, time_s, *, docking=False):
        super().replan(grid, pose, target, time_s, docking=docking)
        self.controller.reset()
        self.parking_anchor = self.goal.copy() if self.parking and self.goal is not None else None
        front = target.front_pose(time_s, provisional=True)
        self.parking_front = ({k: v.copy() if isinstance(v, np.ndarray) else v
            for k, v in front.items()} if self.parking and front is not None else None)
        if self.parking_front is not None:
            self.station_heading = self.parking_front['heading_rad']
        self.parking_verify_started = None

    def _search_step(self, grid, pose, time_s):
        self._searching = True
        self.mode = 'explore'
        info = dict(stage='active_search', target_required_for_motion=False)
        if self._search_progress(grid, pose, time_s):
            return self.output([0., 0.], 'no_new_search_coverage_or_translation', info,
                failure='exploration_stalled')
        if (self.goal is None or self.rolling_ready(pose)) and time_s-self._search_plan_time >= .4:
            self._search_replan(grid, pose, time_s)
        if self.goal is not None and len(self.path_se2) > 1:
            self.controller.last_command = self.last_command.copy()
            command, control = self.controller.command(grid, pose, self.path_se2, self.goal)
            self.controller_preview = self.controller.preview.copy()
            info.update(control, search_selection=self.search.last_info)
            if command.any():
                self.blocked_start = None
                return self.output(command, control['reason'], info)
            if self.blocked_start is None:
                self.blocked_start = time_s
            elif time_s-self.blocked_start > .8:
                self.search.failed.append((time_s, self.goal[:2].copy()))
                self.goal = None
        escape = self._escape(grid, pose)
        if escape is not None:
            return self.output(escape, 'search_clearance_escape', info)
        for sign in (self.scan_direction, -self.scan_direction):
            command = np.array([0., sign*.6])
            if reachable_prefix(ArcChecker(grid), pose, self.last_command, command, .35):
                self.scan_direction = sign
                return self.output(command, 'search_scan_for_alternative_route', info)
        return self.output([0., 0.], 'search_wait_for_new_safe_observation', info)

    def step(self, grid, geometry, target, time_s):
        self.time_s = time_s
        transform = geometry.map_from_base
        pose = np.r_[transform[:2, 3], math.atan2(transform[1, 0], transform[0, 0])]
        self._grid, self._pose = grid, pose
        confirmed = target.confirmed(time_s)
        front = target.front_pose(time_s, provisional=True) if confirmed else None
        self.active_front = front
        bearing = self.target_bearing(target, pose, time_s) if confirmed else 0.
        info = dict(pose_xy=pose[:2].tolist(), pose_yaw=float(pose[2]), target_confirmed=confirmed,
            front_pose_ready=bool(front is not None and front['ready']),
            target_center_bearing_error_rad=bearing,
            segmentation_source_age_s=float(time_s-target.last_seen) if confirmed else None,
            effective_margin_m=ArcChecker(grid).margin)
        if front is not None:
            info['front_errors'] = front_errors(front, pose, self.preferred_parking_distance)
        if self.terminal:
            return self.output([0., 0.], 'arrival_latched', info, terminal=True)
        if self.exit_failure is not None:
            return self.output([0., 0.], self.exit_failure[0], info, failure=self.exit_failure[1])
        if not geometry.tracked:
            if self.lost_since is None:
                self.lost_since = time_s
            return self.output([0., 0.], 'visual_tracking_lost', info,
                failure='localization_lost' if time_s-self.lost_since > self.p['lost_timeout_s'] else None)
        self.lost_since = None
        if self.clearance_recovery.active:
            return self._clearance_recovery_step(grid, pose, info)
        if not self.scan_complete:
            result = self._startup(grid, pose, time_s)
            if result is not None:
                return result
        if not confirmed or time_s < self._recovery_until:
            return self._search_step(grid, pose, time_s)
        if self._searching:
            self._searching = False
            self.plan_start = None
            self.goal = None
            self.station_phase = 'travel'
            self.idle_anchor = pose.copy()
            self.last_effective_motion_s = time_s
        # Observation has its own bounded verification interval. Camera/laser
        # jitter cannot send the robot straight back into a docking servo.
        if self.station_phase not in ('settle', 'align', 'observe'):
            failure = self.termination_check(pose, time_s)
            if failure is not None:
                if self.station_phase == 'travel' and failure[1] == 'navigation_stalled':
                    if self._begin_clearance_recovery(grid, pose):
                        return self._clearance_recovery_step(grid, pose, info)
                    if not self.parking and self.route_progress_recoveries < 2:
                        self.route_progress_recoveries += 1
                        self.last_effective_motion_s = time_s
                        return self.no_station_result(grid, pose, target, time_s, info)
                self.exit_failure = failure
                return self.output([0., 0.], failure[0], info, failure=failure[1])
        if self.plan_start is None or (self.goal is None and time_s-self.last_plan >= .5):
            self.replan(grid, pose, target, time_s)
        if self.goal is None:
            return self.no_station_result(grid, pose, target, time_s, info)
        if self.station_phase == 'travel' and self.progress_failure(pose, time_s, target):
            self.route_progress_recoveries += 1
            if self.parking or self.route_progress_recoveries > 2:
                return self.output([0., 0.], 'no_forward_translation_progress', info, failure='navigation_stalled')
            self.phase_anchor = pose.copy()
            self.phase_progress_time = time_s
            return self.no_station_result(grid, pose, target, time_s, info)
        remaining = float(np.linalg.norm(self.goal[:2]-pose[:2]))
        info.update(goal_pose=self.goal.tolist(), goal_distance_m=remaining)
        checker = ArcChecker(grid)
        if self.station_phase == 'travel':
            if (self.parking and remaining <= self.forward['parking_position_tolerance_m']
                    and self.remaining_route_length(pose) <= self.forward['parking_position_tolerance_m']):
                self.station_phase = 'settle'
                self.station_started = time_s
                self.parking_verify_started = time_s
                return self.output([0., 0.], 'brake_at_latched_parking_point', info)
            if not self.parking and self.rolling_ready(pose):
                if time_s-self.last_plan >= .3:
                    self.replan(grid, pose, target, time_s)
                    if self.goal is None:
                        return self.no_station_result(grid, pose, target, time_s, info)
            self.controller.last_command = self.last_command.copy()
            command, control = self.controller.command(grid, pose, self.path_se2, self.goal, parking=self.parking)
            self.controller_preview = self.controller.preview.copy()
            info.update(control)
            if command.any():
                self.blocked_start = None
            elif self.blocked_start is None:
                self.blocked_start = time_s
            elif time_s-self.blocked_start > .8 and time_s-self.last_plan > .8:
                self.replan(grid, pose, target, time_s)
            return self.output(command, control['reason'], info)
        if self.station_phase == 'settle':
            if time_s-self.station_started < self.forward['parking_settle_s']:
                return self.output([0., 0.], 'latched_parking_braking', info)
            self.station_phase = 'align'
            self.navigation_phase = 'final_alignment'
        if self.station_phase == 'align':
            # The final center/normal are latched, so consecutive noisy depth
            # estimates do not alternately request different parking points.
            anchor_front = self.parking_front or front
            if anchor_front is None:
                return self.output([0., 0.], 'parking_front_geometry_missing', info,
                    failure='target_front_unverified')
            error_state = front_errors(anchor_front, pose, self.preferred_parking_distance)
            offset = wrap(pose[2]+error_state['center_bearing_error_rad']-anchor_front['heading_rad'])
            desired = anchor_front['heading_rad']+np.clip(offset, -.04, .04)
            error = wrap(desired-pose[2])
            info['station_required_turn_heading_rad'] = wrap(desired)
            if abs(error) > self.forward['turn_tolerance_rad'] and not self.parking_turn_clear(grid, pose, desired, reserve=False):
                guarded = self.blocked_alignment_step(grid, pose, desired, error, time_s, info)
                if guarded is not None:
                    return guarded
                return self.output([0., 0.], 'latched_parking_turn_blocked', info,
                    failure='final_alignment_blocked')
            if abs(error) > self.forward['turn_tolerance_rad']:
                if time_s-self.parking_verify_started > self.forward['terminal_timeout_s']:
                    return self.output([0., 0.], 'latched_alignment_timeout', info, failure='final_alignment_timeout')
                return self.output([0., self.controller.turn_speed(error)], 'fast_rotate_at_parking_point', info)
            self.station_phase = 'observe'
            self.observe_started = time_s
            self.station_checks = []
            return self.output([0., 0.], 'request_fresh_station_detection', info)
        if self.station_phase == 'observe':
            checks = [(t, n) for t, n in self.station_checks if t >= self.observe_started]
            if len(checks) >= 2 and self.arrival_ready(target, pose, time_s, None, bearing):
                self.goal_role = 'precision'
                self.dock_refined = True
                self.terminal = True
                return self.output([0., 0.], 'visual_approach_complete', info, terminal=True)
            elapsed = time_s-self.observe_started
            # At most one substantial, multi-view-confirmed correction. Small
            # estimate jitter keeps XY locked; failed verification remains a
            # failure rather than loosening the ARRIVE predicate.
            current = target.front_pose(time_s)
            if current is not None and elapsed >= 1. and len(checks) >= 3:
                if (self.final_position_ready(target, pose, time_s, None)
                        and self.observation_alignment_needed(target, pose, time_s, bearing)
                        and self.heading_corrections < 1):
                    self.heading_corrections += 1
                    self.parking_front = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in current.items()}
                    self.station_phase = 'align'
                    return self.output([0., 0.], 'single_fresh_heading_correction_without_translation', info)
                desired = current['center_xy']+self.preferred_parking_distance*current['normal_xy']
                shift = float(np.linalg.norm(desired-pose[:2]))
                info['fresh_station_position_discrepancy_m'] = shift
                if shift >= self.forward['parking_reanchor_distance_m'] and self.parking_corrections < 1:
                    self.parking_corrections += 1
                    self.replan(grid, pose, target, time_s)
                    return self.output([0., 0.], 'single_verified_parking_correction', info)
            if time_s-self.parking_verify_started >= self.forward['terminal_timeout_s']:
                return self.output([0., 0.], 'parking_verification_exhausted_without_shuttling', info,
                    failure='terminal_pose_unverified')
            return self.output([0., 0.], 'verify_latched_parking_pose', info)
        raise RuntimeError(self.station_phase)

    def output(self, command, reason, info, *, failure=None, terminal=False):
        command = np.asarray(command, float).copy()
        previous_request = self.last_command.copy()
        previous = self.safety_velocity.copy()
        if self._previous_output_time is not None:
            self.reverse_distance += max(0., -previous[0])*min(.2, max(0., self.time_s-self._previous_output_time))
        self._previous_output_time = self.time_s
        escape = reason in ('startup_clearance_escape', 'search_clearance_escape')
        if command[0] < 0 and (not escape or self.reverse_distance >= self.forward['recovery_reverse_budget_m']):
            command[:] = 0.
            reason = 'unapproved_reverse_rejected'
        if self._grid is not None and command.any():
            if self.clearance_recovery.active:
                checker = RecoveryChecker(self._grid)
                checker.margin = self.clearance_recovery.margin
                horizon = .35 if abs(command[0]) < 1e-8 else self.safety['prediction_horizon_s']
                if not reachable_prefix(checker, self._pose, previous, command, horizon):
                    command[:] = 0.
                    reason = 'clearance_laser_braking_blocked'
                info.update(recovery_hard_margin_m=checker.margin,
                    clearance_recovery_requires_known_space=True, checked_command_horizon_s=horizon,
                    live_depth_and_braking_gate=True, directional_laser_braking_gate=True)
            elif escape:
                if not clearance_escape(self._grid, self._pose, command, previous=previous):
                    command[:] = 0.
                    reason = 'clearance_escape_recheck_blocked'
                info['clearance_escape_preserves_hard_footprint'] = True
            else:
                checker = self.command_checker(self._grid)
                horizon = .35 if abs(command[0]) < 1e-8 else self.safety['prediction_horizon_s']
                selected = None
                for factor in (1., .8, .55, .3):
                    proposed = command*factor
                    if reachable_prefix(checker, self._pose, previous, proposed, horizon):
                        selected = proposed
                        break
                if selected is None:
                    command[:] = 0.
                    reason = 'live_laser_safety_brake'
                    # Persist a blocked goal briefly before a fresh route is
                    # selected. Never relax obstacle/unknown masks for speed.
                    if self.station_phase == 'travel' and self.time_s-self.last_plan > .8:
                        self.goal = None
                else:
                    command = selected
                info.update(checked_command_horizon_s=horizon, live_depth_and_braking_gate=True,
                    directional_laser_braking_gate=True, speed_limit_uses_global_minimum_gap=False)
        info.update(safety_previous_command_vw=previous_request.tolist(),
            safety_previous_velocity_vw=previous.tolist(),
            active_semantic_search=self._searching, startup_full_panorama_required=True,
            startup_net_rotation_rad=self._survey_net_angle, forward_route_required=True,
            reverse_only_for_bounded_clearance_recovery=escape,
            reverse_recovery_distance_m=self.reverse_distance,
            parking_point_latched=self.parking_anchor is not None,
            parking_corrections=self.parking_corrections, heading_corrections=self.heading_corrections,
            route_progress_recoveries=self.route_progress_recoveries)
        return V6Navigator.output(self, command, reason, info, failure=failure, terminal=terminal)
