"""Full startup survey, clearance-aware travel and detection-independent search."""
import math
import numpy as np
from .active_search import ActiveSearch
from .curvature_map import ArcChecker, advance
from .depth_safety import clearance_escape, clearance_gap, reachable_prefix
from .v6_navigator import V6Navigator
from .waypoint_navigator import wrap


class V61Navigator(V6Navigator):
    def reset(self):
        super().reset()
        self.search = ActiveSearch(self.config)
        self._grid = None
        self._pose = None
        self._searching = False
        self._search_anchor = None
        self._search_area = 0.
        self._search_progress_time = None
        self._search_plan_time = -1e6
        self._recovery_until = -1.
        self._survey_net_angle = 0.
        self._survey_last_yaw = None
        self._startup_escape_start = None
        self._survey_coverage_count = 0
        self._survey_coverage_progress_time = None
        self._no_goal_start = None

    @property
    def safety(self):
        return self.config['navigation_safety']

    def frontier_goals(self, grid, pose, time_s):
        return self.search.goals(grid, pose, time_s)

    def progress_failure(self, pose, time_s, target):
        if self._searching or self.goal is None:
            return False
        return super().progress_failure(pose, time_s, target)

    def termination_check(self, pose, time_s):
        if self._searching or self.goal is None:
            return None  # Active search has its own bounded, translation/coverage clock.
        return super().termination_check(pose, time_s)

    def _escape(self, grid, pose):
        checker = ArcChecker(grid)
        options = []
        for v in (self.safety['escape_speed_m_s'], -self.safety['escape_speed_m_s']):
            for w in (0., -.22, .22):
                command = np.array([v, w])
                if clearance_escape(grid, pose, command, previous=self.last_command):
                    end = advance(pose, command, .8)
                    options.append((clearance_gap(checker, end), command))
        return max(options, key=lambda item: item[0])[1] if options else None

    def _startup(self, grid, pose, time_s):
        self.mode = 'initial_scan'
        if self.scan_start is None:
            self.scan_start = time_s
        if self._survey_last_yaw is not None:
            delta = wrap(pose[2]-self._survey_last_yaw)
            self._survey_net_angle += delta
            self.scan_travel += abs(delta)
        self._survey_last_yaw = pose[2]
        self.last_yaw = pose[2]
        self.covered[int(((pose[2]+math.pi) % (2*math.pi))/(2*math.pi)*12) % 12] = True
        count = int(self.covered.sum())
        if getattr(self,'_survey_coverage_progress_time',None) is None or count > getattr(self,'_survey_coverage_count',0):
            self._survey_coverage_count = count
            self._survey_coverage_progress_time = time_s
        full = abs(self._survey_net_angle) >= 2*math.pi-.10 and self.covered.sum() >= 11
        info = dict(stage='startup_survey', full_panorama_required=True,
            panorama_full_coverage=bool(full), survey_signed_travel_rad=self._survey_net_angle)
        if full:
            self.scan_complete = True
            self.scan_exit_reason = 'complete_startup_panorama'
            self.station_phase = 'travel'
            self.mode = 'explore'
            self.plan_start = None
            self.last_effective_motion_s = time_s
            self.idle_anchor = pose.copy()
            self.phase_anchor = pose.copy()
            self.phase_progress_time = time_s
            return None
        if time_s-self.scan_start >= 30.:
            return self.output([0., 0.], 'startup_survey_incomplete', info, failure='initial_scan_blocked')
        checker = ArcChecker(grid)
        if (self.safety.get('relocate_stalled_survey')
                and time_s-self._survey_coverage_progress_time >= self.safety['survey_coverage_stall_s']):
            from .rotation_clearance import RotationClearance
            if not RotationClearance(grid, checker).clear(pose[:2]):
                if self._startup_escape_start is None:
                    self._startup_escape_start = time_s
                command = self._escape(grid, pose)
                if command is not None and time_s-self._startup_escape_start < self.safety['startup_escape_budget_s']:
                    info['startup_coverage_stalled'] = True
                    return self.output(command, 'startup_clearance_escape', info)
        for sign in (self.scan_direction, -self.scan_direction):
            for speed in (.7, .4, .2):
                command = np.array([0., sign*speed])
                if reachable_prefix(checker, pose, self.last_command, command, .35):
                    self.scan_direction = sign
                    return self.output(command, 'initial_panorama', info)
        if self._startup_escape_start is None:
            self._startup_escape_start = time_s
        command = self._escape(grid, pose)
        if command is not None and time_s-self._startup_escape_start < self.safety['startup_escape_budget_s']:
            return self.output(command, 'startup_clearance_escape', info)
        # Report an obstructed survey rather than claiming that a partial view
        # was a full panorama. No unknown cells or obstacle cells are opened.
        failure = 'initial_scan_blocked' if time_s-self.scan_start >= 30. else None
        return self.output([0., 0.], 'startup_survey_obstructed', info, failure=failure)

    def _search_progress(self, grid, pose, time_s):
        params = self.config['active_exploration']
        area = float(grid.layers()[0].sum()*grid.resolution**2)
        if self._search_anchor is None:
            self._search_anchor = pose[:2].copy()
            self._search_area = area
            self._search_progress_time = time_s
        moved = np.linalg.norm(pose[:2]-self._search_anchor) >= params['progress_distance_m']
        observed = area-self._search_area >= params['new_area_m2']
        if moved or observed:
            self._search_anchor = pose[:2].copy()
            self._search_area = area
            self._search_progress_time = time_s
        return time_s-self._search_progress_time >= params['progress_timeout_s']

    def _search_replan(self, grid, pose, time_s):
        goals = self.search.goals(grid, pose, time_s)
        path, complete, info, selected = self.planner.plan(grid, pose, goals,
            require_goal_turn=False, budget_s=self.h['cruise_planner_budget_s'])
        self.plan_id += 1
        self.last_plan = self._search_plan_time = time_s
        self.plan_start = pose.copy()
        self.plan_info = {**info, 'active_search': self.search.last_info}
        self.path_se2 = path
        self.path = path[:, :2]
        self.plan_complete = complete
        self.goal = selected if complete else (path[-1].copy() if len(path) > 1 else None)
        self.parking = False
        self.station_reserved = False
        self.station_phase = 'travel'
        self.goal_role = 'search'
        self.navigation_phase = 'semantic_exploration'
        self.route_index = 0
        self.controller.reset()
        if self.goal is not None:
            self.station_heading = self.goal[2]

    def _search_step(self, grid, pose, time_s):
        self._searching = True
        self.mode = 'explore'
        info = dict(stage='active_search', target_required_for_motion=False,
            search_progress_timeout_s=self.config['active_exploration']['progress_timeout_s'],
            search_progress_elapsed_s=0. if self._search_progress_time is None else time_s-self._search_progress_time)
        if self._search_progress(grid, pose, time_s):
            return self.output([0., 0.], 'no_new_search_coverage_or_translation', info,
                failure='exploration_stalled')
        reached = self.goal is not None and np.linalg.norm(self.goal[:2]-pose[:2]) < .18
        if (self.goal is None or reached or self.mode != 'explore') and time_s-self._search_plan_time >= .8:
            self._search_replan(grid, pose, time_s)
        if self.goal is not None and len(self.path_se2) > 1:
            self.controller.last_command = self.last_command.copy()
            command, control = self.controller.command(grid, pose, self.path_se2, self.goal)
            self.controller_preview = self.controller.preview.copy()
            info.update(control, search_selection=self.search.last_info)
            if abs(command[0]) > .005:
                self.blocked_start = None
                return self.output(command, 'semantic_exploration_follow_route', info)
            if command.any():
                return self.output(command, 'semantic_exploration_align_route', info)
            if self.blocked_start is None:
                self.blocked_start = time_s
            if time_s-self.blocked_start > .6:
                self.search.failed.append((time_s, self.goal[:2].copy()))
                self.goal = None
        # Alternate looks are checked; rotation alone cannot refresh the
        # translation/coverage timeout indefinitely.
        escape = self._escape(grid, pose)
        if escape is not None:
            return self.output(escape, 'search_clearance_escape', info)
        phase = (time_s % self.config['active_exploration']['recovery_scan_s'])
        for sign in ((1., -1.) if phase < self.config['active_exploration']['recovery_scan_s']/2 else (-1., 1.)):
            command = np.array([0., sign*.45])
            if reachable_prefix(ArcChecker(grid), pose, self.last_command, command, .35):
                return self.output(command, 'search_scan_for_alternative_route', info)
        return self.output([0., 0.], 'search_wait_for_new_safe_observation', info)

    def no_station_result(self, grid, pose, target, time_s, info):
        self._recovery_until = time_s+4.
        self._search_plan_time = -1e6
        self.goal = None
        return self._search_step(grid, pose, time_s)

    def step(self, grid, geometry, target, time_s):
        self.time_s = time_s
        transform = geometry.map_from_base
        pose = np.r_[transform[:2, 3], math.atan2(transform[1, 0], transform[0, 0])]
        self._grid, self._pose = grid, pose
        if self.terminal or not geometry.tracked:
            return super().step(grid, geometry, target, time_s)
        if not self.scan_complete:
            result = self._startup(grid, pose, time_s)
            if result is not None:
                return result
        if not target.confirmed(time_s) or time_s < self._recovery_until:
            return self._search_step(grid, pose, time_s)
        was_searching = self._searching
        self._searching = False
        if was_searching:
            self.plan_start = None
            self.goal = None
            self.station_phase = 'travel'
            self.idle_anchor = pose.copy()
            self.last_effective_motion_s = time_s
        result = super().step(grid, geometry, target, time_s)
        if result.get('failure') == 'navigation_stalled' and not self.parking:
            self.exit_failure = None
            return self.no_station_result(grid, pose, target, time_s, {})
        return result

    def output(self, command, reason, info, *, failure=None, terminal=False):
        command = np.asarray(command, float).copy()
        info['safety_previous_command_vw'] = self.last_command.tolist()
        grid, pose = self._grid, self._pose
        if grid is not None and command.any():
            checker = ArcChecker(grid)
            escape = reason in ('startup_clearance_escape', 'search_clearance_escape')
            if escape:
                if not clearance_escape(grid, pose, command, previous=self.last_command):
                    command[:] = 0.
                    reason = 'clearance_escape_recheck_blocked'
                info['clearance_escape_preserves_hard_footprint'] = True
            else:
                gap = clearance_gap(checker, pose)
                maximum = self.config['execution']['linear_speed_m_s']*np.clip(gap/self.safety['cruise_clearance_m'], .15, 1.)
                if abs(command[0]) > maximum:
                    command *= maximum/abs(command[0])
                if self._searching and abs(command[0]) > .02 and len(self.path):
                    cross = np.linalg.norm(self.path-pose[:2], axis=1).min()
                    if cross < .10:
                        bias = .24*math.sin(2*math.pi*self.time_s/self.config['active_exploration']['scan_period_s'])
                        proposed = command.copy(); proposed[1] = np.clip(proposed[1]+bias, -.7, .7)
                        if reachable_prefix(checker, pose, self.last_command, proposed, self.safety['prediction_horizon_s']):
                            command = proposed
                            info['moving_observation_yaw_bias_rad_s'] = bias
                horizon = .35 if self.mode == 'initial_scan' or abs(command[0]) < 1e-8 else self.safety['prediction_horizon_s']
                accepted = None
                for factor in (1., .7, .4, .2):
                    proposed = command*factor
                    if reachable_prefix(checker, pose, self.last_command, proposed, horizon):
                        accepted = proposed
                        break
                if accepted is None:
                    command[:] = 0.
                    reason = 'live_depth_safety_brake'
                    self.goal = None
                else:
                    command = accepted
                info.update(body_clearance_m=gap, clearance_speed_limit_m_s=float(maximum),
                    checked_command_horizon_s=horizon, live_depth_and_braking_gate=True)
        info.update(active_semantic_search=self._searching,
            startup_full_panorama_required=True, startup_net_rotation_rad=self._survey_net_angle)
        return super().output(command, reason, info, failure=failure, terminal=terminal)
