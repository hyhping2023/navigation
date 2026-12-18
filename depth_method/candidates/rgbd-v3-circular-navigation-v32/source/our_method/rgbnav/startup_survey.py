"""Bounded startup survey with checked relocation and verified-target handover.

Only C1 known/free space certifies motion. A target can interrupt the survey
only after independent range confirmation and a complete checked approach
route. A partial survey is never reported as a completed panorama.
"""
import math
import time

import numpy as np

from .arc_planner import ArcPlanner, checked_arc_prefix
from .boundary_docking import target_view_goals
from .checked_connections import checked_inspection_connection
from .clearance_recovery import RecoveryChecker
from .curvature_map import ArcChecker, advance
from .motion_lease import leased_motion_safe
from .rotation_clearance import RotationClearance
from .startup_egress import StartupEgressChecker
from .startup_reverse import StartupReverse
from .startup_observation import StartupObservation
from .startup_brake import StartupBrake
from .trajectory_follower import TrajectoryFollower
from .waypoint_navigator import wrap


class StartupSurvey:
    def __init__(self, config):
        self.config = config
        self.settings = config.get('adaptive_startup', {})
        self.stage = 'survey'
        self.relocations = 0
        self.last_probe = -math.inf
        self.blocked_since = None
        self.path = np.empty((0, 3))
        self.follower = TrajectoryFollower(config)
        self.last_info = {}
        self.panorama_completed = False
        self.controlled_stops = 0
        self.egress = config.get('startup_egress', {})
        self.egress_anchor = None
        self.probe_steps = 0
        self.full_relocations = 0
        self.planned_rotation_complete = True
        self.egress_distance = 0.
        self.egress_last_xy = None
        self.odometry_anchor = None
        self.reverse = StartupReverse(config)
        self.observation = StartupObservation(config)
        self.certified_brake = StartupBrake(config)
        self.observation_plan_id = 0
        self.panorama_station = None
        self.panorama_resumptions = 0
        if self.egress.get('enabled'):
            self.stage = 'seek_viewpoint'

    def egress_checker(self, grid):
        if (self.egress.get('enabled') and self.egress_anchor is not None
                and (self.stage in ('seek_viewpoint', 'brake_for_relocation', 'relocate', 'scan_stop',
                                   *StartupReverse.stages, *StartupObservation.stages)
                    or self.egress.get('rotation_unknown_padding') and self.stage=='survey')):
            return StartupEgressChecker(grid, self.egress_anchor)
        return None

    @property
    def enabled(self):
        return bool(self.settings.get('enabled'))

    def diagnostics(self):
        return dict(enabled=self.enabled, stage=self.stage,
                    controlled_stops=self.controlled_stops,
                    relocations=self.relocations, panorama_completed=self.panorama_completed,
                    egress_anchor_xy=self.egress_anchor.tolist() if self.egress_anchor is not None else None,
                    observation_probe_steps=self.probe_steps,full_relocations=self.full_relocations,
                    egress_distance_m=self.egress_distance,
                    distance_budget_source=('receiver_discrete_command_model' if self.observation.settings.get('command_odometry_budget')
                        else 'C1_translation_displacements'),
                    bounded_reverse=self.reverse.diagnostics(),
                    active_observation=self.observation.diagnostics(),
                    panorama_resumptions=self.panorama_resumptions,
                    **self.last_info)

    def record_heading(self, nav, pose, t):
        if nav.scan_start is None:
            nav.scan_start = t
        if nav._survey_last_yaw is not None:
            delta = wrap(pose[2] - nav._survey_last_yaw)
            nav._survey_net_angle += delta
            nav.scan_travel += abs(delta)
            if (self.observation.enabled and (self.observation.ready_kind ==
                    'known_obstacle_circle_and_current_checked_prefix'
                    or self.observation.initial_rotation_safe is False
                    and self.observation.settings.get('time_aware_route'))):
                # Finer new-heading progress allows a slow checked survey, but
                # oscillation inside its existing span cannot refresh a stall.
                angle = nav._survey_net_angle
                if (angle < self.observation.panorama_angle_low - .02 or
                        angle > self.observation.panorama_angle_high + .02):
                    self.observation.panorama_angle_low = min(angle, self.observation.panorama_angle_low)
                    self.observation.panorama_angle_high = max(angle, self.observation.panorama_angle_high)
                    nav._survey_coverage_progress_time = t
        nav._survey_last_yaw = nav.last_yaw = pose[2]
        nav.covered[int(((pose[2] + math.pi) % (2 * math.pi)) / (2 * math.pi) * 12) % 12] = True
        count = int(nav.covered.sum())
        if nav._survey_coverage_progress_time is None or count > nav._survey_coverage_count:
            nav._survey_coverage_count = count
            nav._survey_coverage_progress_time = t

    def finish(self, nav, pose, t, reason, *, panorama=False):
        self.stage = 'complete'
        self.reverse.active = False
        self.reverse.offered_at = None
        self.observation.cancel()
        self.panorama_completed = panorama
        nav.scan_complete = True
        nav.scan_exit_reason = reason
        nav.practical_phase = nav.station_phase = 'travel'
        nav.mode = 'approach' if reason == 'verified_target_checked_startup_route' else 'explore'
        nav.last_effective_motion_s = nav.phase_progress_time = t
        nav.idle_anchor = nav.phase_anchor = pose.copy()
        if self.egress.get('enabled'):
            nav.path_se2=np.empty((0,3));nav.path=np.empty((0,2));nav.goal=None
            nav.controller_preview=np.empty((0,3));nav.goal_role='none'

    def target_ready(self, nav, target, t):
        center = getattr(target, 'center', None)
        visual = getattr(target, 'visual_last_seen', -math.inf)
        semantic = getattr(target, 'semantic_source_time', -math.inf)
        depth = getattr(target, 'last_target_depth', None)
        range_stamp = depth.get('source_time_s', -math.inf) if depth else semantic
        return bool(self.settings['allow_verified_target_exit'] and nav.precision_quality_good
                    and target.confirmed(t) and getattr(target, 'object_position_verified', False)
                    and center is not None and np.asarray(center).shape == (3,)
                    and np.isfinite(center).all() and 0. <= t - visual <= .6
                    and 0. <= t - semantic <= self.settings['target_evidence_age_s']
                    and 0. <= t - range_stamp <= self.settings['target_evidence_age_s'])

    def target_route(self, nav, grid, pose, target, t):
        """Commit only a complete forward approach route; never an arrival."""
        started = time.perf_counter()
        goals = target_view_goals(grid, pose, target.center, minimum_distance=.65,
                                  reserve_rotation=True, checker_factory=RecoveryChecker,
                                  minimum_travel=.2)
        if len(goals):
            remaining = np.linalg.norm(goals[:, :2] - target.center[:2], axis=1)
            goals = goals[remaining < np.linalg.norm(pose[:2] - target.center[:2]) - .05]
        route = checked_inspection_connection(grid, pose, goals, checker_factory=RecoveryChecker)
        if route is None and len(goals):
            route = nav.planner.plan(grid, pose, goals, require_goal_turn=True,
                                     budget_s=self.settings['route_probe_budget_s'],
                                     checker_factory=RecoveryChecker)
        if route is None:
            self.last_info['target_route_probe'] = 'no_complete_known_free_approach'
            return False
        path, complete, info, _ = route
        checker = RecoveryChecker(grid)
        if not complete or len(path) < 2 or checked_arc_prefix(checker, path)[1] is not None:
            self.last_info['target_route_probe'] = 'incomplete_or_blocked_approach'
            return False
        nav.path_se2 = path.copy()
        nav.path = path[:, :2].copy()
        nav.goal = path[-1].copy()
        nav.plan_start = pose.copy()
        nav.plan_complete = True
        nav.parking = False
        nav.using_target_view = True
        nav.goal_role = 'target_reobservation'
        nav.navigation_phase = 'cruise'
        nav.plan_id += 1
        nav.station_id += 1
        nav.practical_replans += 1
        nav.last_plan = nav.practical_plan_time = t
        nav.planning_wall_s = time.perf_counter() - started
        nav.planning_samples.append(nav.planning_wall_s)
        nav.follower.reset()
        nav.plan_info = dict(info, startup_verified_target_route=True,
                             complete=True, arrival_permission=False,
                             ordinary_margin_m=checker.margin,
                             planning_total_wall_s=nav.planning_wall_s)
        self.last_info['target_route_probe'] = 'complete_known_free_approach'
        return True

    def relocation_route(self, grid, pose):
        """20--35cm forward route ending at an ordinary-margin rotation site."""
        if self.egress.get('enabled') and self.egress_anchor is None:
            self.egress_anchor = np.asarray(pose[:2], float).copy()
        checker = self.egress_checker(grid) or RecoveryChecker(grid)
        self.planned_rotation_complete = True
        # Reserve stopping-position error at the endpoint, in addition to the
        # ordinary body margin. Neither the route nor the endpoint uses the
        # smaller emergency-clearance margin.
        endpoint = RecoveryChecker(grid)
        endpoint.margin += .02
        rotation = RotationClearance(grid, endpoint)
        rotation_clear=rotation.clear
        if self.egress.get('rotation_unknown_padding'):
            relaxed=StartupEgressChecker(grid,self.egress_anchor);relaxed.margin+=.02
            rotation_clear=relaxed.rotation_clear
            body=RecoveryChecker(grid);body.margin=0.
            rotation=RotationClearance(grid,body)
        candidates = []
        for angle in (0., -.35, .35, -.7, .7, -1.05, 1.05, -1.57, 1.57, math.pi):
            oriented = advance(pose, [0., angle], 1.)
            for distance in self.settings['relocation_distances_m']:
                end = advance(oriented, [distance, 0.], 1.)
                if not rotation_clear(end[:2]):
                    continue
                path = np.array([pose, oriented, end])
                if checked_arc_prefix(checker, path)[1] is not None:
                    continue
                candidates.append((distance + .12 * abs(angle), path))
        if candidates:
            return min(candidates, key=lambda item: item[0])[1]
        # A corner can prohibit turning before translating. Search nearby
        # rotation sites with forward arcs instead of insisting on a straight
        # escape after an in-place turn.
        cells = np.argwhere(rotation.known)
        xy = grid.xy(cells)
        distance = np.linalg.norm(xy - pose[:2], axis=1)
        nearby = np.flatnonzero((distance >= min(self.settings['relocation_distances_m']))
                                 & (distance <= max(self.settings['relocation_distances_m'])))
        heading = np.arctan2(xy[:, 1] - pose[1], xy[:, 0] - pose[0])
        angular = np.arctan2(np.sin(heading[nearby] - pose[2]), np.cos(heading[nearby] - pose[2]))
        order = nearby[np.argsort(distance[nearby] + .12 * abs(angular))]
        goals = []
        for index in order[:120]:
            if rotation_clear(xy[index]):
                goals.append([*xy[index], heading[index], 0.])
            if len(goals) >= 12:
                break
        if goals:
            path, complete, _, _ = ArcPlanner(self.config).plan(
                grid, pose, np.asarray(goals), require_goal_turn=False, precise=True,
                budget_s=self.settings['route_probe_budget_s'],
                checker_factory=lambda g: self.egress_checker(g) or RecoveryChecker(g),
                goal_admission=lambda q, goal: rotation_clear(q[:2]))
            if (complete and len(path)>1
                    and np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1).sum()<=.7
                    and rotation_clear(path[-1, :2])):
                return path
        return self.observation_probe(grid, pose, checker)

    def observation_probe(self, grid, pose, checker):
        """Acquire parallax before requiring proof of an unseen whole circle."""
        if (not self.egress.get('enabled') or self.probe_steps>=self.egress['maximum_probe_steps']
                or self.egress_distance>=self.egress['maximum_total_distance_m']):
            return None
        normal=(StartupEgressChecker(grid,self.egress_anchor)
            if self.egress.get('rotation_unknown_padding') else RecoveryChecker(grid));candidates=[]
        for distance in (.05,.10,.15):
            if distance+self.egress_distance>self.egress['maximum_total_distance_m']:continue
            for angle in (0.,-.15,.15,-.30,.30):
                end=advance(pose,[distance,angle],1.);path=np.array([pose,end])
                if checked_arc_prefix(checker,path)[1] is not None:continue
                turns=np.tile(end,(24,1));turns[:,2]=np.linspace(-math.pi,math.pi,24,endpoint=False)
                coverage=float(normal.batch_poses(turns,require_known=True).mean())
                score=(2*coverage+distance-.05*abs(angle)
                    if self.egress.get('rotation_unknown_padding') else coverage+2*distance-.2*abs(angle))
                candidates.append((score,path))
        if not candidates:return None
        self.planned_rotation_complete=False
        return max(candidates,key=lambda q:q[0])[1]

    def begin_relocation(self, t, reason):
        self.stage = 'brake_for_relocation'
        self.blocked_since = None
        self.last_probe = -math.inf
        self.last_info['relocation_trigger'] = reason
        self.last_info['relocation_requested_s'] = t

    def controlled_stop(self, t):
        self.controlled_stops += 1
        self.reverse.active = False
        self.reverse.offered_at = None
        self.observation.cancel()
        self.stage = 'scan_stop'
        self.scan_stop_started = t
        self.last_info['startup_scan_stop_s'] = t

    def step(self, nav, grid, pose, target, t):
        nav.mode = 'initial_scan'
        if not self.reverse.enabled or nav.precision_quality_good:
            self.reverse.record_forward(pose, nav.safety_velocity)
        elif not self.reverse.active:
            self.reverse.trail = []
        if self.egress.get('enabled') and self.egress_anchor is None:
            self.egress_anchor = pose[:2].copy()
        if self.egress.get('enabled'):
            if self.observation.settings.get('command_odometry_budget'):
                current=np.array([nav.commanded_distance_m,nav.commanded_reverse_m])
                if self.odometry_anchor is None:self.odometry_anchor=current.copy()
                self.egress_distance,self.observation.reverse_distance=(current-self.odometry_anchor).tolist()
            elif self.egress_last_xy is not None and (self.stage in ('relocate', *StartupReverse.stages)
                    or self.stage == 'observation_move' and self.observation.kind == 'translation'
                                                   or abs(nav.safety_velocity[0])>.005):
                self.egress_distance+=float(np.linalg.norm(pose[:2]-self.egress_last_xy))
            self.egress_last_xy=pose[:2].copy()
            if self.egress_distance>self.egress['maximum_total_distance_m']:
                return nav.output([0.,0.],'startup_egress_distance_exhausted',{},failure='initial_scan_blocked')
        if self.stage in ('survey', 'brake_for_target'):
            self.record_heading(nav, pose, t)
        if nav.scan_start is None:
            nav.scan_start = t
        if t - nav.scan_start >= self.settings['maximum_startup_s']:
            return nav.output([0., 0.], 'startup_survey_incomplete', {}, failure='initial_scan_blocked')
        stopped = np.max(abs(nav.safety_velocity)) <= .005
        checker = RecoveryChecker(grid)
        info = dict(stage='startup_survey', full_panorama_required=True,
                    panorama_full_coverage=False, survey_signed_travel_rad=nav._survey_net_angle)

        if self.stage in StartupReverse.stages:
            return self.reverse_step(nav, grid, pose, t, info)
        if self.stage in StartupObservation.stages:
            return self.observation_step(nav, grid, pose, t, info)

        if self.stage == 'seek_viewpoint':
            rotation_clear=(StartupEgressChecker(grid,self.egress_anchor).rotation_clear(pose[:2])
                if self.egress.get('rotation_unknown_padding') else RotationClearance(grid,checker).clear(pose[:2]))
            if self.observation.enabled and self.observation.initial_rotation_safe is None:
                self.observation.initial_rotation_safe = bool(rotation_clear)
            if rotation_clear:
                self.stage = 'survey'
                self.record_heading(nav, pose, t)
            else:
                if self.observation.enabled and self.observation.initial_rotation_safe is False:
                    self.observation.activate(pose, t)
                    self.stage = self.observation.stage
                    return self.observation_step(nav, grid, pose, t, info)
                self.begin_relocation(t, 'seek_full_rotation_site_before_survey')

        if self.stage == 'scan_stop':
            normal = ArcChecker(grid)
            if stopped and leased_motion_safe(normal, pose, nav.safety_velocity, [0., 0.]):
                self.stage = 'seek_viewpoint' if self.egress.get('enabled') else 'survey'
                return nav.output([0., 0.], 'startup_scan_stop_rechecked_at_ordinary_margin', info)
            if stopped and t - self.scan_stop_started >= self.settings['blocked_wait_s']:
                self.begin_relocation(t, 'ordinary_margin_still_blocked_after_scan_stop')
            else:
                # The pre-existing 5cm controlled-stop certificate is only
                # used for braking in place. Relocation keeps ordinary margin
                # and full known-space checks, even if that means stopping.
                return nav.output([0., 0.], 'startup_wait_for_stopped_scan',
                    dict(info, recovery_hard_margin_m=nav.practical['scan_stop_margin_m']))

        if self.stage in ('survey', 'brake_for_target'):
            full = abs(nav._survey_net_angle) >= 2 * math.pi - .10 and nav.covered.sum() >= 11
            if full:
                if self.egress.get('rotation_unknown_padding') and not checker.batch_poses([pose],require_known=True).all():
                    return nav.output([0.,0.],'startup_panorama_wait_for_navigation_clearance',info)
                self.finish(nav, pose, t, 'complete_startup_panorama', panorama=True)
                return None
            ready = self.target_ready(nav, target, t)
            if ready and t - self.last_probe >= self.settings['route_probe_interval_s']:
                if not stopped:
                    self.stage = 'brake_for_target'
                    return nav.output([0., 0.], 'brake_before_startup_target_route', info)
                self.last_probe = t
                if self.target_route(nav, grid, pose, target, t):
                    self.finish(nav, pose, t, 'verified_target_checked_startup_route')
                    return nav.output([0., 0.], 'verified_target_checked_startup_route',
                                      dict(info, full_panorama_required=False))
            self.stage = 'survey'
            if t - nav._survey_coverage_progress_time >= self.settings['coverage_stall_s']:
                self.begin_relocation(t, 'no_new_heading_coverage')
            else:
                # Preserve the original startup observation rule: its small
                # padded unknown allowance acquires the initial C1 views.
                # Translating to a new station still requires fully known space.
                survey_checker = self.egress_checker(grid) or ArcChecker(grid)
                for sign in (nav.scan_direction, -nav.scan_direction):
                    if self.observation.settings.get('joint_escape_search') and sign != nav.scan_direction:
                        break  # Blocked progress triggers a stopped map replan, not oscillation.
                    speeds = ((.7, .4, .2, .1, .06) if self.observation.enabled and
                        (self.observation.ready_kind == 'known_obstacle_circle_and_current_checked_prefix'
                         or self.observation.initial_rotation_safe is False
                         and self.observation.settings.get('time_aware_route'))
                        else (.7, .4, .2))
                    if self.observation.initial_rotation_safe is False:
                        requested=self.observation.settings.get('panorama_speed_rad_s',.7)
                        speeds=tuple(sorted(set((requested,*speeds)),reverse=True))
                    for speed in speeds:
                        command = np.array([0., sign * speed])
                        if leased_motion_safe(survey_checker, pose, nav.safety_velocity, command):
                            nav.scan_direction = sign
                            return nav.output(command, 'initial_panorama', info)
                self.begin_relocation(t, 'no_safe_rotational_prefix')

        if self.stage == 'brake_for_relocation':
            if self.observation.enabled and self.observation.initial_rotation_safe is False:
                self.observation.activate(pose, t, force_translation=True)
                self.stage = self.observation.stage
                return self.observation_step(nav, grid, pose, t, info)
            if not stopped:
                return nav.output([0., 0.], 'brake_before_startup_relocation', info)
            if ((not self.egress.get('enabled') and self.relocations>=self.settings['maximum_relocations'])
                    or (self.egress.get('enabled') and self.full_relocations>=self.settings['maximum_relocations'])):
                return nav.output([0., 0.], 'startup_relocation_exhausted', info,
                                  failure='initial_scan_blocked')
            if t - self.last_probe >= self.settings['route_probe_interval_s']:
                self.last_probe = t
                path = self.relocation_route(grid, pose)
                if path is not None:
                    self.path = path
                    if self.egress.get('enabled'):
                        nav.path_se2=path.copy();nav.path=path[:,:2].copy()
                        nav.plan_id+=1;nav.plan_start=pose.copy();nav.goal_role='startup_viewpoint'
                        nav.plan_info=dict(planner='bounded_startup_viewpoint',
                            startup_unknown_padding=True,arrival_permission=False,
                            endpoint_full_rotation=self.planned_rotation_complete)
                    self.follower.reset()
                    self.relocations += 1
                    if self.planned_rotation_complete:self.full_relocations+=1
                    else:self.probe_steps+=1
                    self.relocation_started = t
                    self.stage = 'relocate'
                    route_checker=self.egress_checker(grid) or checker
                    self.last_info.update(relocation_path=path.tolist(),
                                          relocation_margin_m=route_checker.margin,
                                          relocation_endpoint_full_rotation=self.planned_rotation_complete)
                elif nav.precision_quality_good and self.reverse.begin(self.egress_checker(grid) or checker, pose, t,
                        self.egress.get('maximum_total_distance_m', 0.) - self.egress_distance):
                    self.stage = 'reverse_brake'
                    nav.path_se2 = self.reverse.path.copy()
                    nav.path = self.reverse.path[:, :2].copy()
                    nav.plan_id += 1
                    nav.plan_start = pose.copy()
                    nav.goal_role = 'startup_reverse_reobservation'
                    nav.plan_info = dict(planner='bounded_startup_reverse',
                        executed_approach_required=True, arrival_permission=False,
                        endpoint_full_rotation=False)
                    return self.reverse_step(nav, grid, pose, t, info)
                elif self.blocked_since is None:
                    self.blocked_since = t
            if self.stage == 'brake_for_relocation':
                failed = (self.blocked_since is not None
                          and t - self.blocked_since >= self.settings['blocked_wait_s'])
                return nav.output([0., 0.], 'no_checked_startup_relocation', info,
                                  failure='initial_scan_blocked' if failed else None)

        if self.stage == 'relocate':
            checker = self.egress_checker(grid) or checker
            if t - self.relocation_started >= self.settings['relocation_timeout_s']:
                self.begin_relocation(t, 'relocation_motion_timeout')
                return nav.output([0., 0.], 'startup_relocation_timeout_brake', info)
            command, control = self.follower.command(pose, self.path, nav.safety_velocity)
            if self.egress.get('enabled'):nav.controller_preview=self.follower.preview.copy()
            speed_limit=min(self.settings['relocation_speed_m_s'],
                self.egress.get('maximum_speed_m_s', math.inf))
            if command[0] > speed_limit:
                # Slow both twist components together to preserve the
                # certified arc curvature, including its steering feedforward.
                command *= speed_limit / command[0]
            if self.follower.cursor >= len(self.path) - 1:
                if not stopped:
                    return nav.output([0., 0.], 'startup_relocation_settle', info)
                if not self.planned_rotation_complete:
                    self.stage='seek_viewpoint'
                    return nav.output([0.,0.],'startup_probe_viewpoint_reached',info)
                rotation_clear=(StartupEgressChecker(grid,self.egress_anchor).rotation_clear(pose[:2])
                    if self.egress.get('rotation_unknown_padding') else RotationClearance(grid,RecoveryChecker(grid)).clear(pose[:2]))
                if not rotation_clear:
                    self.begin_relocation(t, 'relocated_rotation_space_changed')
                    return nav.output([0., 0.], 'startup_rotation_space_recheck', info)
                # New observation station starts a new coverage certificate.
                # Turns made while relocating cannot count as its panorama.
                nav.covered[:] = False
                nav._survey_net_angle = 0.
                nav._survey_last_yaw = None
                nav._survey_coverage_count = 0
                nav._survey_coverage_progress_time = t
                self.stage = 'survey'
                self.last_info['survey_restarted_at_new_station_s'] = t
                return nav.output([0., 0.], 'startup_survey_relocated', info)
            if (control['reason'] in ('trajectory_tracking_deviation', 'nonforward_trajectory_rejected')
                    or checked_arc_prefix(checker, self.path[self.follower.cursor:])[1] is not None
                    or not leased_motion_safe(checker, pose, nav.safety_velocity, command)):
                self.begin_relocation(t, 'relocation_route_or_braking_changed')
                return nav.output([0., 0.], 'startup_relocation_route_changed_brake', info)
            return nav.output(command, 'startup_relocation_follow_route', dict(info, **control))
        raise RuntimeError('Unknown startup survey stage: ' + self.stage)

    def reverse_step(self, nav, grid, pose, t, info):
        checker = self.egress_checker(grid) or RecoveryChecker(grid)
        self.stage, command, reason = self.reverse.step(self.stage, checker, pose,
            nav.safety_velocity, t, self.egress['maximum_total_distance_m'] - self.egress_distance,
            scan_time=getattr(nav, 'startup_scan_time', -math.inf), scan_valid=nav.precision_quality_good)
        nav.controller_preview = self.reverse.path.copy()
        if self.stage == 'seek_viewpoint':
            self.blocked_since = None
            self.last_probe = -math.inf
            nav.path_se2 = np.empty((0, 3))
            nav.path = np.empty((0, 2))
            nav.controller_preview = np.empty((0, 3))
            nav.goal_role = 'none'
            nav.covered[:] = False
            nav._survey_net_angle = 0.
            nav._survey_last_yaw = None
            nav._survey_coverage_count = 0
            nav._survey_coverage_progress_time = t
        return nav.output(command, reason, info)

    def reverse_permitted(self, checker, pose, previous, command, t, reason):
        if (self.observation.enabled and self.stage in ('observation_move','observation_route')
                and reason in ('startup_observation_reverse','startup_escape_route')):
            return self.observation.permits(checker, pose, previous, command, t,
                self.egress['maximum_total_distance_m'] - self.egress_distance)
        return bool(self.stage == 'reverse_retreat' and reason == 'startup_reverse_reobserve_drive'
                    and self.reverse.permits(checker, pose, previous, command, t,
                        self.egress['maximum_total_distance_m'] - self.egress_distance))

    def observation_step(self, nav, grid, pose, t, info):
        checker = self.egress_checker(grid) or RecoveryChecker(grid)
        command, reason = self.observation.step(checker, pose, nav.safety_velocity, t,
            getattr(nav, 'startup_scan_time', -math.inf), nav.precision_quality_good,
            self.egress['maximum_total_distance_m'] - self.egress_distance,
            self.settings['maximum_startup_s']-(t-nav.scan_start))
        self.stage = self.observation.stage
        if self.observation.action_id != self.observation_plan_id:
            self.observation_plan_id = self.observation.action_id
            nav.plan_id += 1
            nav.plan_start = pose.copy()
            nav.path_se2 = self.observation.path.copy()
            nav.path = nav.path_se2[:, :2].copy()
            nav.controller_preview = nav.path_se2.copy()
            nav.goal_role = 'startup_active_observation'
            nav.plan_info = dict(planner='current_map_bidirectional_startup_observation',
                arrival_permission=False, information_predictions_are_not_free_space=True,
                direction_selected_jointly=True)
        if self.observation.ready:
            self.admit_panorama(nav,pose,t)
            nav.path_se2 = np.empty((0, 3)); nav.path = np.empty((0, 2))
            nav.controller_preview = np.empty((0, 3)); nav.goal_role = 'none'
            self.stage = 'survey'
        return nav.output(command, reason, info,
            failure='initial_scan_blocked' if self.observation.failed else None)

    def admit_panorama(self,nav,pose,t):
        """Keep observed coverage only across a stopped, untranslated resume."""
        station=self.panorama_station
        distance=getattr(nav,'commanded_distance_m',math.nan)
        resume=bool(self.observation.settings.get('preserve_station_panorama') and station is not None
            and abs(distance-station['distance_m'])<1e-7
            and np.linalg.norm(pose[:2]-station['xy'])<=.02
            and self.observation.turn_actions==station['peek_actions'])
        if resume:
            # Include the physically observed braking tail. No relocation or
            # recovery peek can be credited toward this station's panorama.
            self.record_heading(nav,pose,t)
            self.panorama_resumptions+=1
        else:
            self.observation.panorama_angle_low=self.observation.panorama_angle_high=0.
            nav.covered[:]=False
            nav._survey_net_angle=0.
            nav._survey_last_yaw=None
            nav._survey_coverage_count=0
            nav._survey_coverage_progress_time=t
            self.panorama_station=dict(xy=pose[:2].copy(),distance_m=distance,
                                       peek_actions=self.observation.turn_actions)
        return resume
