"""Persistent object-axis docking with laser-checked, nearest safe stations.

The first semantic facade supplies a provisional axis, not an arrival proof.
Reference trajectories and simulator object transforms never enter this module.
"""
import math
import time
import numpy as np
from .v71_navigator import V71Navigator
from .curvature_map import ArcChecker, advance
from .depth_safety import reachable_prefix
from .clearance_recovery import RecoveryChecker as KnownSpaceChecker
from .arc_planner import checked_arc_prefix
from .object_front import front_errors
from .waypoint_navigator import wrap
from .laser_front import laser_pose_quality, confirm_laser_front


def copy_front(front):
    return {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in front.items()}


class AxisTarget:
    """Use the stable axis for planning, original fresh geometry for verification."""
    def __init__(self, target, front):
        self.target, self.front = target, front

    def __getattr__(self, name):
        return getattr(self.target, name)

    def confirmed(self, stamp):
        return self.front is not None or self.target.confirmed(stamp)

    def front_pose(self, stamp, *, provisional=False):
        return copy_front(self.front) if provisional else self.target.front_pose(stamp)


class V72Navigator(V71Navigator):
    @property
    def docking(self):
        return self.config['axis_docking']

    @property
    def preferred_parking_distance(self):
        return self.docking_standoff if self.docking_standoff is not None else super().preferred_parking_distance

    @property
    def safety_velocity(self):
        return self.actuator_velocity if self.actuator_time is not None else self.last_command

    def update_actuator_velocity(self, time_s):
        acceleration = np.array([self.config['execution']['linear_acceleration_m_s2'],
            self.config['execution']['angular_acceleration_rad_s2']])
        if self.actuator_time is None:
            self.actuator_velocity = self.last_command.copy()
        else:
            dt = max(0., time_s-self.actuator_time)
            self.actuator_velocity += np.clip(self.last_command-self.actuator_velocity,
                -acceleration*dt, acceleration*dt)
        self.actuator_time = time_s

    def command_checker(self, grid):
        # Ordinary margin, and every padded swept cell must be observed free.
        checker = KnownSpaceChecker(grid) if self.region_captured else ArcChecker(grid)
        if self.region_captured and self.precision_quality_good:
            checker.margin = self.docking.get('precision_clearance_m', .025)
        return checker

    def reset(self):
        super().reset()
        self.axis_anchor = None
        self.axis_first_seen = None
        self.axis_last_update = None
        self.axis_revisions = 0
        self.axis_upgrades = 0
        self.axis_contradictions = []
        self.docking_station = None
        self.docking_standoff = None
        self.station_invalid_since = None
        self.station_selection_count = 0
        self.station_blocked_since = None
        self.planning_trigger = 'initial'
        self._raw_target = None
        self.region_captured = False
        self.capture_creep_done = False
        self.capture_creep_started = None
        self.route_brake_until = None
        self.actuator_velocity = np.zeros(2)
        self.actuator_time = None
        self.live_alignment_prefix_used = False
        self.alignment_wait_since = None
        self.alignment_nudge_used = False
        self.alignment_nudge_until = None
        self.precision_quality_good = False
        self.parking_geometry_anchor = None
        self.laser_front = None
        self.laser_confirmation_times = set()

    def update_axis(self, target, time_s):
        front = target.front_pose(time_s, provisional=True)
        if front is None:
            return
        stamp = float(front['last_seen_s'])
        if stamp == self.axis_last_update:
            return
        self.axis_last_update = stamp
        if self.axis_anchor is None:
            self.axis_anchor = copy_front(front)
            self.axis_first_seen = time_s
            self.planning_trigger = 'first_semantic_depth_axis'
            return
        if self.station_phase in ('settle', 'align', 'observe'):
            return
        # Partial views must not slide the center along a tall fridge door.
        full_center = front.get('center_complete') or front.get('center_source') == 'verified_full_extent_with_current_partial_plane'
        if not front.get('geometry_ready') or not full_center:
            return
        if not self.axis_anchor.get('geometry_ready'):
            # The first estimate is provisional. Do not freeze its depth bias
            # merely because the verified correction is smaller than 12cm.
            self.axis_anchor = copy_front(front)
            self.axis_upgrades += 1
            self.docking_station = None
            self.goal = self.plan_start = None
            self.planning_trigger = 'provisional_axis_upgraded_from_multiview'
            return
        delta = np.linalg.norm(front['center_xy']-self.axis_anchor['center_xy'])
        angle = abs(wrap(front['heading_rad']-self.axis_anchor['heading_rad']))
        if delta < self.docking['axis_reanchor_distance_m'] and angle < self.docking['axis_reanchor_angle_rad']:
            self.axis_contradictions = []
            return
        self.axis_contradictions.append(copy_front(front))
        self.axis_contradictions = self.axis_contradictions[-3:]
        if len(self.axis_contradictions) < 2:
            return
        previous = self.axis_contradictions[-2]
        if (np.linalg.norm(previous['center_xy']-front['center_xy']) > .06
                or abs(wrap(previous['heading_rad']-front['heading_rad'])) > .08):
            return
        self.axis_anchor = copy_front(front)
        self.axis_revisions += 1
        self.axis_contradictions = []
        self.docking_station = None
        self.goal = self.plan_start = None
        self.planning_trigger = 'confirmed_material_axis_correction'

    def parking_turn_clear(self, grid, pose, heading, *, reserve=True):
        checker = ArcChecker(grid)
        # Reserve the possible XY stopping error as well as the old turn margin.
        margin = checker.margin
        if not reserve and self.region_captured and self.precision_quality_good:
            margin = self.docking.get('precision_clearance_m', .025)
        if reserve:
            margin += self.h['parking_reserve_m']+max(.03, self.forward['parking_position_tolerance_m'])
        angle = wrap(heading-pose[2])
        wiggle = self.config['waypoints']['recheck_heading_reserve_rad']
        lo, hi = min(-wiggle, angle-wiggle), max(wiggle, angle+wiggle)
        poses = np.tile(np.asarray(pose, float), (max(2, int(math.ceil((hi-lo)/.03))+1), 1))
        poses[:, 2] += np.linspace(lo, hi, len(poses))
        return bool(checker.batch_poses(poses, margin=margin, require_known=True).all())

    def station_intent_clear(self, grid, pose):
        # A future station is an intent, not permission to drive into unseen
        # space. Full known-space/turn checks are mandatory for a complete plan
        # and every executed prefix; approaching reveals the remaining cells.
        checker = ArcChecker(grid)
        margin = checker.margin+self.h['parking_reserve_m']+max(.03, self.forward['parking_position_tolerance_m'])
        poses = np.tile(np.asarray(pose, float), (7, 1))
        poses[:, 2] += np.linspace(-self.config['waypoints']['recheck_heading_reserve_rad'],
            self.config['waypoints']['recheck_heading_reserve_rad'], len(poses))
        return bool(checker.batch_poses(poses, margin=margin).all())

    def direct_axis_route(self, grid, pose, goals):
        """Cheap checked connection; obstacles fall back to curved graph search."""
        if len(goals) != 1:
            return None
        started = time.perf_counter()
        goal = goals[0, :3]
        delta = goal[:2]-pose[:2]
        distance = float(np.linalg.norm(delta))
        if distance < .025:
            return None
        heading = math.atan2(delta[1], delta[0])
        checker = ArcChecker(grid)
        if not checker.motion(pose, [0., wrap(heading-pose[2])], 1.):
            return None
        points = pose[:2]+np.linspace(0., 1., max(2, int(math.ceil(distance/.025))+1))[:, None]*delta
        poses = np.column_stack((points, np.full(len(points), heading)))
        # Do not greedily approach the near side of a known blocking wall.
        for q in poses:
            cells = checker.cells_under_body(q[:2], q[2], checker.margin)
            if cells is None or checker.occupied[tuple(cells.T)].any():
                return None
        valid = checker.batch_poses(poses)
        index = int(np.flatnonzero(~valid)[0])-1 if not valid.all() else len(poses)-1
        if index < 1 or np.linalg.norm(poses[index, :2]-pose[:2]) < .08:
            return None
        complete = index == len(poses)-1 and self.parking_turn_clear(grid, poses[index], goal[2])
        if index == len(poses)-1 and not complete:
            # A station that cannot execute its final turn needs a different
            # arrival direction from the curved planner, not a terminal rush.
            return None
        prefix = np.vstack((pose, poses[0], poses[index]))
        prefix, rejected = checked_arc_prefix(checker, prefix)
        if rejected is not None:
            return None
        return prefix, complete, dict(planner='checked_direct_axis_connection', complete=complete,
            path_poses=len(prefix), expanded_states=0, wall_s=time.perf_counter()-started,
            effective_margin_m=checker.margin, full_sweep_checked=True,
            canonical_edge_revalidation=True, canonical_sweep_rejection_edge=None,
            goal_candidates=1, precision_search=complete, forward_only_primitives=True,
            reason='known_free_axis_route' if complete else 'known_free_axis_visibility_prefix'), goal.copy() if complete else None

    def candidate_goals(self, grid, pose, target, t):
        front = target.front_pose(t, provisional=True)
        if front is None:
            return super().candidate_goals(grid, pose, target, t)
        checker = ArcChecker(grid)
        if self.docking_station is not None:
            q = self.docking_station
            if self.station_intent_clear(grid, q[:3]):
                self.station_invalid_since = None
                return q[None, :].copy(), np.linalg.norm(q[:2]-pose[:2]) <= self.h['fine_planning_distance_m']
            if self.station_invalid_since is None:
                self.station_invalid_since = t
            # A transient scan brakes motion but cannot select another station.
            if t-self.station_invalid_since < self.docking['station_invalid_hold_s']:
                return np.empty((0, 4)), True
            self.docking_station = None
            self.planning_trigger = 'persistent_station_obstruction'
        c, n = front['center_xy'], front['normal_xy']
        yaw = math.atan2(-n[1], -n[0])
        rejected = dict(footprint=0, final_turn=0)
        # Closest feasible axis point wins; never substitute a lateral point
        # and call it a successful centered docking pose.
        for distance in self.docking['standoffs_m']:
            xy = c+distance*n
            if not checker.pose(xy, yaw)[0]:
                rejected['footprint'] += 1
                continue
            if not self.station_intent_clear(grid, [*xy, yaw]):
                rejected['final_turn'] += 1
                continue
            self.docking_station = np.array([*xy, yaw, 0.])
            self.docking_standoff = float(distance)
            self.station_selection_count += 1
            self.candidate_rejections = rejected
            self.front_plan_kind = 'persistent_nearest_safe_front_axis'
            return self.docking_station[None, :].copy(), np.linalg.norm(xy-pose[:2]) <= self.h['fine_planning_distance_m']
        self.candidate_rejections = rejected
        return np.empty((0, 4)), True

    def replan(self, grid, pose, target, time_s, *, docking=False):
        if self.axis_anchor is None:
            return super().replan(grid, pose, target, time_s, docking=docking)
        started = time.perf_counter()
        goals, near = self.candidate_goals(grid, pose, target, time_s)
        budget = self.h['fine_planner_budget_s'] if near else self.h['cruise_planner_budget_s']
        direct = self.direct_axis_route(grid, pose, goals)
        inspection=bool(self.config.get('inspection_observation',{}).get('enabled')
            and (getattr(self,'view_goals_override',None) is not None or getattr(self,'primary_inspection_only',False)))
        if direct is not None:
            path, complete, info, selected = direct
        else:
            path, complete, info, selected = self.planner.plan(grid, pose, goals,
                require_goal_turn=False, budget_s=budget, precise=near or inspection,
                retain_goal_rotation=bool(self.config.get('continuous_docking',{}).get('checked_inspection_turn')
                    and (getattr(self,'view_goals_override',None) is not None or getattr(self,'primary_inspection_only',False))),
                goal_turn_validator=(lambda q, yaw: self.parking_turn_clear(grid, q, yaw)))
        self.plan_id += 1
        self.last_plan = time_s
        self.plan_start = pose.copy()
        self.goal = None
        self.path_se2 = np.empty((0, 3))
        self.parking = False
        if len(path) > 1 or (complete and near and len(path)):
            lengths = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1))]
            if complete and near:
                self.path_se2 = path
                self.goal = selected.copy()
                self.parking = True
            else:
                index = max(1, int(np.searchsorted(lengths, self.h['transit_horizon_m'], side='right')-1))
                self.path_se2 = path[:index+1]
                self.goal = path[index].copy()
            self.goal[2] = self.path_se2[-1, 2]
        self.path = self.path_se2[:, :2]
        if self.goal is not None:
            self.station_blocked_since = None
        self.plan_complete = bool(complete)
        self.mode = 'approach'
        self.navigation_phase = 'fine_position' if self.parking else 'cruise'
        self.station_phase = 'travel'
        self.station_reserved = self.parking
        self.station_radius = None
        self.station_id += int(self.goal is not None)
        self.station_checks = []
        self.arrival_stamps.clear()
        self.goal_role = 'transit'
        self.station_heading = self.axis_anchor['heading_rad']
        self.goal_center = self.goal_front_center = np.r_[self.axis_anchor['center_xy'], target.center[2]]
        self.parking_anchor = self.goal.copy() if self.parking else None
        self.parking_front = copy_front(self.axis_anchor) if self.parking else None
        self.parking_verify_started = None
        self.position_reverse = None
        self.route_index = 0
        self.controller.reset()
        self.planning_wall_s = time.perf_counter()-started
        self.plan_info = dict(info, planner_budget_s=budget, planning_total_wall_s=self.planning_wall_s,
            navigation_phase=self.navigation_phase, station_rotation_reserved=self.parking,
            station_id=self.station_id, candidate_rejections=getattr(self, 'candidate_rejections', {}),
            planning_trigger=self.planning_trigger, fixed_docking_station=self.docking_station.tolist() if self.docking_station is not None else None)
        self.planning_trigger = 'safe_route_prefix_completed_or_blocked'
        if hasattr(self,'record_region_plan'):
            self.record_region_plan(selected,complete)

    def no_station_result(self, grid, pose, target, time_s, info):
        if self.axis_anchor is None:
            return super().no_station_result(grid, pose, target, time_s, info)
        # A known object is not a reason to restart semantic exploration.
        if self.station_blocked_since is None:
            self.station_blocked_since = time_s
        heading = math.atan2(self.axis_anchor['center_xy'][1]-pose[1], self.axis_anchor['center_xy'][0]-pose[0])
        if self.parking_turn_clear(grid, pose, heading, reserve=False) and abs(wrap(heading-pose[2])) > .06:
            return self.output([0., self.controller.turn_speed(wrap(heading-pose[2]))], 'known_target_face_for_route', info)
        if time_s-self.station_blocked_since >= self.docking['blocked_route_timeout_s']:
            if self._begin_clearance_recovery(grid, pose):
                return self._clearance_recovery_step(grid, pose, info)
            return self.output([0., 0.], 'known_target_no_safe_docking_route', info, failure='docking_route_blocked')
        return self.output([0., 0.], 'known_target_route_recheck', info)

    def verification_front(self, target, time_s):
        raw = self._raw_target or target
        if (self.laser_front is not None and self.laser_front.get('ready')
                and time_s-self.laser_front['range_sensor_time_s'] <= .15):
            return self.laser_front
        return raw.front_pose(time_s)

    def final_position_ready(self, target, pose, time_s, distance):
        front = self.verification_front(target, time_s)
        if front is None or self.docking_standoff is None:
            return False
        error = front_errors(front, pose, self.docking_standoff)
        return bool(error['standoff_m'] > 0.
            and abs(error['lateral_m']) <= self.alignment['lateral_tolerance_m']
            and abs(error['distance_error_m']) <= self.alignment['distance_tolerance_m'])

    def arrival_ready(self, target, pose, time_s, distance, bearing):
        if self._raw_target is None or not self._raw_target.confirmed(time_s):
            return False
        front = self.verification_front(target, time_s)
        if front is None or not self.final_position_ready(target, pose, time_s, distance):
            return False
        times = self.laser_confirmation_times if front is self.laser_front else front['observation_times_s']
        checks = [t for t, n in self.station_checks if n and t >= self.observe_started
            and any(abs(t-stamp)<1e-8 for stamp in times)]
        errors = front_errors(front, pose, self.docking_standoff)
        return bool(len(set(checks)) >= 2 and time_s-front['last_seen_s'] < .6
            and abs(errors['heading_error_rad']) <= self.alignment['heading_tolerance_rad']
            and abs(errors['center_bearing_error_rad']) < .07)

    def try_position_capture(self, grid, pose, target, time_s):
        """Latch an already-valid goal region instead of chasing its exact XY.

        Capture certifies braking and a next known-free turn prefix at the
        predicted stopped pose. It claims no static reserved rotation disk.
        """
        if (not self.scan_complete or self.region_captured or self.clearance_recovery.active
                or self.station_phase in ('settle', 'align', 'observe')
                or self.docking_standoff is None or not target.confirmed(time_s)):
            return False
        front = target.front_pose(time_s, provisional=True)
        if front is None or not front.get('geometry_ready'):
            return False
        stopped = pose.copy()
        velocity = self.safety_velocity.copy()
        deceleration = np.array([self.config['execution']['linear_acceleration_m_s2'],
            self.config['execution']['angular_acceleration_rad_s2']])
        for _ in range(80):
            following = np.sign(velocity)*np.maximum(0., abs(velocity)-deceleration*.05)
            stopped = advance(stopped, (velocity+following)*.5, .05)
            velocity = following
            if not velocity.any():
                break
        errors = front_errors(front, stopped, self.docking_standoff)
        if (abs(errors['lateral_m']) > self.alignment['lateral_tolerance_m']
                or errors['distance_error_m'] > self.docking.get('handoff_distance_error_m', .20)
                or errors['distance_error_m'] < -self.alignment['distance_tolerance_m']
                or errors['standoff_m'] < self.docking['standoffs_m'][0]):
            return False
        checker = KnownSpaceChecker(grid)
        if not reachable_prefix(checker, pose, self.safety_velocity, [0., 0.], .35):
            return False
        full_turn = self.parking_turn_clear(grid, stopped, front['heading_rad'], reserve=False)
        error = wrap(front['heading_rad']-stopped[2])
        if not full_turn and abs(error) > self.forward['turn_tolerance_rad']:
            speed = self.controller.turn_speed(error)
            if not any(reachable_prefix(checker, stopped, [0., 0.], [0., speed*factor], .35)
                    for factor in (1., .8, .55, .3, .15)):
                return False
        self.region_captured = True
        self.route_brake_until = None
        self.capture_creep_done = False
        self.parking = True
        self.goal = self.parking_anchor = stopped.copy()
        self.parking_front = copy_front(front)
        self.parking_geometry_anchor = copy_front(front)
        self.plan_start = pose.copy()
        self.plan_id += 1
        self.path_se2 = np.empty((0, 3))
        self.path = self.path_se2[:, :2]
        self.plan_complete = True
        self.station_reserved = False
        self.station_radius = None
        self.station_id += 1
        self.station_heading = front['heading_rad']
        self.station_phase = 'settle'
        self.station_started = self.parking_verify_started = time_s
        self.station_checks = []
        self.navigation_phase = 'fine_position'
        self.mode = 'approach'
        self._searching = False
        self.plan_info = dict(planner='live_checked_semantic_goal_region_capture', complete=True,
            full_sweep_checked=True, capture_actual_pose=True, station_rotation_reserved=False,
            full_target_turn_feasible_at_capture=full_turn,
            rotation_contract='live_known_free_prefix_and_full_braking',
            capture_braking_checked=True, capture_position_errors=errors)
        return True

    def finish_capture_creep(self, pose, time_s):
        self.capture_creep_done = True
        self.goal = self.parking_anchor = pose.copy()
        self.station_phase = 'settle'
        self.station_started = time_s
        self.station_checks = []
        checked = reachable_prefix(self.command_checker(self._grid), pose, self.safety_velocity, [0., 0.], .35)
        return self.output([0., 0.], 'single_forward_creep_complete_brake',
            dict(capture_braking_checked=True, checked_command_horizon_s=.35,
                live_depth_and_braking_gate=True), failure=None if checked else 'capture_braking_blocked')

    def capture_creep_step(self, grid, pose, time_s):
        error = front_errors(self.parking_front, pose, self.docking_standoff)
        if (error['distance_error_m'] <= .015
                or time_s-self.capture_creep_started >= 3.):
            return self.finish_capture_creep(pose, time_s)
        # One forward pass along the visual bearing, with live full braking
        # validation. No reverse and no pursuit of a nearby lateral waypoint.
        speed = min(.12, 1.8*max(0., error['distance_error_m']-.008))
        yaw_rate = float(np.clip(2.*error['center_bearing_error_rad'], -.25, .25))
        if abs(error['center_bearing_error_rad']) > .2:
            return self.finish_capture_creep(pose, time_s)
        command = np.array([speed, yaw_rate])
        checker = self.command_checker(grid)
        if not any(reachable_prefix(checker, pose, self.safety_velocity, command*factor,
                self.safety['prediction_horizon_s']) for factor in (1., .8, .55, .3)):
            return self.finish_capture_creep(pose, time_s)
        return self.output(command, 'single_forward_laser_checked_creep',
            dict(capture_standoff_error_m=error['distance_error_m']))

    def select_precision_standoff(self, grid):
        if not self.precision_quality_good or self.laser_front is None:
            return
        front = self.laser_front
        checker = self.command_checker(grid)
        for distance in self.docking['standoffs_m']:
            xy = front['center_xy']+distance*front['normal_xy']
            goal = np.r_[xy,front['heading_rad']]
            if checker.batch_poses([goal]).all():
                if self.docking_standoff != distance:
                    self.station_selection_count += 1
                self.docking_standoff = float(distance)
                self.docking_station = np.r_[goal,0.]
                self.goal = self.parking_anchor = goal.copy()
                return

    def try_alignment_nudge(self, grid, pose, time_s, info):
        if self.parking_front is None:
            return None
        if self.alignment_nudge_until is not None and time_s >= self.alignment_nudge_until:
            self.alignment_nudge_until = None
        if self.alignment_nudge_used and self.alignment_nudge_until is None:
            return None
        duration = max(.1, self.alignment_nudge_until-time_s) if self.alignment_nudge_until is not None else .6
        command = np.array([.05, 0.])
        endpoint = advance(pose, command, duration)
        errors = front_errors(self.parking_front, endpoint, self.docking_standoff)
        current_error = front_errors(self.parking_front, pose, self.docking_standoff)
        maximum_error = max(self.alignment['distance_tolerance_m']-.008, current_error['distance_error_m']-.002)
        if (abs(errors['lateral_m']) > self.alignment['lateral_tolerance_m']-.008
                or errors['distance_error_m'] > maximum_error
                or errors['distance_error_m'] < -self.alignment['distance_tolerance_m']+.008
                or errors['standoff_m'] < self.docking['standoffs_m'][0]):
            self.alignment_nudge_until = None
            return None
        if not reachable_prefix(self.command_checker(grid), pose, self.safety_velocity, command,
                self.safety['prediction_horizon_s']):
            self.alignment_nudge_until = None
            return None
        if not self.alignment_nudge_used:
            self.alignment_nudge_until = time_s+.6
            self.alignment_nudge_used = True
        self.alignment_wait_since = None
        return self.output(command, 'single_forward_alignment_clearance_nudge', info)

    def blocked_alignment_step(self, grid, pose, desired, error, time_s, info):
        self.live_alignment_prefix_used = True
        if time_s-self.parking_verify_started >= self.forward['terminal_timeout_s']:
            return self.output([0., 0.], 'live_alignment_timeout', info, failure='final_alignment_timeout')
        checker = self.command_checker(grid)
        if self.alignment_nudge_until is not None:
            nudge = self.try_alignment_nudge(grid, pose, time_s, info)
            if nudge is not None:
                return nudge
        speed = self.controller.turn_speed(error)
        for factor in (1., .8, .55, .3, .15):
            command = np.array([0., speed*factor])
            if reachable_prefix(checker, pose, self.safety_velocity, command, .35):
                self.alignment_wait_since = None
                return self.output(command, 'live_laser_guarded_partial_alignment', info)
        nudge = self.try_alignment_nudge(grid, pose, time_s, info)
        if nudge is not None:
            return nudge
        if self.alignment_wait_since is None:
            self.alignment_wait_since = time_s
        checked = reachable_prefix(checker, pose, self.safety_velocity, [0., 0.], .35)
        failure = 'final_alignment_blocked' if time_s-self.alignment_wait_since >= 1.5 or not checked else None
        info.update(command_braking_checked=True, checked_command_horizon_s=.35,
            live_depth_and_braking_gate=True)
        return self.output([0., 0.], 'live_alignment_wait_for_safe_prefix', info, failure=failure)

    def resume_route_after_braking(self, grid, pose):
        return False

    def update_terminal_front(self,geometry,target,time_s):
        self.laser_front = confirm_laser_front(self.parking_geometry_anchor, geometry, self.config, time_s)
        if self.laser_front is not None:
            visual_stamp = max(getattr(target,'visual_last_seen',-1e6),target.last_seen)
            self.laser_front['last_seen_s'] = visual_stamp
            self.laser_front['ready'] = bool(time_s-visual_stamp < .6)
            # A complete fresh segmentation supplies the lateral center; its
            # source camera ray intersects the measured facade without depth.
            ray = getattr(target,'visual_ray_xy',None)
            camera = getattr(target,'visual_camera_xy',None)
            if (self.laser_front['ready'] and getattr(target,'visual_horizontal_complete',False)
                    and ray is not None and camera is not None):
                normal = self.laser_front['normal_xy']
                denominator = float(normal@ray)
                if abs(denominator)>.2:
                    parameter = float(normal@(self.laser_front['center_xy']-camera))/denominator
                    visual_center = camera+parameter*ray
                    if parameter>0. and np.linalg.norm(visual_center-self.laser_front['center_xy'])<=.12:
                        self.laser_front['center_xy'] = visual_center
                        self.laser_front['center_source'] = 'fresh_SAM_centroid_intersected_with_C1_facade'
                        # Preserve a newly observed complete center when the
                        # closer view later clips the object's left/right edge.
                        self.parking_geometry_anchor = copy_front(self.laser_front)
            self.parking_front = copy_front(self.laser_front)
            if self.laser_front['ready']:
                self.laser_confirmation_times.add(float(visual_stamp))

    def step(self, grid, geometry, target, time_s):
        self.update_actuator_velocity(time_s)
        self._raw_target = target
        self.update_axis(target, time_s)
        self.time_s = time_s
        transform = geometry.map_from_base
        pose = np.r_[transform[:2, 3], math.atan2(transform[1, 0], transform[0, 0])]
        self._grid, self._pose = grid, pose
        self.precision_quality_good = laser_pose_quality(geometry, time_s, self.docking)
        self.update_terminal_front(geometry,target,time_s)
        if (self.axis_anchor is not None and geometry.tracked and not self.terminal
                and self.exit_failure is None and self.try_position_capture(grid, pose, target, time_s)):
            return self.output([0., 0.], 'valid_axis_region_capture_brake',
                dict(capture_braking_checked=True, checked_command_horizon_s=.35,
                    live_depth_and_braking_gate=True))
        if geometry.tracked and self.route_brake_until is not None:
            if time_s < self.route_brake_until:
                checked = reachable_prefix(ArcChecker(grid), pose, self.safety_velocity, [0., 0.], .35)
                return self.output([0., 0.], 'braking_before_route_rotation',
                    dict(command_braking_checked=True, checked_command_horizon_s=.35,
                        live_depth_and_braking_gate=True), failure=None if checked else 'rotation_braking_blocked')
            self.route_brake_until = None
            # Geometry was planned before the actuator decelerated. Rebuild
            # from the measured stopped pose instead of following that stale
            # 5cm segment after drifting through it during braking.
            if not self.resume_route_after_braking(grid, pose):
                self.goal = self.plan_start = None
                self.path_se2 = np.empty((0, 3))
                self.path = self.path_se2[:, :2]
                self.controller.reset()
                self.planning_trigger = 'rotation_route_replanned_after_braking'
        if self.axis_anchor is None:
            return super().step(grid, geometry, target, time_s)
        if geometry.tracked and not self.terminal and self.exit_failure is None:
            if self.region_captured and not self.capture_creep_done:
                if self.station_phase == 'observe':
                    self.select_precision_standoff(grid)
                    self.station_phase = 'capture_creep'
                    self.capture_creep_started = time_s
                if self.station_phase == 'capture_creep':
                    return self.capture_creep_step(grid, pose, time_s)
        self._recovery_until = -1.
        return super().step(grid, geometry, AxisTarget(target, self.axis_anchor), time_s)

    def output(self, command, reason, info, *, failure=None, terminal=False):
        if self.region_captured and self._grid is not None and not np.any(command):
            checked = reachable_prefix(self.command_checker(self._grid), self._pose,
                self.safety_velocity, [0., 0.], .35)
            info.update(command_braking_checked=True, checked_command_horizon_s=.35,
                live_depth_and_braking_gate=True)
            if not checked:
                failure = failure or 'docking_braking_blocked'
        if (self.station_phase == 'travel' and not self.region_captured
                and reason in ('forward_route_complete', 'forward_route_rotate_before_driving', 'forward_face_route')
                and abs(self.safety_velocity[0]) > .015):
            duration = abs(self.safety_velocity[0])/self.config['execution']['linear_acceleration_m_s2']+.1
            self.route_brake_until = self.time_s+duration
            if not reachable_prefix(ArcChecker(self._grid), self._pose, self.safety_velocity, [0., 0.], .35):
                failure = 'rotation_braking_blocked'
            command = [0., 0.]
            reason = 'braking_before_route_rotation'
            info.update(command_braking_checked=True, checked_command_horizon_s=.35,
                live_depth_and_braking_gate=True)
        info.update(axis_first_seen_s=self.axis_first_seen, axis_revisions=self.axis_revisions,
            axis_multiview_upgrades=self.axis_upgrades,
            fixed_object_axis=self.axis_anchor is not None,
            docking_station_selections=self.station_selection_count,
            docking_station_pose=self.docking_station.tolist() if self.docking_station is not None else None,
            selected_standoff_m=self.docking_standoff,
            semantic_goal_region_captured=self.region_captured,
            single_forward_creep_done=self.capture_creep_done,
            route_rotation_braking_until_s=self.route_brake_until,
            alignment_control_mode='live_prefix_with_braking' if self.region_captured or self.live_alignment_prefix_used else 'full_target_turn',
            safety_velocity_source='command_history_and_execution_acceleration_limits',
            alignment_forward_nudge_used=self.alignment_nudge_used,
            precision_control_active=bool(self.region_captured and self.precision_quality_good),
            local_control_margin_m=self.command_checker(self._grid).margin if self._grid is not None else None,
            arrival_geometry_source='verified_RGB_axis_current_C1_and_fresh_SAM' if self.laser_front is not None else 'RGB_depth_front',
            laser_front_confirmation=({**{k: self.laser_front[k] for k in ('range_sensor_time_s','laser_plane_points','laser_plane_rmse_m','laser_normal_offset_m')},
                'center_xy':self.laser_front['center_xy'].tolist(),'normal_xy':self.laser_front['normal_xy'].tolist(),
                'heading_rad':self.laser_front['heading_rad'],'rgb_source_time_s':self.laser_front['last_seen_s']} if self.laser_front is not None else None),
            docking_contract='nearest_safe_axis_station_with_fresh_visual_verification')
        return super().output(command, reason, info, failure=failure, terminal=terminal)
