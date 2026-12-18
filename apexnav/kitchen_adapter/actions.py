"""Six-token path execution with physical braking and distinct terminal states."""

from __future__ import annotations

from collections import deque
import math
import numpy as np
from .contracts import Action, Geometry, Plan


def wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def command(action: Action, config: dict) -> np.ndarray:
    v, w = config["linear_speed_m_s"], config["angular_speed_rad_s"]
    return np.array({Action.TURN_LEFT: (0., w), Action.TURN_RIGHT: (0., -w),
                     Action.FORWARD: (v, 0.), Action.BACKWARD: (-v, 0.),
                     Action.PAUSE: (0., 0.), Action.ARRIVE: (0., 0.)}[Action(action)])


class ExclusiveExecutor:
    """Actuator feedback is local to execution and never enters vision/planning."""
    def __init__(self, config: dict):
        self.config = config
        self.action = Action.PAUSE
        self.last_switch = -math.inf

    def step(self, requested: Action, time_s: float, applied_vw: np.ndarray,
             measured_speed: float, measured_yaw_rate: float) -> tuple[Action, np.ndarray]:
        requested = Action(requested)
        applied = np.asarray(applied_vw, dtype=float)
        if applied.shape != (2,) or not np.isfinite(applied).all() or abs(applied[0]*applied[1]) > 1e-12:
            raise ValueError("Invalid or mixed-axis applied command")
        desired = command(requested, self.config)
        turn = requested in (Action.TURN_LEFT, Action.TURN_RIGHT)
        move = requested in (Action.FORWARD, Action.BACKWARD)
        braking = (turn and (abs(applied[0]) > 1e-10 or measured_speed > self.config["transition_linear_speed_m_s"])) or (
            move and (abs(applied[1]) > 1e-10 or abs(measured_yaw_rate) > self.config["transition_angular_speed_rad_s"])) or (
            desired[0]*applied[0] < -1e-10 or desired[1]*applied[1] < -1e-10)
        if braking:
            self.action = Action.PAUSE
            return self.action, np.zeros(2)
        if (requested != self.action and requested not in (Action.PAUSE, Action.ARRIVE)
                and self.action not in (Action.PAUSE, Action.ARRIVE)
                and time_s-self.last_switch < self.config["minimum_action_seconds"]-1e-8):
            return self.action, command(self.action, self.config)
        if requested != self.action:
            self.action, self.last_switch = requested, time_s
        return self.action, desired


class TokenController:
    """Track a validated path with committed direction and bounded recovery.

    All motion decisions use RGB-derived geometry and planner safety checks.
    Recovery requests invalidate a route, never the occupancy or semantic map.
    """
    BLOCKED = {"no_path", "no_frontier", "waypoint_reached", "translation_blocked",
               "rotation_blocked", "no_progress"}

    def __init__(self, config: dict):
        self.config = config
        self.reset()

    def reset(self):
        self.arrival_count = 0
        self.history = deque()
        self.scan_yaw = 0.
        self.last_yaw = None
        self.goal = None
        self.last_action = Action.PAUSE
        self.last_reason = "initializing"
        self.last_target_observation = None
        self.waypoint = None
        self.path_version = None
        self.reverse = None
        self.aligning = True
        self.turn_direction = None
        self.terminal_turn_direction = None
        self.blocked_since = None
        self.alignment_since = None
        self.alignment_origin = None
        self.recovery_attempts = 0
        self.recovery_stage = None
        self.recovery_started = 0.
        self.recovery_scan_start = 0.
        self.recovery_origin = None
        self.recovery_request = None
        self.recovery_reason = None
        self.replan_count = 0
        self.direction_switches = 0
        self.goal_version = 0
        self.last_xy = None
        self.scan_progress_origin = None
        self.translation_started = None
        self.translation_origin = None

    def pop_recovery_request(self):
        request, self.recovery_request = self.recovery_request, None
        return request

    def _release_segment(self):
        self.waypoint = None
        self.reverse = None
        self.aligning = True
        self.turn_direction = None
        self.translation_started = None

    def _request_replan(self, plan, reason):
        self.replan_count += 1
        avoid = (plan.path_xy[-1].tolist() if plan.mode == "explore" and len(plan.path_xy) else None)
        self.recovery_request = {"release_path": True, "avoid_frontier_xy": avoid,
                                 "reason": reason, "request_id": self.replan_count}
        self._release_segment()

    def _translation_safe(self, plan, reverse):
        clearance = plan.clearance_backward_m if reverse else plan.clearance_forward_m
        braking_distance = self.config["linear_speed_m_s"]**2/(2*.6)
        return clearance >= max(braking_distance + .05, .08 if reverse else 0.)

    def _turn(self, error, terminal=False):
        attribute = "terminal_turn_direction" if terminal else "turn_direction"
        direction = getattr(self, attribute)
        # atan2 changes sign at +/-pi. Keep the selected turn through this
        # boundary, but allow a real overshoot near zero to correct its sign.
        if direction is None or abs(error) < math.pi-.35:
            direction = 1 if error >= 0 else -1
        setattr(self, attribute, direction)
        return Action.TURN_LEFT if direction > 0 else Action.TURN_RIGHT

    def _recovery_action(self, plan, xy, time_s):
        if self.recovery_stage == "scan":
            used = self.scan_yaw-self.recovery_scan_start
            budget = self.config.get("recovery_scan_rad", math.pi/2)
            if (plan.rotation_safe and used < budget and self.scan_yaw < self.config["scan_limit_rad"]
                    and time_s-self.recovery_started < self.config.get("recovery_scan_timeout_s", 6.)):
                turn = Action.TURN_LEFT if self.recovery_attempts % 2 else Action.TURN_RIGHT
                return turn, "recovery_scan"
            self.recovery_stage = "retreat"
            self.recovery_origin = xy.copy()
            self.recovery_started = time_s
        if self.recovery_stage == "retreat":
            if (self.config["allow_backward"] and self._translation_safe(plan, True)
                    and np.linalg.norm(xy-self.recovery_origin) < self.config.get("recovery_retreat_m", .12)
                    and time_s-self.recovery_started < self.config.get("recovery_retreat_timeout_s", 1.5)):
                return Action.BACKWARD, "recovery_retreat"
            self.recovery_stage = None
            self.blocked_since = self.alignment_since = None
            self._request_replan(plan, "recovery_finished")
            return Action.PAUSE, "recovery_replan"
        return None

    def _monitor_stall(self, action, reason, plan, xy, time_s):
        if reason in self.BLOCKED:
            if self.blocked_since is None:
                self.blocked_since = time_s
        else:
            self.blocked_since = None
        if reason == "path_alignment":
            # Continuous alignment executes no translation: apparent VO position
            # drift must not keep restarting its watchdog.
            if self.alignment_since is None:
                self.alignment_since = time_s
                self.alignment_origin = xy.copy()
        else:
            self.alignment_since = None
        stalled = (self.blocked_since is not None and
                   time_s-self.blocked_since >= self.config.get("stall_recovery_seconds", 3.))
        misaligned = (self.alignment_since is not None and
                      time_s-self.alignment_since >= self.config.get("alignment_recovery_seconds", 12.))
        if ((stalled or misaligned) and self.recovery_stage is None
                and self.recovery_attempts < self.config.get("max_recovery_attempts", 4)):
            self.recovery_attempts += 1
            self.recovery_reason = reason
            self._request_replan(plan, reason)
            self.recovery_stage = "scan"
            self.recovery_scan_start = self.scan_yaw
            self.recovery_started = time_s
            self.recovery_origin = xy.copy()
            self.blocked_since = self.alignment_since = None
            self.arrival_count = 0
            self.last_target_observation = None
            return self._recovery_action(plan, xy, time_s)
        return action, reason

    def decide(self, plan: Plan | None, geometry: Geometry, time_s: float,
               target_visible: bool, target_observation_id=None) -> tuple[Action, str]:
        if not geometry.tracked:
            self.arrival_count = 0
            self.last_target_observation = None
            self.last_yaw = None
            return self._result(Action.PAUSE, "tracking_lost")
        xy = geometry.map_from_base[:2, 3]
        yaw = math.atan2(geometry.map_from_base[1, 0], geometry.map_from_base[0, 0])
        # Count only physically applied dedicated scans, not path/terminal alignment.
        if (self.last_yaw is not None and self.last_reason in ("bounded_scan", "recovery_scan")
                and self.last_action in (Action.TURN_LEFT, Action.TURN_RIGHT)):
            self.scan_yaw += abs(wrap(yaw-self.last_yaw))
        self.last_yaw = yaw
        self.last_xy = xy.copy()
        if self.scan_progress_origin is None:
            self.scan_progress_origin = xy.copy()
        elif (self.last_action in (Action.FORWARD, Action.BACKWARD) and
                np.linalg.norm(xy-self.scan_progress_origin) >= self.config.get("scan_reset_progress_m", .25)):
            # A new observed location earns a new bounded observation budget.
            self.scan_yaw = 0.
            self.scan_progress_origin = xy.copy()
            self.recovery_attempts = 0
        self.history.append((time_s, xy.copy(), self.last_action))
        while len(self.history) > 1 and self.history[1][0] <= time_s-self.config["progress_window_s"]:
            self.history.popleft()
        if plan is None:
            return self._result(Action.PAUSE, "waiting_for_plan")
        if self.recovery_stage is not None:
            return self._result(*self._recovery_action(plan, xy, time_s))
        action, reason = self._nominal(plan, xy, yaw, time_s, target_visible, target_observation_id)
        return self._result(*self._monitor_stall(action, reason, plan, xy, time_s))

    def _nominal(self, plan, xy, yaw, time_s, target_visible, observation_id):
        if plan.mode in ("no_frontier", "no_path") or len(plan.path_xy) == 0:
            self.arrival_count = 0
            self.last_target_observation = None
            self.goal = None
            self._release_segment()
            if plan.rotation_safe and self.scan_yaw < self.config["scan_limit_rad"]:
                return Action.TURN_LEFT, "bounded_scan"
            return Action.PAUSE, "no_path" if plan.mode == "no_path" else "no_frontier"
        if plan.target_reliable and plan.mode == "target" and plan.path_complete:
            endpoint = plan.path_xy[-1]
            final_yaw = plan.terminal_yaw
            changed = (self.goal is None or np.linalg.norm(endpoint-self.goal[0]) > 1e-6 or
                       (final_yaw is None) != (self.goal[1] is None) or
                       (final_yaw is not None and abs(wrap(final_yaw-self.goal[1])) > 1e-6))
            if changed:
                self.goal_version += 1
                self.arrival_count = 0
                self.last_target_observation = None
                self.terminal_turn_direction = None
            # Tracking and ARRIVE always use the same planner endpoint/version.
            self.goal = endpoint.copy(), final_yaw
            if np.linalg.norm(xy-endpoint) <= self.config["arrival_position_tolerance_m"]:
                if final_yaw is not None and abs(wrap(final_yaw-yaw)) > self.config["arrival_heading_tolerance_rad"]:
                    self.arrival_count = 0
                    self.last_target_observation = None
                    if not plan.rotation_safe:
                        return Action.PAUSE, "rotation_blocked"
                    return self._turn(wrap(final_yaw-yaw), terminal=True), "terminal_alignment"
                observation_id = time_s if observation_id is None else observation_id
                if not target_visible:
                    self.arrival_count = 0
                    self.last_target_observation = None
                elif observation_id != self.last_target_observation:
                    self.arrival_count += 1
                    self.last_target_observation = observation_id
                if self.arrival_count >= self.config["arrival_confirmation_frames"]:
                    return Action.ARRIVE, "predicted_goal_reached"
                return Action.PAUSE, "confirming_target"
        else:
            self.goal = None
        self.arrival_count = 0
        self.last_target_observation = None
        if self.path_version != plan.path_version:
            self._release_segment()
            self.path_version = plan.path_version
        if self.waypoint is not None:
            # An invalidated safe prefix must immediately release a stale waypoint.
            segments = np.diff(plan.path_xy, axis=0)
            if len(segments):
                start = plan.path_xy[:-1]
                weight = np.clip(np.sum((self.waypoint-start)*segments, axis=1)/np.maximum(np.sum(segments**2,axis=1),1e-12),0,1)
                distance = float(np.min(np.linalg.norm(start+weight[:,None]*segments-self.waypoint,axis=1)))
            else:
                distance = float(np.linalg.norm(plan.path_xy[0]-self.waypoint))
            if distance > .025 or np.linalg.norm(self.waypoint-xy) <= self.config["waypoint_tolerance_m"]:
                self._release_segment()
        if self.waypoint is None:
            path = plan.path_xy
            if len(path) > 1:
                starts, segments = path[:-1], np.diff(path, axis=0)
                projections = np.clip(np.sum((xy-starts)*segments,axis=1)/np.maximum(np.sum(segments**2,axis=1),1e-12),0,1)
                nearest = int(np.argmin(np.linalg.norm(starts+projections[:,None]*segments-xy,axis=1)))
                path = path[nearest+1:]
            candidates = path[np.linalg.norm(path-xy,axis=1) > self.config["waypoint_tolerance_m"]]
            if not len(candidates):
                return Action.PAUSE, "waypoint_reached"
            self.waypoint = candidates[0].copy()
        bearing = wrap(math.atan2(*(self.waypoint-xy)[::-1])-yaw)
        if self.reverse is None:
            self.reverse = bool(self.config["allow_backward"] and abs(bearing) > 2*math.pi/3
                                and self._translation_safe(plan, True))
            self.direction_switches += 1
        error = wrap(bearing-(math.pi if self.reverse else 0.))
        if abs(error) <= self.config["heading_deadband_rad"]:
            self.aligning = False
            self.turn_direction = None
        elif abs(error) > self.config.get("heading_realign_rad", .10):
            self.aligning = True
        if self.aligning:
            self.translation_started = None
            if not plan.rotation_safe:
                return Action.PAUSE, "rotation_blocked"
            return self._turn(error), "path_alignment"
        if not self._translation_safe(plan, self.reverse):
            return Action.PAUSE, "translation_blocked"
        if (self.translation_started is None or
                np.linalg.norm(xy-self.translation_origin) >= self.config["minimum_progress_m"]):
            self.translation_started = time_s
            self.translation_origin = xy.copy()
        if time_s-self.translation_started >= self.config["progress_window_s"]:
            return Action.PAUSE, "no_progress"
        return (Action.BACKWARD if self.reverse else Action.FORWARD), "follow_path"

    def diagnostics(self):
        return {"path_version": self.path_version, "waypoint_xy": None if self.waypoint is None else self.waypoint.tolist(),
                "reverse_committed": self.reverse, "aligning": self.aligning,
                "alignment_turn_direction": self.turn_direction,
                "goal_xy": None if self.goal is None else self.goal[0].tolist(),
                "terminal_yaw": None if self.goal is None else self.goal[1], "goal_version": self.goal_version,
                "arrival_confirmation_count": self.arrival_count, "dedicated_scan_yaw_rad": self.scan_yaw,
                "recovery_stage": self.recovery_stage, "recovery_attempts": self.recovery_attempts,
                "recovery_reason": self.recovery_reason, "replan_requests": self.replan_count,
                "direction_commitments": self.direction_switches}

    def _result(self, action, reason):
        self.last_action, self.last_reason = action, reason
        return action, reason
