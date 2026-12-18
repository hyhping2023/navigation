"""Footprint-checked short-horizon lattice planning with committed subgoals.

Every candidate consists of an in-place turn followed by straight translation.
Only an observed, collision-checked prefix is required. Target approach poses
are sampled on the ground outside the object; the object centroid is never a
base goal. The same lattice serves exploration and target approach.
"""
import math
import numpy as np
from .contracts import Action


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


class Navigator:
    def __init__(self, config):
        self.config = config
        self.reset()

    def reset(self):
        self.category = None
        self.failed_goals = []
        self.retreat_origin = None
        self.retreat_started = None
        self.scan_required_until = 0.
        self.goal = None
        self.goal_time = 0.
        self.mode = "explore"
        self.last_yaw = None
        self.scan_used = 0.
        self.scan_direction = 1
        self.last_action = Action.PAUSE
        self.turn_direction = None
        self.arrival_count = 0
        self.blocked_since = None
        self.recovery_count = 0
        self.history = []

    def approach(self, grid, xy, target):
        if target is None:
            return None
        p = self.config["planner"]
        calibration = self.config.get("approach_calibration", {}).get(self.category, {})
        distance = calibration.get("distance_m", p["approach_distance_m"])
        bearing = calibration.get("bearing_rad", 0.)
        options = []
        direction = math.atan2(xy[1]-target[1], xy[0]-target[0])
        for offset in np.linspace(-math.pi, math.pi, 49):
            angle = direction + offset
            point = target[:2] + distance * np.array([math.cos(angle), math.sin(angle)])
            heading = math.atan2(target[1]-point[1], target[0]-point[0]) - bearing
            safe, _ = grid.pose_safe(point, heading)
            if safe:
                options.append((np.linalg.norm(point-xy)+.1*abs(offset), point, heading))
        return min(options, key=lambda v: v[0])[1:] if options else None

    def choose(self, grid, xy, yaw, target_goal, time_s):
        p = self.config["planner"]
        candidates, rejections = [], {}
        for delta in [0., .25, -.25, .5, -.5, .8, -.8, 1.15, -1.15, 1.55, -1.55]:
            safe, reason = grid.sweep(xy, yaw, angle=delta)
            if not safe:
                rejections[reason] = rejections.get(reason, 0)+1
                continue
            heading = yaw+delta
            for sign in [1]:
                # Backward is reserved for observed free space, with a larger
                # penalty to avoid replacing forward exploration with reversing.
                clear, reason = grid.clearance(xy, heading, sign=sign)
                if clear < p["min_step_m"]:
                    rejections[reason] = rejections.get(reason, 0)+1
                    continue
                step = min(clear-.025, p["max_step_m"])
                point = xy + sign*step*np.array([math.cos(heading), math.sin(heading)])
                if any(time_s-t < 8. and np.linalg.norm(point-bad) < .18 for t,bad in self.failed_goals):
                    rejections["recently_blocked_subgoal"] = rejections.get("recently_blocked_subgoal",0)+1
                    continue
                score = 2.*step - .30*abs(delta) - .5*(sign < 0)
                # Reward novelty, with stable forward preference in open space.
                score -= .3*grid.visited(np.linspace(xy, point, 10))
                if target_goal is not None:
                    score += 3.*(np.linalg.norm(target_goal[0]-xy)-np.linalg.norm(target_goal[0]-point))
                candidates.append((score, point, heading, sign, clear))
        if not candidates:
            return None, {"candidates": 0, "rejections": rejections}
        best = max(candidates, key=lambda x: x[0])
        return best, {"candidates": len(candidates), "rejections": rejections, "selected_score": float(best[0])}

    def decide(self, grid, geometry, target_memory, time_s):
        xy = geometry.map_from_base[:2, 3]
        yaw = math.atan2(geometry.map_from_base[1, 0], geometry.map_from_base[0, 0])
        if self.last_yaw is not None and self.last_action in (Action.TURN_LEFT, Action.TURN_RIGHT):
            self.scan_used += abs(wrap(yaw-self.last_yaw)) if self.goal is None else 0.
        self.last_yaw = yaw
        info = {"pose_xy": xy.tolist(), "pose_yaw": yaw, "scan_used_rad": self.scan_used}
        if not geometry.tracked:
            return self.finish(Action.PAUSE, "visual_tracking_lost", info)
        if self.retreat_origin is not None:
            clear, reason = grid.clearance(xy, yaw, -1)
            distance = np.linalg.norm(xy-self.retreat_origin)
            if distance < .12 and time_s-self.retreat_started < 1.5 and clear >= .075:
                return self.finish(Action.BACKWARD, "bounded_retreat_for_visibility", info)
            self.retreat_origin = None
            self.scan_required_until = self.scan_used + .25
            self.goal = None
            return self.finish(Action.PAUSE, "retreat_finished_require_new_view", info)
        confirmed = target_memory.confirmed(time_s) and not self.config["planner"]["geometric_only"]
        approach = self.approach(grid, xy, target_memory.center) if confirmed else None
        mode = "approach" if approach is not None else "explore"
        info.update(mode=mode, target_confirmed=confirmed,
                    approach_pose=[*approach[0].tolist(), float(approach[1])] if approach is not None else None)
        if mode != self.mode:
            self.goal = None
            self.mode = mode
        if approach is not None and np.linalg.norm(xy-approach[0]) <= .07:
            error = wrap(approach[1]-yaw)
            # Close-loop visual centering supplements, but does not replace,
            # geometric stopping. A category-specific strict pose calibration
            # is still required; this is not the scoring ground truth pose.
            if abs(error) <= .10 and time_s-target_memory.last_seen < .6:
                self.arrival_count += 1
                if self.arrival_count >= 3:
                    return self.finish(Action.ARRIVE, "visual_approach_complete", info)
                return self.finish(Action.PAUSE, "confirm_visual_arrival", info)
            self.arrival_count = 0
            safe, reason = grid.sweep(xy, yaw, angle=np.clip(error, -.12, .12))
            if safe:
                return self.finish(Action.TURN_LEFT if error > 0 else Action.TURN_RIGHT, "terminal_alignment", info)
            return self.finish(Action.PAUSE, reason, info)
        self.arrival_count = 0
        self.history.append((time_s, xy.copy()))
        self.history = [(t, v) for t, v in self.history if time_s-t <= 3.]
        stalled = (len(self.history) > 20 and self.history[-1][0]-self.history[0][0] > 2.5
                   and np.linalg.norm(self.history[-1][1]-self.history[0][1]) < .025
                   and self.last_action in (Action.FORWARD, Action.BACKWARD))
        if stalled:
            self.goal = None
            self.recovery_count += 1
            self.history.clear()
        if self.goal is not None:
            _, point, heading, sign, _ = self.goal
            if np.linalg.norm(point-xy) < .055 or time_s-self.goal_time > 5.:
                self.goal = None
        if self.goal is None and self.scan_used >= self.scan_required_until:
            self.goal, diagnostics = self.choose(grid, xy, yaw, approach, time_s)
            info.update(diagnostics)
            self.goal_time = time_s
            self.turn_direction = None
        if self.goal is not None:
            _, point, heading, sign, _ = self.goal
            error = wrap(heading-yaw)
            info.update(waypoint_xy=point.tolist(), heading_error_rad=error, reverse=sign < 0)
            if abs(error) > self.config["planner"]["heading_tolerance_rad"]:
                if self.turn_direction is None or abs(error) < 2.8:
                    self.turn_direction = 1 if error > 0 else -1
                angle = self.turn_direction*min(abs(error), .10)
                safe, reason = grid.sweep(xy, yaw, angle=angle)
                if safe:
                    return self.finish(Action.TURN_LEFT if angle > 0 else Action.TURN_RIGHT, "align_committed_segment", info)
                self.goal = None
                return self.finish(Action.PAUSE, reason, info)
            clear, reason = grid.clearance(xy, yaw, sign)
            info["translation_clearance_m"] = clear
            if clear >= .075:
                return self.finish(Action.FORWARD if sign > 0 else Action.BACKWARD, "advance_observed_prefix", info)
            self.failed_goals.append((time_s, point.copy()))
            self.failed_goals = self.failed_goals[-8:]
            self.goal = None
            return self.finish(Action.PAUSE, reason, info)
        # Scan only after all checked translation candidates fail. This budget
        # never resets because VO position jitter looks like navigation progress.
        if self.scan_used < self.config["planner"]["max_scan_rad"]:
            for sign in [self.scan_direction, -self.scan_direction]:
                safe, reason = grid.sweep(xy, yaw, angle=sign*.12)
                if safe:
                    self.scan_direction = sign
                    return self.finish(Action.TURN_LEFT if sign > 0 else Action.TURN_RIGHT, "bounded_visibility_scan", info)
        # Reversing is a bounded recovery, never an exploration candidate that
        # can win immediately after the forward path is blocked.
        clear, reason = grid.clearance(xy, yaw, -1)
        if clear >= .10 and self.recovery_count < 2 and self.scan_used >= self.scan_required_until:
            self.recovery_count += 1
            self.retreat_origin = xy.copy()
            self.retreat_started = time_s
            return self.finish(Action.BACKWARD, "bounded_retreat_for_visibility", info)
        return self.finish(Action.PAUSE, "no_observed_safe_motion", info)

    def finish(self, action, reason, info):
        self.last_action = action
        info.update(reason=reason, recovery_count=self.recovery_count)
        return action, info
