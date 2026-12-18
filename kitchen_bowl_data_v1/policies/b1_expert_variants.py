"""Parameterized scripted B1 expert for automatic source-demo generation.

This is intentionally a minimal extension of the reviewed B1 reference
controller: the only sampled dimensions are the docking pose, the carry pose,
the table drop point and the lift/clear heights. All low-level control and
safety limits remain those of the original scripted expert.
"""
import math
import os

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from kitchen_eval.pilot_actions import Skills, _fit, _orientation
from scripts.fridge_ik import LAYOUT, SDKArm, zm


class Reference:
    def __init__(self, obs):
        self.seed = int(obs.get("episode_seed", 0))
        self.rng = np.random.default_rng(self.seed)
        zero = os.environ.get("B1_VARIANT_ZERO") == "1"
        self.base_dx = 0.0 if zero else float(self.rng.uniform(-0.020, 0.020))
        self.base_dy = 0.0 if zero else float(self.rng.uniform(-0.020, 0.020))
        self.base_dyaw_deg = 0.0 if zero else float(self.rng.uniform(-2.0, 2.0))
        self.drop_dx = 0.0 if zero else float(self.rng.uniform(-0.025, 0.025))
        self.drop_dy = 0.0 if zero else float(self.rng.uniform(-0.025, 0.025))
        self.rise_dz = 0.0 if zero else float(self.rng.uniform(-0.008, 0.008))
        self.clear_dz = 0.0 if zero else float(self.rng.uniform(-0.006, 0.006))
        # Individual overrides are useful for auditing one variation at a time.
        self.base_dx = float(os.environ.get("B1_BASE_DX", self.base_dx))
        self.base_dy = float(os.environ.get("B1_BASE_DY", self.base_dy))
        self.base_dyaw_deg = float(os.environ.get("B1_BASE_DYAW_DEG", self.base_dyaw_deg))
        self.drop_dx = float(os.environ.get("B1_DROP_DX", self.drop_dx))
        self.drop_dy = float(os.environ.get("B1_DROP_DY", self.drop_dy))
        self.rise_dz = float(os.environ.get("B1_RISE_DZ", self.rise_dz))
        self.clear_dz = float(os.environ.get("B1_CLEAR_DZ", self.clear_dz))
        self.speed_scale = 1.0
        self.carry_seconds = 7.0
        profile = os.environ.get("B1_VARIANT_PROFILE", "")
        if profile in ("yaw_tight", "yaw_only", "yaw_speed", "safe_v1"):
            # Audit showed base x/y offsets and negative table-x drops are
            # unsafe. Keep those fixed; vary only dimensions that passed the
            # paired physical audit.
            self.base_dx = 0.0
            self.base_dy = 0.0
            self.drop_dy = 0.0
            self.base_dyaw_deg = float(os.environ.get("B1_BASE_DYAW_DEG", self.rng.uniform(-2.0, 2.0)))
            self.speed_scale = float(os.environ.get("B1_SPEED_SCALE", self.rng.uniform(0.88, 1.12)))
            self.carry_seconds = float(os.environ.get("B1_CARRY_SECONDS", self.rng.uniform(6.4, 8.4)))
            if profile == "safe_v1":
                self.drop_dx = float(os.environ.get("B1_DROP_DX", self.rng.uniform(0.0, 0.030)))
                self.rise_dz = float(os.environ.get("B1_RISE_DZ", self.rng.uniform(0.0, 0.008)))
                self.clear_dz = float(os.environ.get("B1_CLEAR_DZ", self.rng.uniform(0.0, 0.006)))
            else:
                self.drop_dx = 0.0
                self.rise_dz = 0.0
                self.clear_dz = 0.0
            if profile in ("yaw_only", "yaw_tight"):
                self.speed_scale = 1.0
                self.carry_seconds = 7.0
            if profile == "yaw_tight":
                self.base_dyaw_deg = float(os.environ.get("B1_BASE_DYAW_DEG", self.rng.uniform(-1.0, 1.0)))

        nominal = LAYOUT["prep_dock"]
        self.goal = {
            "xy": [nominal["xy"][0] + self.base_dx, nominal["xy"][1] + self.base_dy],
            "yaw_deg": nominal["yaw_deg"] + self.base_dyaw_deg,
        }
        self.desired_yaw = math.radians(self.goal["yaw_deg"])

        self.names = list(obs["joint_names"])
        self.home = np.array(obs["joints"], dtype=float)
        for i, n in enumerate(self.names):
            if "finger_joint" in n:
                self.home[i] = 0.038 if n.endswith("1") else 0.0

        # Skills stores calibrated poses in the nominal prep-dock frame.
        # The action-time pose-error compensation below handles the sampled
        # actual docking error.
        self.arm = Skills(self.names, self.home, nominal)
        self.left = SDKArm("left")
        self.indices = self.arm.arm["left"]
        angle = np.deg2rad(27.0)
        orient = _orientation([1.0, 0.0, 0.0], [0.0, -np.sin(angle), -np.cos(angle)])
        self.arm.poses = self.arm.poses.copy()

        drop_x = 1.630 + self.drop_dx
        drop_y = 0.979 + self.drop_dy
        self.arm.poses["grasp"] = _fit(self.left, nominal, [1.630, 0.932, 0.844], orient,
                                       self.arm.poses["grasp"])
        self.arm.poses["rise"] = _fit(self.left, nominal, [1.630, 0.944, 0.889 + self.rise_dz], orient,
                                      self.arm.poses["rise"])
        self.arm.poses["clear"] = _fit(self.left, nominal, [1.630, 0.988, 0.955 + self.clear_dz], orient,
                                       self.arm.poses["clear"])
        self.arm.poses["over_table"] = self.arm.poses["clear"].copy()
        self.arm.poses["table"] = _fit(self.left, nominal, [drop_x, drop_y, 0.836], orient,
                                       self.arm.poses["clear"])

        self.carry_start = None
        self.cmd = None
        self.nav = 0
        self.integral = np.zeros(2)
        self.tucked = self.home.copy()
        right = SDKArm("right")
        indices = [self.names.index("xarm_right_joint" + str(i)) for i in range(1, 8)]
        seed = self.home[indices]

        def residual(q):
            pose, links = right.pose(q)
            goal = np.array([0.10, -0.20, 1.08])
            return np.r_[pose[:3, 3] - goal, 0.06 * (q - seed),
                         max(0.0, -0.23 - links[2, 1]) * 0.1]

        self.tucked[indices] = least_squares(residual, seed, bounds=right.bounds).x
        self.waypoints = []
        self.commands = iter(["reach_bowl", "grip", "lift", "place_table", "release", "retract"])
        self.elapsed = 0
        self.prev = self.tucked.copy()

    def _carry_goal(self):
        gx, gy = self.goal["xy"]
        return gx - 0.205 + self.drop_dx, gy + 0.125 + self.drop_dy

    def action(self, obs):
        x, y, yaw = obs["base_pose"]
        nominal_x, nominal_y = self.goal["xy"]
        goalx, goaly = nominal_x, nominal_y

        if self.cmd == "lift" and not self.waypoints and self.carry_start is None:
            self.carry_start = float(obs["t"])
            self.integral *= 0.0
        rolling = self.carry_start is not None
        if rolling:
            u = min(1.0, max(0.0, (float(obs["t"]) - self.carry_start) / self.carry_seconds))
            blend = u * u * (3.0 - 2.0 * u)
            carry_x, carry_y = self._carry_goal()
            goalx = nominal_x + (carry_x - nominal_x) * blend
            goaly = nominal_y + (carry_y - nominal_y) * blend

        wp = [(2.08, self.goal["xy"][1] + 0.012),
              (self.goal["xy"][0], self.goal["xy"][1])][min(self.nav, 1)]
        dx, dy = wp[0] - x, wp[1] - y
        dyaw = math.atan2(math.sin(self.desired_yaw - yaw), math.cos(self.desired_yaw - yaw))
        c, s = math.cos(yaw), math.sin(yaw)
        self.integral = np.clip(self.integral + np.array([dx, dy]) * obs["dt"], -0.08, 0.08)
        ex, ey = 3.2 * np.array([dx, dy]) + self.integral * 1.7
        vx, vy = c * ex + s * ey, -s * ex + c * ey
        norm = math.hypot(dx, dy)
        scale = min(1.0, 0.24 / max(math.hypot(vx, vy), 1e-6))
        vel = [vx * scale, vy * scale, max(-0.5, min(0.5, dyaw * 2.0))]

        if obs["t"] < 1.8:
            return {"joints": (self.home + (self.tucked - self.home) * min(1.0, (obs["t"] + 0.2) / 1.6)).tolist()}
        if self.nav < 2:
            if norm < (0.033 if self.nav == 0 else 0.007) and abs(dyaw) < 0.028:
                self.nav += 1
                self.integral *= 0.0
            if obs["t"] > 45:
                return {"done": True}
            return {"joints": self.tucked.tolist(), "base_velocity": vel}

        in_transfer = rolling and obs["t"] < self.carry_start + 8.5
        if not self.waypoints and not in_transfer:
            try:
                cmd = next(self.commands)
            except StopIteration:
                return {"done": True}
            self.cmd = cmd
            speed = (2.2 if cmd in ("lift", "place_table") else 1.4 if cmd in ("grip", "release") else 1.0) * self.speed_scale
            self.waypoints = [(round(count * speed), q.copy())
                              for count, q in self.arm.target(cmd, np.array(obs["joints"]))]

        if in_transfer:
            q = self.prev.copy()
        else:
            count, goal = self.waypoints[0]
            self.elapsed += round(120 * obs["dt"])
            frac = min(1.0, self.elapsed / count)
            smooth = frac * frac * (3.0 - 2.0 * frac)
            q = self.prev + (goal - self.prev) * smooth
            if frac >= 1.0:
                self.waypoints.pop(0)
                self.prev = goal.copy()
                self.elapsed = 0

        arm = q[self.indices].copy()
        ref = self.left.pose(arm)[0]
        rot = Rotation.from_euler("z", yaw)
        target = rot.inv().apply(zm(-90) @ ref[:3, 3] + [goalx - x, goaly - y, 0.0])
        R = rot.inv().as_matrix() @ zm(-90) @ ref[:3, :3]

        def error(v):
            actual = self.left.pose(v)[0]
            return np.r_[actual[:3, 3] - target,
                         0.07 * Rotation.from_matrix(R.T @ actual[:3, :3]).as_rotvec(),
                         0.001 * (v - arm)]

        q[self.indices] = least_squares(error, arm, bounds=self.left.bounds, max_nfev=12).x
        return {"joints": q.tolist(), "base_velocity": vel}


_instance = None


def act(obs):
    global _instance
    if obs.get("reset"):
        _instance = Reference(obs)
    return _instance.action(obs)
