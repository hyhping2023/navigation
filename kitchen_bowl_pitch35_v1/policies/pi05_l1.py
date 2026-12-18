"""RoboCasa PandaOmron policy coordinates on the public kitchen-control-v1 L1.

The source RoboCasa Gym wrapper uses 0.5 for its two binary channels.
Its PandaOmron OSC_POSE controller uses base-frame deltas (0.05 m, 0.5 rad).
The mobile controller always receives the predicted planar velocity. Mode
selects the reference for the arm increment. L1 has no torso lift actuator.
"""
import json

import numpy as np
from scipy.spatial.transform import Rotation

from .u2_push import Arm, URDF


# Express both poses around a virtual, level arm pedestal at RoboCasa's nominal
# center-site height (Omron fixed_support + support = 0.50 + 0.20 m).
PEDESTAL_HEIGHT_M = .70
PANDA_FINGER_TRAVEL_M = .04
RIGHT = tuple(f"xarm_right_joint{i}" for i in range(1, 8))
RIGHT_JAWS = ("xarm_right_finger_joint1", "xarm_right_finger_joint2")


class L1Adapter:
    def __init__(self):
        # This Arm reads only the SDK URDF. Its FK uses the known mounting
        # transform and returns the hand TCP in the level chassis frame.
        self.arm = Arm("right")
        home = json.loads((URDF.parent / "home.json").read_text())
        self.left_home = {n: q for n, q in home.items() if n.startswith("xarm_left_")}
        self.left_home.update(xarm_left_finger_joint1=.04, xarm_left_finger_joint2=.04)

    def state(self, obs):
        names = obs["joint_names"]
        joints = np.asarray(obs["joints"])
        limits = np.asarray(obs["joint_limits"])
        tcp, _ = self.arm.pose(joints[[names.index(n) for n in RIGHT]])
        x, y, yaw = obs["base_pose"]
        jaws = [names.index(n) for n in RIGHT_JAWS]
        travel = np.clip((joints[jaws] - limits[jaws, 0]) / np.diff(limits[jaws]).ravel(), 0., 1.)
        # Panda's first finger opens along hand +Y, the second along -Y.
        # In the L1 URDF these are finger_joint2 and finger_joint1 respectively.
        return np.concatenate((
            tcp[:3, 3] - [0., 0., PEDESTAL_HEIGHT_M],
            Rotation.from_matrix(tcp[:3, :3]).as_quat(canonical=True),
            [x, y, PEDESTAL_HEIGHT_M],
            Rotation.from_euler("z", yaw).as_quat(canonical=True),
            PANDA_FINGER_TRAVEL_M * np.array([travel[1], -travel[0]]),
        )).astype(np.float32)

    def _arm_target(self, q, bounds, delta):
        q = np.clip(q, bounds[:, 0], bounds[:, 1])
        if not np.any(delta):
            return q
        initial, _ = self.arm.pose(q)
        goal_pos = initial[:3, 3] + .05 * delta[:3]
        goal_rot = Rotation.from_rotvec(.5 * delta[3:]) * Rotation.from_matrix(initial[:3, :3])
        # Damped differential IK. Finite differences use the same public SDK
        # FK as the measured state. Re-linearize as joints move or hit limits.
        eps = 1e-5
        for _ in range(8):
            tcp, _ = self.arm.pose(q)
            pos = tcp[:3, 3]
            rot = Rotation.from_matrix(tcp[:3, :3])
            error = np.r_[goal_pos - pos, (goal_rot * rot.inv()).as_rotvec()]
            if np.max(np.abs(error)) < 1e-4:
                break
            jac = np.empty((6, 7))
            for j in range(7):
                trial = q.copy()
                trial[j] += eps
                displaced, _ = self.arm.pose(trial)
                angle = Rotation.from_matrix(displaced[:3, :3]) * rot.inv()
                jac[:, j] = np.r_[displaced[:3, 3] - pos, angle.as_rotvec()] / eps
            step = jac.T @ np.linalg.solve(jac @ jac.T + .025**2 * np.eye(6), error)
            step *= min(1., .20 / max(np.max(np.abs(step)), 1e-8))
            updated = np.clip(q + step, bounds[:, 0], bounds[:, 1])
            if np.max(np.abs(updated - q)) < 1e-6:
                break
            q = updated
        return q

    def action(self, obs, action_row):
        row = np.asarray(action_row, dtype=float)
        if row.shape != (12,) or not np.isfinite(row).all():
            raise ValueError("Expected one finite, unnormalized 12-channel RoboCasa action")
        row = np.clip(row, -1., 1.)
        names = obs["joint_names"]
        limits = np.asarray(obs["joint_limits"])
        joints = np.asarray(obs["joints"], dtype=float).copy()
        for name, value in self.left_home.items():
            joints[names.index(name)] = value

        arm_indices = [names.index(n) for n in RIGHT]
        previous = obs.get("previous_action")
        ref = np.asarray(previous["joints"]) if row[11] >= .5 and previous else joints
        joints[arm_indices] = self._arm_target(ref[arm_indices], limits[arm_indices], row[:6])
        for name in RIGHT_JAWS:
            idx = names.index(name)
            joints[idx] = limits[idx, 0 if row[6] >= .5 else 1]
        # Omron actuator control ranges are +/-1 m/s and +/-1.5 rad/s.
        # Preserve these velocities within the L1's circular speed envelope.
        max_speed, max_yaw = obs["base_velocity_limits"]
        xy = row[7:9].copy()
        xy *= min(1., max_speed / max(np.linalg.norm(xy), 1e-8))
        yaw = np.clip(1.5 * row[9], -max_yaw, max_yaw)
        return {"joints": np.clip(joints, limits[:, 0], limits[:, 1]).tolist(),
                "base_velocity": [*xy.tolist(), float(yaw)]}
