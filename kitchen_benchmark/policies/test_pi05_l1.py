"""Public checkpoint-to-L1 mapping, using actual SDK kinematics and joint limits."""
import json
import unittest
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from policies.u2_push import Arm, URDF
from policies.pi05_l1 import L1Adapter


class PublicMappingTests(unittest.TestCase):
    def setUp(self):
        self.arm = Arm("right")
        home = json.loads((URDF.parent / "home.json").read_text())
        limits = {j.get("name"): [float(j.find("limit").get(k)) for k in ("lower", "upper")]
                  for j in ET.parse(URDF).findall("joint") if j.get("type") != "fixed"}
        names = sorted(limits, reverse=True)
        self.obs = dict(joint_names=names, joints=[home.get(n, .04) for n in names],
                        joint_limits=[limits[n] for n in names], base_pose=[1.3, -2.1, 1.4],
                        dt=.2, base_velocity_limits=[.35, .8], previous_action=None)
        self.right = [names.index(f"xarm_right_joint{i}") for i in range(1, 8)]
        self.fingers = [names.index(f"xarm_right_finger_joint{i}") for i in (1, 2)]
        self.mapper = L1Adapter()

    def pose(self, joints):
        return self.arm.pose(np.asarray(joints)[self.right])[0]

    def test_source_state_order_and_frames(self):
        self.obs["joints"][self.fingers[0]] = .022
        self.obs["joints"][self.fingers[1]] = .011
        s = self.mapper.state(self.obs)
        self.assertEqual(s.dtype, np.float32)
        self.assertEqual(s.shape, (16,))
        T = self.pose(self.obs["joints"])
        np.testing.assert_allclose(s[:3] + [0, 0, s[9]], T[:3, 3], atol=1e-6)
        np.testing.assert_allclose(Rotation.from_quat(s[3:7]).as_matrix(), T[:3, :3], atol=1e-6)
        self.assertGreaterEqual(s[6], 0)
        np.testing.assert_allclose(s[7:10], [1.3, -2.1, .70], atol=1e-6)
        np.testing.assert_allclose(s[10:14], Rotation.from_euler("z", 1.4).as_quat(), atol=1e-6)
        np.testing.assert_allclose(s[14:], [.01, -.02], atol=1e-6)

    def test_body_fixed_increment_and_inactive_joints(self):
        a = np.zeros(12)
        a[:7] = [.20, -.10, .15, .05, -.06, .03, .5]
        before = self.pose(self.obs["joints"])
        left = self.obs["joint_names"].index("xarm_left_joint1")
        home = self.obs["joints"][left]
        self.obs["joints"][left] += .08
        cmd = self.mapper.action(self.obs, a)
        after = self.pose(cmd["joints"])
        self.assertAlmostEqual(cmd["joints"][left], home)
        np.testing.assert_allclose(after[:3, 3] - before[:3, 3], a[:3] * .05, atol=.001)
        delta = Rotation.from_matrix(after[:3, :3] @ before[:3, :3].T)
        np.testing.assert_allclose(delta.as_rotvec(), a[3:6] * .5, atol=.003)
        np.testing.assert_allclose(np.asarray(cmd["joints"])[self.fingers], [0, 0])

    def test_base_envelope_and_control_mode(self):
        a = np.zeros(12)
        a[[7, 8, 9, 10]] = [1., -1., -1., 1.]
        cmd = self.mapper.action(self.obs, a)
        np.testing.assert_allclose(cmd["base_velocity"], [.35 / 2**.5, -.35 / 2**.5, -.8])
        np.testing.assert_allclose(np.asarray(cmd["joints"])[self.fingers], [.044, .044])
        a[:] = 0
        a[7:10] = [.1, -.05, .2]
        previous = dict(joints=self.obs["joints"].copy())
        idx = self.right[0]
        previous["joints"][idx] += .05
        self.obs["previous_action"] = previous
        cmd = self.mapper.action(self.obs, a)
        np.testing.assert_allclose(cmd["base_velocity"], [.1, -.05, .3])
        self.assertAlmostEqual(cmd["joints"][idx], self.obs["joints"][idx])
        a[11] = .5
        self.assertAlmostEqual(self.mapper.action(self.obs, a)["joints"][idx], previous["joints"][idx])

    def test_invalid_network_output(self):
        for row in (np.zeros(11), np.full(12, np.nan)):
            with self.assertRaises(ValueError):
                self.mapper.action(self.obs, row)
