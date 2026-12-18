"""Check evaluation semantics that can otherwise inflate closed-loop success."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training.sim_evaluation import classify_stop, compare_trajectories, initial_state_errors


def trace(times, positions):
    states = np.zeros((len(times), 21))
    states[:, 0] = np.arange(len(times))
    states[:, 1] = times
    states[:, 2:4] = positions
    states[:, 5] = 1
    return states


class SimulationEvaluationTests(unittest.TestCase):
    def test_no_pose_alignment_hides_world_error(self):
        reference = trace(np.arange(25) / 120, np.column_stack((np.arange(25) / 120, np.zeros(25))))
        policy = reference.copy()
        policy[:, 2] += 1
        result, _ = compare_trajectories(policy, reference)
        self.assertAlmostEqual(result["common_time_ade_m"], 1)
        self.assertAlmostEqual(result["terminal_endpoint_difference_m"], 1)

    def test_early_stop_reports_reference_coverage(self):
        reference = trace(np.arange(121) / 120, np.zeros((121, 2)))
        result, _ = compare_trajectories(reference[:25], reference)
        self.assertAlmostEqual(result["reference_time_coverage"], 0.2)

    def test_identical_rotation_accepts_quaternion_sign_but_not_pose_drift(self):
        state = trace([0], [[1, 2]])[0]
        actual = state.copy()
        actual[5:9] *= -1
        self.assertTrue(initial_state_errors(actual, state)["passed"])
        actual[2] += 0.01
        self.assertFalse(initial_state_errors(actual, state)["passed"])

    def test_goal_reached_without_model_stop_is_not_success(self):
        arguments = dict(stopped=False, collision=False, unstable=False, position_error=0.01,
                         heading_error=0.01, target_visible=True, speed=0.0, angular_speed=0.0,
                         protocol={"position_tolerance_m": 0.08, "heading_tolerance_rad": 0.12})
        self.assertEqual(classify_stop(**arguments), "timeout")
        arguments["stopped"] = True
        self.assertEqual(classify_stop(**arguments), "success")
        arguments["collision"] = True
        self.assertEqual(classify_stop(**arguments), "collision")


if __name__ == "__main__":
    unittest.main()
