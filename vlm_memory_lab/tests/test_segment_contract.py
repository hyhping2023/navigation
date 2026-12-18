import math
import unittest

from vlm_memory_lab.control.segment_contract import MotionRequest, ObservationKey, SegmentContract


class SegmentScenarios(unittest.TestCase):
    def setUp(self):
        self.key = ObservationKey("episode1", "board", 1, 128, 31)
        self.executor = SegmentContract()

    def request(self, amount, skill="translate", request_id="action1", phase="approach"):
        return MotionRequest(request_id, self.key, skill, amount, phase)

    def test_short_execution_returns_to_vlm_without_automatic_remainder(self):
        self.executor.submit(self.request(0.5), self.key)
        result = self.executor.tick(0.38, 1.0, checkpoint=True)
        self.assertAlmostEqual(result.unused_request_diagnostic_only, 0.12)
        self.assertEqual(result.goal_status, "unchanged")
        self.assertTrue(result.needs_new_vlm_decision)
        for t in (1.1, 2, 5):
            self.assertIsNone(self.executor.tick(0.38, t))
        self.assertEqual(self.executor.snapshot()["automatic_continuation_queue"], [])

    def test_request_distance_reached_does_not_declare_arrival(self):
        self.executor.submit(self.request(0.1), self.key)
        result = self.executor.tick(0.1, 1.0)
        self.assertEqual(result.termination_reason, "request_bound")
        self.assertEqual(result.goal_status, "unchanged")

    def test_reverse_is_a_normal_signed_motion(self):
        self.executor.submit(self.request(-0.1, phase="retreat"), self.key)
        self.assertIsNone(self.executor.tick(-0.04, 1.0))
        result = self.executor.tick(-0.1, 1.5)
        self.assertEqual(result.requested_amount, -0.1)
        self.assertEqual(result.termination_reason, "request_bound")

    def test_forward_motion_cannot_finish_a_reverse_request(self):
        self.executor.submit(self.request(-0.1), self.key)
        self.assertIsNone(self.executor.tick(0.1, 0.5))

    def test_small_rotation_requires_actual_progress(self):
        self.executor.submit(self.request(math.radians(3), skill="rotate"), self.key)
        self.assertIsNone(self.executor.tick(0.0, 0.1))
        self.assertIsNone(self.executor.tick(math.radians(1), 0.5))

    def test_cancelled_request_does_not_restart_when_replayed(self):
        request = self.request(0.3)
        self.executor.submit(request, self.key)
        result = self.executor.tick(0.04, 0.4, cancelled=True)
        self.assertEqual(result.termination_reason, "cancelled")
        self.assertFalse(self.executor.submit(request, self.key))
        self.assertIsNone(self.executor.active)

    def test_old_goal_epoch_is_rejected(self):
        next_goal = ObservationKey("episode1", "sink", 2, 128, 31)
        with self.assertRaisesRegex(ValueError, "stale"):
            self.executor.submit(self.request(0.1), next_goal)

    def test_localization_loss_preserves_unknown_displacement(self):
        self.executor.submit(self.request(-0.1), self.key)
        result = self.executor.tick(None, 0.3, pose_valid=False)
        self.assertEqual(result.termination_reason, "pose_uncertain")
        self.assertIsNone(result.unused_request_diagnostic_only)

    def test_safety_stop_ends_request_without_reversing(self):
        self.executor.submit(self.request(0.3), self.key)
        result = self.executor.tick(0.02, 0.3, safety_stop=True)
        self.assertEqual(result.termination_reason, "risk_stop")
        self.assertEqual(result.requested_amount, 0.3)
        self.assertIsNone(self.executor.active)

    def test_observation_checkpoint_allows_a_new_vlm_reverse_decision(self):
        self.executor.submit(self.request(0.5), self.key)
        self.executor.tick(0.38, 1.0, checkpoint=True)
        new_key = ObservationKey("episode1", "board", 1, 129, 32)
        request = MotionRequest("action2", new_key, "translate", -0.05, "align")
        self.assertTrue(self.executor.submit(request, new_key))
        self.assertEqual(self.executor.active.signed_amount, -0.05)


if __name__ == "__main__":
    unittest.main()
