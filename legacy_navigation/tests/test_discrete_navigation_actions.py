"""Check actuation exclusivity and terminal semantics before physical recording."""

import json
from pathlib import Path

import numpy as np
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.discrete_navigation_actions import Action, ExclusiveController, primitive_command, select_path_action, validate_action_contract


CONFIG = json.loads((Path(__file__).resolve().parents[1] / "config/discrete_collection.json").read_text())



class DiscreteNavigationTests(unittest.TestCase):

    def test_braking_and_terminal_override_minimum_movement_hold(self):
        for requested in (Action.PAUSE, Action.ARRIVE):
            controller = ExclusiveController(CONFIG)
            controller.step(Action.FORWARD, 1., np.zeros(2), np.zeros(6))
            token, command = controller.step(requested, 1.01, np.array([.02, 0]), np.zeros(6))
            self.assertEqual(token, requested)
            np.testing.assert_array_equal(command, [0, 0])

    def test_reversal_brakes_before_relabeling_wheel_direction(self):
        controller = ExclusiveController(CONFIG)
        token, command = controller.step(Action.BACKWARD, 1., np.array([.1, 0]), np.zeros(6))
        self.assertEqual(token, Action.PAUSE)
        np.testing.assert_array_equal(command, [0, 0])

    def test_axis_change_brakes_until_measured_motion_settles(self):
        controller = ExclusiveController(CONFIG)
        controller.action = Action.FORWARD
        token, desired = controller.step(Action.TURN_LEFT, 1., np.array([.1, 0]), np.array([.1, 0, 0, 0, 0, 0]))
        assert token == Action.PAUSE and np.array_equal(desired, [0, 0])
        token, desired = controller.step(Action.TURN_LEFT, 1.1, np.zeros(2), np.array([.02, 0, 0, 0, 0, 0]))
        assert token == Action.PAUSE
        token, desired = controller.step(Action.TURN_LEFT, 1.2, np.zeros(2), np.zeros(6))
        assert token == Action.TURN_LEFT and desired[0] == 0 and desired[1] > 0


    def test_six_token_contract_excludes_lateral_and_rejects_legacy_ids(self):
        self.assertEqual([a.name for a in Action], ["TURN_LEFT", "TURN_RIGHT", "FORWARD", "BACKWARD", "PAUSE", "ARRIVE"])
        self.assertEqual([int(a) for a in Action], list(range(6)))
        validate_action_contract(CONFIG)
        with self.assertRaisesRegex(ValueError, "Invalid"):
            primitive_command(6)
        with self.assertRaisesRegex(ValueError, "differential_six"):
            validate_action_contract({**CONFIG, "action_names": ["TURN_LEFT", "MOVE_LEFT"]})

    def test_backward_command_is_negative_and_has_no_turn(self):
        np.testing.assert_array_equal(primitive_command(Action.BACKWARD), [-.18, 0])


    def test_backward_segment_remains_reverse_while_realigning(self):
        state = {"mode": "approach", "path": [[0, 0], [-1, .1]], "waypoint": 1}
        token, reached = select_path_action(state, np.zeros(3), 0., CONFIG)
        assert token in (Action.TURN_LEFT, Action.TURN_RIGHT) and not reached
        token, reached = select_path_action(state, np.zeros(3), -.1, CONFIG)
        assert token == Action.BACKWARD and not reached


    def test_mixed_command_rejected(self):
        with self.assertRaisesRegex(ValueError, "Mixed"):
            ExclusiveController(CONFIG).step(Action.FORWARD, 1., np.array([.1, .1]), np.zeros(6))


    def test_pause_and_arrival_have_different_tokens(self):
        assert Action.PAUSE != Action.ARRIVE
        assert np.array_equal(primitive_command(Action.PAUSE), primitive_command(Action.ARRIVE))


if __name__ == "__main__":
    unittest.main(verbosity=2)
