"""Discrete differential-drive primitives with exclusive turn/translation phases."""

from __future__ import annotations

import math
from enum import IntEnum

import numpy as np


class Action(IntEnum):
    TURN_LEFT = 0
    TURN_RIGHT = 1
    FORWARD = 2
    BACKWARD = 3
    PAUSE = 4
    ARRIVE = 5


ACTION_CONTRACT = "differential_six_v1"


def validate_action_contract(config: dict) -> None:
    """Reject legacy eight-token metadata before its IDs can be reinterpreted."""
    if config.get("action_contract") != ACTION_CONTRACT or config.get("action_names") != [a.name for a in Action]:
        raise ValueError("Expected differential_six_v1: TURN_LEFT, TURN_RIGHT, FORWARD, BACKWARD, PAUSE, ARRIVE")


def wrap(value: float) -> float:
    return math.atan2(math.sin(value), math.cos(value))


def primitive_command(action: Action, linear_speed: float = .18, angular_speed: float = .4) -> np.ndarray:
    """Map the six differential-drive tokens to exclusive body commands."""
    commands = {
        Action.TURN_LEFT: (0., angular_speed), Action.TURN_RIGHT: (0., -angular_speed),
        Action.FORWARD: (linear_speed, 0.), Action.BACKWARD: (-linear_speed, 0.),
        Action.PAUSE: (0., 0.), Action.ARRIVE: (0., 0.),
    }
    if action not in commands:
        raise ValueError("Invalid differential-drive action token")
    return np.asarray(commands[action], dtype=np.float64)


class ExclusiveController:
    """Insert physical braking before switching between translation and turning.

    The actuator applies the original 30 Hz slew limit to the returned command.
    PAUSE is an explicit braking command, so its instantaneous measured velocity
    can remain nonzero during deceleration. ARRIVE is a separate terminal token.
    """

    def __init__(self, config: dict) -> None:
        self.config = config
        self.action = Action.PAUSE
        self.last_switch = -math.inf

    def step(self, requested: Action, time_s: float, applied: np.ndarray, measured_velocity: np.ndarray) -> tuple[Action, np.ndarray]:
        applied = np.asarray(applied, dtype=np.float64)
        if applied.shape != (2,) or not np.isfinite(applied).all():
            raise ValueError("Applied command must be finite [v,w]")
        if abs(applied[0]) > 1e-10 and abs(applied[1]) > 1e-10:
            raise ValueError("Mixed turn/translation command rejected")
        desired = primitive_command(requested, self.config["linear_speed_m_s"], self.config["angular_speed_rad_s"])
        speed = float(np.linalg.norm(measured_velocity[:2]))
        turn_speed = abs(float(measured_velocity[5]))
        turning = requested in (Action.TURN_LEFT, Action.TURN_RIGHT)
        translating = requested in (Action.FORWARD, Action.BACKWARD)
        must_brake = (
            turning and (abs(applied[0]) > 1e-10 or speed > self.config["transition_linear_speed_m_s"])
        ) or (
            translating and (abs(applied[1]) > 1e-10 or turn_speed > self.config["transition_angular_speed_rad_s"])
        )
        # A reversal also passes through PAUSE: never label forward wheel
        # commands BACKWARD, or a positive angular command TURN_RIGHT.
        must_brake |= bool(
            translating and desired[0] * applied[0] < -1e-10
            or turning and desired[1] * applied[1] < -1e-10
        )
        if must_brake:
            self.action = Action.PAUSE
            return self.action, np.zeros(2)
        if requested != self.action:
            if requested not in (Action.PAUSE, Action.ARRIVE) and self.action not in (Action.PAUSE, Action.ARRIVE) and time_s - self.last_switch < self.config["minimum_action_seconds"] - 1e-8:
                return self.action, primitive_command(self.action, self.config["linear_speed_m_s"], self.config["angular_speed_rad_s"])
            self.action, self.last_switch = requested, time_s
        return self.action, desired


def select_path_action(state: dict, position: np.ndarray, yaw: float, config: dict) -> tuple[Action, bool]:
    """Follow safe straight segments using separate rotations and signed translation."""
    path = state["path"]
    while state["waypoint"] < len(path) - 1:
        if np.linalg.norm(np.asarray(path[state["waypoint"]]) - position[:2]) >= .065:
            break
        state["waypoint"] += 1
    waypoint = min(state["waypoint"], len(path) - 1)
    delta = np.asarray(path[waypoint]) - position[:2]
    if np.linalg.norm(delta) < .045:
        return Action.PAUSE, True
    bearing_error = wrap(math.atan2(delta[1], delta[0]) - yaw)
    key = (state["mode"], id(path), waypoint)
    if state.get("discrete_segment") != key:
        state["discrete_segment"] = key
        state["discrete_reverse"] = abs(bearing_error) > 2 * math.pi / 3
    reverse = state["discrete_reverse"]
    error = wrap(bearing_error - (math.pi if reverse else 0.))
    if abs(error) > config["heading_deadband_rad"]:
        return (Action.TURN_LEFT if error > 0 else Action.TURN_RIGHT), False
    return (Action.BACKWARD if reverse else Action.FORWARD), False
