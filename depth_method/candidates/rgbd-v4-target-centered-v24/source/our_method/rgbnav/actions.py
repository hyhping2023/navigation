"""Six-token path execution with physical braking and distinct terminal states."""

from __future__ import annotations

from collections import deque
import math
import numpy as np
from .contracts import Action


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


def action_label(vw, terminal=False):
    """Backward-compatible log label; never the source of continuous commands."""
    v,w=np.asarray(vw,float)
    if terminal:return Action.ARRIVE
    if abs(w)>1e-8:return Action.TURN_LEFT if w>0 else Action.TURN_RIGHT
    if abs(v)>1e-8:return Action.FORWARD if v>0 else Action.BACKWARD
    return Action.PAUSE


class ContinuousExecutor:
    """Validate continuous commands and brake before changing motion axis/sign."""
    def __init__(self,config):
        self.config=config
        self.last_linear_sign=0
        self.last_angular_sign=0

    def step(self,requested,time_s,applied_vw,measured_speed,measured_yaw_rate):
        desired=np.asarray(requested,float)
        applied=np.asarray(applied_vw,float)
        if desired.shape!=(2,) or not np.isfinite(desired).all():raise ValueError("Invalid continuous velocity command")
        if applied.shape!=(2,) or not np.isfinite(applied).all():raise ValueError("Invalid applied velocity")
        if abs(desired[0]*desired[1])>1e-12 or abs(applied[0]*applied[1])>1e-12:
            raise ValueError("Separate rotation and translation are required")
        if (abs(desired[0])>self.config["linear_speed_m_s"]+1e-8 or
            abs(desired[1])>self.config["angular_speed_rad_s"]+1e-8):
            raise ValueError("Continuous command exceeds calibrated speed limit")
        linear=abs(desired[0])>1e-10;angular=abs(desired[1])>1e-10
        reversing_linear=linear and self.last_linear_sign and np.sign(desired[0])!=self.last_linear_sign
        reversing_angular=angular and self.last_angular_sign and np.sign(desired[1])!=self.last_angular_sign
        brake=(angular and (abs(applied[0])>1e-10 or measured_speed>self.config["transition_linear_speed_m_s"])) or (
            linear and (abs(applied[1])>1e-10 or abs(measured_yaw_rate)>self.config["transition_angular_speed_rad_s"])) or (
            reversing_linear and (abs(applied[0])>1e-10 or measured_speed>self.config["transition_linear_speed_m_s"])) or (
            reversing_angular and (abs(applied[1])>1e-10 or abs(measured_yaw_rate)>self.config["transition_angular_speed_rad_s"]))
        if brake:return Action.PAUSE,np.zeros(2)
        if linear:self.last_linear_sign=int(np.sign(desired[0]))
        if angular:self.last_angular_sign=int(np.sign(desired[1]))
        return action_label(desired),desired.copy()


class CurvatureExecutor:
    """Allow simultaneous v/w; retain speed limits and measured reversal braking."""
    def __init__(self,config):
        self.config=config;self.last_linear_sign=0

    def step(self,requested,time_s,applied_vw,measured_speed,measured_yaw_rate):
        desired=np.asarray(requested,float);applied=np.asarray(applied_vw,float)
        if desired.shape!=(2,) or applied.shape!=(2,) or not np.isfinite(desired).all() or not np.isfinite(applied).all():
            raise ValueError("Invalid curved velocity command")
        if abs(desired[0])>self.config["linear_speed_m_s"]+1e-8 or abs(desired[1])>self.config["angular_speed_rad_s"]+1e-8:
            raise ValueError("Curved command exceeds calibrated speed limits")
        sign=int(np.sign(desired[0]))
        reversing=sign and self.last_linear_sign and sign!=self.last_linear_sign
        if reversing and (abs(applied[0])>1e-10 or measured_speed>self.config["transition_linear_speed_m_s"]):
            return Action.PAUSE,np.zeros(2)
        if sign:self.last_linear_sign=sign
        return action_label(desired),desired.copy()

