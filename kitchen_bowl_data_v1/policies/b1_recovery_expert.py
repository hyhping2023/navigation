"""B1 recovery-data generator.

Two fully automatic recovery scenarios built on the reviewed B1 scripted
expert.  Both end with the *unmodified* expert action sequence, so the final
grasp/placement quality matches the baseline expert; only the history differs.

  B1_RECOVERY_MODE=redock
      The base deliberately docks at an offset pose (+/-x cm, yaw degrees),
      pauses, then re-docks accurately and performs the normal B1 sequence.
      The episode is a genuine "mis-dock -> correct -> succeed" recovery.

  B1_RECOVERY_MODE=regrasp
      The arm performs one complete approach + close + lift at a laterally
      offset grasp pose (closing on air, the bowl is untouched), retracts,
      then performs the normal B1 sequence.

Only episodes whose final score is 2/2 are kept as recovery demonstrations.
"""
import math
import os

import numpy as np

from policies.b1_expert_variants import Reference

MODE = os.environ.get("B1_RECOVERY_MODE", "redock")
NORMAL = ["reach_bowl", "grip", "lift", "place_table", "release", "retract"]


class RecoveryReference(Reference):
    def __init__(self, obs):
        super().__init__(obs)
        self.phase = 0
        self.correct_goal = dict(self.goal)
        self.hold = 0
        if MODE == "redock":
            rng = np.random.default_rng(self.seed + 7919)
            d = 1.0 if rng.random() < 0.5 else -1.0
            self.wrong_goal = {
                "xy": [self.correct_goal["xy"][0] + d * float(rng.uniform(0.030, 0.055)),
                       self.correct_goal["xy"][1] + d * float(rng.uniform(0.015, 0.035))],
                "yaw_deg": self.correct_goal["yaw_deg"] + d * float(rng.uniform(5.0, 9.0)),
            }
            self.goal = dict(self.wrong_goal)
            self.desired_yaw = math.radians(self.goal["yaw_deg"])
        elif MODE == "regrasp":
            rng = np.random.default_rng(self.seed + 104729)
            d = 1.0 if rng.random() < 0.5 else -1.0
            angle = np.deg2rad(27.0)
            from kitchen_eval.pilot_actions import _fit, _orientation
            orient = _orientation([1.0, 0.0, 0.0], [0.0, -np.sin(angle), -np.cos(angle)])
            nominal = dict(self.goal)
            self._good_grasp = self.arm.poses["grasp"].copy()
            self._good_rise = self.arm.poses["rise"].copy()
            # Close the jaws ~10 cm above the bowl, offset laterally. The
            # aborted attempt is a clean miss and must not touch the stack.
            self.miss = _fit(self.left, nominal,
                             [1.630 + d * float(rng.uniform(0.020, 0.034)),
                              0.932 + d * float(rng.uniform(0.010, 0.020)),
                              0.960],
                             orient, self.arm.poses["grasp"])
            self.arm.poses["grasp"] = self.miss
            self.arm.poses["rise"] = self.miss
            # Never issue "lift" during the aborted attempt: the parent uses
            # the first "lift" to start the base carry blend, and starting it
            # early would misalign the later place_table target.
            self.commands = self._sequence(
                ["reach_bowl", "grip", "release", "retract"] + NORMAL)
        else:
            raise ValueError("unknown B1_RECOVERY_MODE " + MODE)

    def _sequence(self, names):
        for i, name in enumerate(names):
            if i == 4 and MODE == "regrasp":
                # The aborted attempt is over: restore the calibrated poses so
                # the second attempt is the unmodified expert grasp.
                self.arm.poses["grasp"] = self._good_grasp
                self.arm.poses["rise"] = self._good_rise
            yield name

    def _restore(self):
        self.phase = 1
        self.goal = dict(self.correct_goal)
        self.desired_yaw = math.radians(self.goal["yaw_deg"])
        self.nav = 0
        self.waypoints = []
        self.cmd = None
        self.elapsed = 0
        self.integral = np.zeros(2)
        self.prev = self.tucked.copy()
        self.commands = iter(NORMAL)

    def action(self, obs):
        if MODE == "redock":
            if self.phase == 0 and self.nav >= 2:
                self._restore()
                self.hold = 8  # brief settle at the wrong dock
                return {"joints": self.tucked.tolist(), "base_velocity": [0.0, 0.0, 0.0]}
            if self.hold:
                self.hold -= 1
                return {"joints": self.tucked.tolist(), "base_velocity": [0.0, 0.0, 0.0]}
        return super().action(obs)


_instance = None


def act(obs):
    global _instance
    if obs.get("reset") or _instance is None:
        _instance = RecoveryReference(obs)
    return _instance.action(obs)
