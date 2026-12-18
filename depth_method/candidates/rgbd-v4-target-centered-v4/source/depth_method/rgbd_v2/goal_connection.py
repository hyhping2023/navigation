"""Forward turn/line/turn connection to a task pose, checked on the current map.

This is a search accelerator, not motion authority. It shares the lattice's
soft budget, measured-map horizons and first-command visibility predicate.
"""
import math
from time import perf_counter
import numpy as np
from rgbdnav.planning import advance, wrap


class GoalConnection:
    def __init__(self, start, goal, require_yaw, speed, turn_rate, horizon):
        self.path = [np.asarray(start, float).copy()]
        self.commands = []; self.durations = []; self.elapsed = 0.
        self.steps = []; self.cursor = 0; self.blocker = None; self.failed = False
        delta = np.asarray(goal[:2])-start[:2]; distance = float(np.linalg.norm(delta))
        heading = start[2]
        if distance > 1e-10:
            bearing = math.atan2(delta[1], delta[0])
            self._turn(wrap(bearing-heading), turn_rate)
            self.steps.append(([speed, 0.], min(distance, horizon)/speed))
            heading = bearing
        if require_yaw and distance <= horizon:
            self._turn(wrap(goal[2]-heading), turn_rate)

    def _turn(self, angle, rate):
        if abs(angle) > 1e-10:
            self.steps.append(([0., math.copysign(rate, angle)], abs(angle)/rate))

    def run(self, checker, primitive_s, deadline, minimum_work, predicate):
        work = 0
        while not self.failed and self.cursor < len(self.steps):
            if perf_counter() >= deadline and work >= minimum_work: break
            command, remaining = self.steps[self.cursor]
            duration = min(primitive_s, remaining); pose = self.path[-1]
            # Evaluate the same predicate used by lattice edges, including
            # when the connector's first primitive is an in-place rotation.
            if not self.commands and predicate is not None and not predicate(pose, command, duration):
                self.failed = True; break
            valid, self.blocker = checker.motion(pose, command, duration,
                evaluation_time_s=checker.layers.snapshot.time_s+self.elapsed+duration)
            work += 1
            if not valid: self.failed = True; break
            self.path.append(advance(pose, command, duration))
            self.commands.append(command); self.durations.append(duration)
            self.elapsed += duration; remaining -= duration
            if remaining <= 1e-10: self.cursor += 1
            else: self.steps[self.cursor] = (command, remaining)
        return work

    @property
    def pending(self):
        return not self.failed and self.cursor < len(self.steps)
