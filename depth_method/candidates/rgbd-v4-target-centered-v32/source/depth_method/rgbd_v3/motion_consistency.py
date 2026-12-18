"""Execution feedback screens RGB-D proposals; it never supplies a pose.

All integration is over the actual RGB-D reference interval, including rejected
frames. Missing feedback is explicit, not a zero velocity measurement.
"""
from collections import deque
import math
import numpy as np


class MotionEvidence:
    def __init__(self, execution):
        self.execution = execution
        self.samples = deque()

    def record(self, stamp, applied, requested):
        a = np.asarray(applied, float)
        b = np.asarray(requested, float) if requested is not None else np.full(2, np.nan)
        valid = a.shape == b.shape == (2,) and np.isfinite(a).all() and np.isfinite(b).all()
        if self.samples and stamp <= self.samples[-1][0]:
            self.samples.clear()
        self.samples.append((float(stamp), np.maximum(abs(a), abs(b)) if valid else None))
        while len(self.samples) > 1 and stamp-self.samples[1][0] > 3.:
            self.samples.popleft()

    def envelope(self, reference, now):
        rows = list(self.samples)
        start = next((i for i in range(len(rows)-1, -1, -1) if rows[i][0] <= reference+1e-8), None)
        if start is None or not rows or abs(rows[-1][0]-now) > 1e-8:
            return dict(available=False, reason='feedback_interval_missing')
        total = np.zeros(2)
        for (ta, a), (tb, b) in zip(rows[start:], rows[start+1:]):
            dt = tb-max(ta, reference)
            if dt <= 0:
                continue
            if a is None or b is None or tb-ta > self.execution['max_observation_age_s']+1e-8:
                return dict(available=False, reason='feedback_interval_discontinuous')
            # Speed is a plausibility screen, not a localization error bound.
            # Retain acceleration cover while motion/deceleration is present.
            speed = np.maximum(a, b)
            acceleration = np.array([self.execution['linear_acceleration_m_s2'],
                                     self.execution['angular_acceleration_rad_s2']])
            total += speed*dt + .5*acceleration*dt*dt*(speed > 1e-10)
        return dict(available=True, reference_time_s=float(reference), observation_time_s=float(now),
                    translation_m=float(total[0]+.012), yaw_rad=float(total[1]+.025),
                    pose_from_feedback=False, certified_error_bound=False)


def within(fit, envelope):
    if not envelope['available']:
        return False
    rotation, translation = fit[:2]
    return (np.linalg.norm(translation) <= envelope['translation_m']+1e-9 and
            abs(math.atan2(rotation[1, 0], rotation[0, 0])) <= envelope['yaw_rad']+1e-9)
