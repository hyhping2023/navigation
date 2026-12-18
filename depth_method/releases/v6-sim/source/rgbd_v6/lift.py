"""Timely lift feedback, dynamic optical geometry, and camera-height control."""
from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np

from rgbdnav.contracts import base_from_optical, pose_matrix, project_depth, transform


ANGLE_ASSETS = Path(__file__).resolve().parents[1] / 'assets/v6_shoulder35'


@dataclass(frozen=True)
class LiftProfile:
    low_m: float
    high_m: float
    speed_m_s: float = .03
    target_pitch_deg: float = 20.
    feedback_interval_s: float = .10

    @classmethod
    def for_camera(cls, config):
        low = config['camera']['mount_position_base_m'][2]
        return cls(low_m=low, high_m=low + config['development']['v6_lift_travel_m'])

    def height_reference(self, horizontal_range_m, target_height_m):
        if horizontal_range_m is None or target_height_m is None:
            return self.high_m
        if not (math.isfinite(horizontal_range_m) and horizontal_range_m >= 0
                and math.isfinite(target_height_m)):
            raise ValueError('Target range and height must be finite, and range nonnegative')
        height = target_height_m + horizontal_range_m * math.tan(math.radians(self.target_pitch_deg))
        return float(np.clip(height, self.low_m, self.high_m))

    def next_height(self, measured_height_m, dt, *, target=None, hold=False):
        if not (self.low_m <= measured_height_m <= self.high_m and math.isfinite(dt) and dt >= 0):
            raise ValueError('Invalid measured height or control interval')
        if hold:
            return measured_height_m
        reference = self.height_reference(*(target if target is not None else (None, None)))
        limit = self.speed_m_s * dt
        return float(measured_height_m + np.clip(reference - measured_height_m, -limit, limit))


@dataclass(frozen=True)
class LiftSample:
    time_s: float
    height_m: float


def capture_height(stamp, before, after, profile):
    """Resolve exposure from actual, clock-aligned samples bracketing it."""
    if not (math.isfinite(stamp) and before.time_s <= stamp <= after.time_s
            and after.time_s - before.time_s <= profile.feedback_interval_s
            and profile.low_m <= before.height_m <= profile.high_m
            and profile.low_m <= after.height_m <= profile.high_m):
        raise ValueError('Exposure is missing valid bracketed lift feedback')
    if before.time_s == after.time_s:
        if before.height_m != after.height_m:
            raise ValueError('Lift feedback disagrees at a common timestamp')
        return before.height_m
    weight = (stamp - before.time_s) / (after.time_s - before.time_s)
    return (1. - weight) * before.height_m + weight * after.height_m


def config_for_v6(config):
    from copy import deepcopy
    config = deepcopy(config)
    camera = json.loads((ANGLE_ASSETS / 'camera.json').read_text())
    config['camera']['pitch_down_deg'] = camera['depth_pitch_down_deg']
    config['camera']['mount_position_base_m'] = camera['mount_position_base_m']
    config['development']['rgb']['pitch_down_deg'] = camera['rgb_pitch_down_deg']
    search = json.loads((ANGLE_ASSETS / 'lift.json').read_bytes())['search_optical_height_m']
    config['development']['v6_lift_travel_m'] = search - camera['mount_position_base_m'][2]
    return config


def optical_extrinsic(camera, height_m):
    matrix = base_from_optical(camera)
    matrix[2, 3] = height_m
    return matrix


def base_motion(current_optical_from_previous, previous_extrinsic, current_extrinsic):
    """Convert optical motion to the previous-base-from-current-base transform."""
    return previous_extrinsic @ np.linalg.inv(current_optical_from_previous) @ np.linalg.inv(current_extrinsic)


@dataclass(frozen=True)
class Exposure:
    sequence: int
    depth_time_s: float
    rgb_time_s: float
    depth_height_m: float
    rgb_height_m: float

    @classmethod
    def from_feedback(cls, frame, depth_samples, rgb_samples, profile):
        return cls(frame.sequence, frame.depth_time_s, frame.rgb_time_s,
                   capture_height(frame.depth_time_s, *depth_samples, profile),
                   capture_height(frame.rgb_time_s, *rgb_samples, profile))

    def require_frame(self, frame):
        if (self.sequence, self.depth_time_s, self.rgb_time_s) != (
                frame.sequence, frame.depth_time_s, frame.rgb_time_s):
            raise ValueError('Lift pose belongs to a different RGB-D exposure')

    def depth_to_base(self, camera):
        return optical_extrinsic(camera, self.depth_height_m)

    def rgb_to_base(self, config):
        camera = dict(config['camera'], pitch_down_deg=config['development']['rgb']['pitch_down_deg'])
        return optical_extrinsic(camera, self.rgb_height_m)

    def rays(self, frame, camera, pose, *, stride=1):
        self.require_frame(frame)
        matrix = pose_matrix(pose) @ self.depth_to_base(camera)
        return matrix[:3, 3].copy(), transform(project_depth(frame.depth_m, camera, stride=stride), matrix)
