"""Local wheel/gyro dead reckoning, before RGB-D correction is implemented.

This estimate cannot certify slip-free motion or authorize collision avoidance.
Its local origin is arbitrary; simulator poses and motion commands are not inputs.
"""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class MotionMeasurement:
    time_s: float
    left_position_rad: float
    right_position_rad: float
    gyro_z_rad_s: float


@dataclass(frozen=True)
class LocalPose:
    time_s: float
    x_m: float
    y_m: float
    yaw_rad: float
    signed_path_m: float


class WheelImuOdometry:
    def __init__(self, wheel_radius_m: float, gyro_bias_rad_s: float, maximum_gap_s: float):
        if not all(math.isfinite(x) for x in [wheel_radius_m, gyro_bias_rad_s, maximum_gap_s]):
            raise ValueError("nonfinite_calibration")
        if wheel_radius_m <= 0 or maximum_gap_s <= 0:
            raise ValueError("invalid_calibration")
        self.radius = wheel_radius_m
        self.bias = gyro_bias_rad_s
        self.maximum_gap = maximum_gap_s
        self.previous = None
        self.pose = None

    def update(self, measurement: MotionMeasurement) -> LocalPose:
        if not all(math.isfinite(x) for x in [measurement.time_s, measurement.left_position_rad,
                    measurement.right_position_rad, measurement.gyro_z_rad_s]):
            raise ValueError("invalid_motion_measurement")
        if self.previous is None:
            self.previous = measurement
            self.pose = LocalPose(measurement.time_s, 0., 0., 0., 0.)
            return self.pose
        dt = measurement.time_s-self.previous.time_s
        if not 0 < dt <= self.maximum_gap:
            raise ValueError("out_of_order_or_stale_motion_measurement")
        ds = self.radius/2 * (measurement.left_position_rad-self.previous.left_position_rad
                             +measurement.right_position_rad-self.previous.right_position_rad)
        # The runtime gyro sample describes the most recently completed physics interval.
        da = (measurement.gyro_z_rad_s-self.bias)*dt
        arc = math.sin(da/2)/(da/2) if abs(da)>1e-9 else 1.
        mid = self.pose.yaw_rad+da/2
        self.pose = LocalPose(measurement.time_s, self.pose.x_m+ds*arc*math.cos(mid),
            self.pose.y_m+ds*arc*math.sin(mid), self.pose.yaw_rad+da, self.pose.signed_path_m+ds)
        self.previous = measurement
        return self.pose
