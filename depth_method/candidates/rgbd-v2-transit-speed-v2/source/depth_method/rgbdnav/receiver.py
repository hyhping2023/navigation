"""Run this receiver in the robot's independent 30 Hz actuator loop.

Inference must never own the expiry clock. Wheel feedback is local execution
feedback, not a localization input to the camera policy.
"""
import numpy as np
from rgbnav.motion_lease import CommandLease
from rgbnav.actions import CurvatureExecutor


class CameraReceiver:
    def __init__(self, config, epoch):
        self.config = config; self.lease = CommandLease(epoch, config['execution']['command_lease_s'])
        self.executor = CurvatureExecutor(config['execution']); self.applied = np.zeros(2)
        self.last_tick = None

    def offer(self, packet, receiver_time_s):
        c = self.config['execution']
        try:
            v, w = np.asarray(packet['command_vw'], float)
            valid = (packet['method_revision'] == 'rgbd-v1' and packet['lidar_used'] is False and
                packet['oracle_used'] is False and packet['stage'] in (1, 2, 3) and
                abs(v) <= c['linear_speed_m_s'] and abs(w) <= c['angular_speed_rad_s'] and
                (v >= 0 or packet['stage'] == 1))
        except (KeyError, TypeError, ValueError): valid = False
        return bool(valid and self.lease.offer(packet, receiver_time_s))

    def tick(self, time_s, measured_speed_m_s, measured_yaw_rate_rad_s):
        if self.last_tick is not None and time_s <= self.last_tick:
            self.lease.cancel(); raise ValueError('Receiver ticks must increase')
        if self.last_tick is not None and time_s-self.last_tick < 1/self.config['execution']['control_hz']-1e-6:
            raise ValueError('Actuator ramp may run at most at the certified control rate')
        self.last_tick = time_s
        _, desired = self.executor.step(self.lease.command(time_s), time_s, self.applied,
                                        measured_speed_m_s, measured_yaw_rate_rad_s)
        delta = np.asarray(self.config['execution']['max_command_delta_per_control'])
        self.applied += np.clip(desired-self.applied, -delta, delta)
        return self.applied.copy()

    @staticmethod
    def wheel_rates(command):
        v, w = command; radius = .06493695735931398; track = .3260039520263672
        return np.array([(v-w*track/2)/radius, (v+w*track/2)/radius])
