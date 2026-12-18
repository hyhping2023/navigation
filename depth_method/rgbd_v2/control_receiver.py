"""Receiver-only imports; exact existing lease and actuator classes.

The equivalence test compares each class AST to its original definition.
Do not tune thresholds here independently of the original receiver.
"""
import math
import numpy as np
from rgbnav.actions import CurvatureExecutor


# Original definition: our_method/rgbnav/motion_lease.py
class CommandLease:
    def __init__(self,epoch,maximum_s):
        if not isinstance(epoch,str) or not epoch or not math.isfinite(maximum_s) or maximum_s<=0.:
            raise ValueError('Invalid command lease')
        self.epoch=epoch;self.maximum_s=float(maximum_s)
        self.last_time=self.last_source=self.expires=-math.inf;self.value=np.zeros(2)

    def clock(self,stamp):
        if not math.isfinite(stamp) or stamp<self.last_time-1e-9:
            self.cancel();raise ValueError('Command receiver clock moved backwards')
        self.last_time=max(self.last_time,float(stamp))

    def cancel(self):
        self.value[:]=0.;self.expires=-math.inf

    def offer(self,packet,stamp):
        self.clock(stamp)
        try:
            source=float(packet['observation_time_s']);duration=float(packet['valid_for_s'])
            value=np.asarray(packet['command_vw'],float)
            valid=(packet['epoch']==self.epoch and value.shape==(2,) and np.isfinite(value).all()
                and math.isfinite(source) and 0.<=source<=stamp+1e-9 and source>self.last_source
                and math.isfinite(duration) and 0.<duration<=self.maximum_s+1e-9
                and stamp<source+duration)
        except (KeyError,TypeError,ValueError):valid=False
        if not valid:return False
        self.value=value.copy();self.last_source=source;self.expires=source+duration
        return True

    def command(self,stamp):
        self.clock(stamp)
        return self.value.copy() if stamp<self.expires else np.zeros(2)


# Original definition: depth_method/rgbdnav/receiver.py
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


# Original definition: depth_method/femto_dev/navigation.py
class FemtoReceiver(CameraReceiver):
    def offer(self,packet,receiver_time_s):
        if packet.get('method_revision')!='rgbd-femto-dev-v1':return False
        if packet.get('stage')==1 and abs(packet['command_vw'][0])>1e-12:return False
        translated=dict(packet,method_revision='rgbd-v1')
        return super().offer(translated,receiver_time_s)


# Original definition: depth_method/femto_dev/stage2_nav3d.py
class Nav3DReceiver(FemtoReceiver):
    """Revision-specific adapter; retain the original lease and actuator checks."""
    def __init__(self,config,epoch):
        super().__init__(config,epoch)
        self.wall_mailbox=None
        if config['development']['stage2_navigation'].get('wall_clock_receiver_guard',False):
            from femto_dev.stage2_execution import ControlMailbox
            self.wall_mailbox=ControlMailbox(epoch,config['execution']['command_lease_s'],
                startup_angular_limit=config['development']['startup']['angular_speed_rad_s'])

    def update_world_version(self,geometry_epoch,map_revision):
        if self.wall_mailbox is not None:self.wall_mailbox.update_world_version(geometry_epoch,map_revision)

    def offer(self, packet, receiver_time_s):
        revision = self.config['development']['stage2_navigation']['revision']
        if packet.get('method_revision') != revision or packet.get('policy_revision') != revision:
            return False
        try:
            command = np.asarray(packet['command_vw'],float)
            if (command.shape != (2,) or not np.isfinite(command).all() or
                    packet['stage'] in (2,3) and
                    not (0 <= command[0] <= .12 and abs(command[1]) <= .4)):
                return False
        except (KeyError,TypeError,ValueError):
            return False
        if self.wall_mailbox is not None and not self.wall_mailbox.offer(packet):return False
        accepted=super().offer(dict(packet,method_revision='rgbd-femto-dev-v1'),receiver_time_s)
        if not accepted and self.wall_mailbox is not None:
            self.wall_mailbox.packet=None;self.lease.cancel()
        return accepted

    def tick(self,time_s,measured_speed_m_s,measured_yaw_rate_rad_s):
        if self.wall_mailbox is not None and not self.wall_mailbox.command().any():self.lease.cancel()
        return super().tick(time_s,measured_speed_m_s,measured_yaw_rate_rad_s)

