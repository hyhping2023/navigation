"""Producer-independent control clock for the existing Nav3D receiver.

The sensor adapter must supply observation_wall_monotonic_s at capture in the
same clock domain. Only the control loop calls tick(); producer threads submit
completed packets without owning the actuator lease or expiry clock.
"""
import threading
import time
from femto_dev.stage2_execution import ControlMailbox
from femto_dev.stage2_motion_limits import stage2_linear_limit


class AsyncControlBridge:
    def __init__(self,receiver,epoch,clock=time.monotonic):
        if getattr(receiver,'wall_mailbox',None) is not None:
            raise ValueError('The bridge owns wall-clock admission; use a receiver without its inline wall guard')
        self.receiver=receiver;self.clock=clock;self.lock=threading.RLock()
        self.mailbox=ControlMailbox(epoch,receiver.config['execution']['command_lease_s'],clock=clock,
            startup_angular_limit=receiver.config['development']['startup']['angular_speed_rad_s'],
            stage2_linear_limit=stage2_linear_limit(receiver.config['development'].get('stage2_navigation',{})))
        self.delivered_sequence=-1

    def update_world_version(self,geometry_epoch,map_revision):
        with self.lock:self.mailbox.update_world_version(geometry_epoch,map_revision)

    def submit(self,packet):
        with self.lock:return self.mailbox.offer(packet)

    def tick(self,measured_speed_m_s,measured_yaw_rate_rad_s):
        with self.lock:
            now=self.clock();self.mailbox.command()
            packet=self.mailbox.packet
            if packet is None:
                self.receiver.lease.cancel()
            elif packet['observation_sequence']>self.delivered_sequence:
                translated=dict(packet,observation_time_s=packet['observation_wall_monotonic_s'])
                if not self.receiver.offer(translated,now):self.receiver.lease.cancel()
                self.delivered_sequence=packet['observation_sequence']
            return self.receiver.tick(now,measured_speed_m_s,measured_yaw_rate_rad_s)
