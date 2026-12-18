"""Lightweight command receiver; importing it must not load perception."""
import numpy as np
from rgbdnav.receiver import CameraReceiver
from .stage2_execution import ControlMailbox
from .stage2_motion_limits import stage2_linear_limit


class Nav3DReceiver(CameraReceiver):
    """Revision-specific adapter; retain the original lease and actuator checks."""
    def __init__(self,config,epoch):
        super().__init__(config,epoch)
        self.wall_mailbox=None
        if config['development']['stage2_navigation'].get('wall_clock_receiver_guard',False):
            from .stage2_execution import ControlMailbox
            self.wall_mailbox=ControlMailbox(epoch,config['execution']['command_lease_s'],
                startup_angular_limit=config['development']['startup']['angular_speed_rad_s'],
                stage2_linear_limit=stage2_linear_limit(config['development']['stage2_navigation']))

    def update_world_version(self,geometry_epoch,map_revision):
        if self.wall_mailbox is not None:self.wall_mailbox.update_world_version(geometry_epoch,map_revision)

    def offer(self, packet, receiver_time_s):
        revision = self.config['development']['stage2_navigation']['revision']
        if packet.get('method_revision') != revision or packet.get('policy_revision') != revision:
            return False
        try:
            command = np.asarray(packet['command_vw'],float)
            if packet['stage'] == 1 and abs(command[0]) > 1e-12:
                return False
            settings = self.config['development']['stage2_navigation']
            limit = stage2_linear_limit(settings) if packet['stage'] == 2 else .12
            if packet['stage'] == 3 and 'stage2_linear_speed_limit_m_s' in settings:
                limit = .03
            if (command.shape != (2,) or not np.isfinite(command).all() or
                    packet['stage'] in (2,3) and
                    not (0 <= command[0] <= limit and abs(command[1]) <= .4)):
                return False
        except (KeyError,TypeError,ValueError):
            return False
        if self.wall_mailbox is not None and not self.wall_mailbox.offer(packet):return False
        accepted=super().offer(dict(packet,method_revision='rgbd-v1'),receiver_time_s)
        if not accepted and self.wall_mailbox is not None:
            self.wall_mailbox.packet=None;self.lease.cancel()
        return accepted

    def tick(self,time_s,measured_speed_m_s,measured_yaw_rate_rad_s):
        if self.wall_mailbox is not None and not self.wall_mailbox.command().any():self.lease.cancel()
        return super().tick(time_s,measured_speed_m_s,measured_yaw_rate_rad_s)

