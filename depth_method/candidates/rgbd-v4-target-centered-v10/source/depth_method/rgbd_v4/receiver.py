"""One actuator owner; signed motion is restricted to certified v3 exits."""
import numpy as np
from rgbdnav.receiver import CameraReceiver
from .configuration import validate
from . import REVISION


class V4Receiver(CameraReceiver):
    def __init__(self,config,epoch):
        self.v4=validate(config)
        self.v3=config['development']['stage2_navigation']['v3']
        super().__init__(config,epoch)

    def offer(self,packet,receiver_time_s):
        try:
            command=np.asarray(packet['command_vw'],float)
            stage=packet['stage']; phase=packet['v4']['phase']
            limit=0. if stage==1 else self.v3['transit_speed_m_s'] if stage==2 else self.v3['precision_speed_m_s']
            angular=self.config['development']['startup']['angular_speed_rad_s'] if stage==1 else .4 if stage==2 else .2
            signed=(command.shape==(2,) and np.isfinite(command).all() and abs(command[0])<=limit+1e-10 and abs(command[1])<=angular+1e-10)
            reverse=(stage==3 and phase=='exit' and packet['v4'].get('exit_authorized') is True
                     and isinstance(packet['v4'].get('trajectory_id'),str) and len(packet['v4']['trajectory_id'])==64
                     and 0<=packet['v4']['exit_remaining_m']<=self.v3['maximum_exit_distance_m']
                     and abs(command[0])<=self.v3['exit_speed_m_s'])
            valid=(signed and stage in (1,2,3) and packet['method_revision']==self.v4['revision']
                   and packet['policy_revision']==self.v4['revision'] and packet['lidar_used'] is False and packet['oracle_used'] is False
                   and (command[0]>=0 or reverse) and (not command.any() or packet['all_early_brakes_certified'] is True))
        except (KeyError,TypeError,ValueError,IndexError):
            valid=False
        if not valid:
            self.lease.cancel();return False
        return self.lease.offer(packet,receiver_time_s)
