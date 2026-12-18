"""One actuator owner; certified exits and explicit v18 short stage-two reverse."""
import math
import numpy as np
from rgbdnav.receiver import CameraReceiver
from .configuration import validate
from . import REVISION


class V4Receiver(CameraReceiver):
    def __init__(self,config,epoch):
        self.config=config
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
            if self.config['development']['stage2_navigation']['revision'] in ('rgbd-v4-target-centered-dev-v18','rgbd-v4-target-centered-dev-v19','rgbd-v4-target-centered-dev-v20','rgbd-v4-target-centered-dev-v21','rgbd-v4-target-centered-dev-v22','rgbd-v4-target-centered-dev-v23','rgbd-v4-target-centered-dev-v24','rgbd-v4-target-centered-dev-v25','rgbd-v4-target-centered-dev-v26','rgbd-v4-target-centered-dev-v27','rgbd-v4-target-centered-dev-v29','rgbd-v4-target-centered-dev-v30','rgbd-v4-target-centered-dev-v31','rgbd-v4-target-centered-dev-v32','rgbd-v4-target-centered-dev-v33','rgbd-v4-target-centered-dev-v34','rgbd-v4-target-centered-dev-v35','rgbd-v4-target-centered-dev-v36','rgbd-v4-target-centered-dev-v37','rgbd-v4-target-centered-dev-v38') and stage==2:
                route=packet['v4'].get('stage2_reverse',{})
                reverse=bool(route.get('active') is True and
                    math.isfinite(route.get('path_length_m',math.inf)) and
                    0<route.get('path_length_m',math.inf)<=self.v4['maximum_local_entry_m'] and
                    abs(command[0])<=self.v3['exploration_speed_m_s'])
            valid=(signed and stage in (1,2,3) and packet['method_revision']==self.v4['revision']
                   and packet['policy_revision']==self.v4['revision'] and packet['lidar_used'] is False and packet['oracle_used'] is False
                   and (command[0]>=0 or reverse) and (not command.any() or packet['all_early_brakes_certified'] is True))
        except (KeyError,TypeError,ValueError,IndexError):
            valid=False
        if not valid:
            self.lease.cancel();return False
        return self.lease.offer(packet,receiver_time_s)
