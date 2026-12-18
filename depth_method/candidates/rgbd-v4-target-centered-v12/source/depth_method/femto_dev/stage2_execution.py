"""Independent monotonic expiry and version checks for a control-loop bridge.

The producer and receiver must share the declared monotonic clock domain.
This does not turn the synchronous simulation runner into a real-time system.
"""
import math
import time
import numpy as np


class ControlMailbox:
    def __init__(self,epoch,lease_s,clock_id='local_monotonic',clock=time.monotonic,startup_angular_limit=.6,stage2_linear_limit=.12):
        self.epoch=epoch;self.lease_s=lease_s;self.clock_id=clock_id;self.clock=clock
        self.version=None;self.packet=None;self.last_sequence=-1;self.last_reason='no_command'
        self.startup_angular_limit=startup_angular_limit
        if not math.isfinite(stage2_linear_limit) or not 0 < stage2_linear_limit <= .15:
            raise ValueError('Stage-two mailbox speed exceeds the actuator contract')
        self.stage2_linear_limit=stage2_linear_limit

    def update_world_version(self,geometry_epoch,map_revision):
        self.version=(int(geometry_epoch),int(map_revision))

    def offer(self,packet):
        now=self.clock()
        try:
            issued=float(packet['observation_wall_monotonic_s']);finished=float(packet['decision_wall_monotonic_s'])
            lease=float(packet['valid_for_s']);sequence=int(packet['observation_sequence'])
            version=(int(packet['geometry_epoch']),int(packet['map_revision']))
            command=np.asarray(packet['command_vw'],float)
            stage=int(packet.get('stage',2))
            linear_limit=.0 if stage==1 else .03 if stage==3 else self.stage2_linear_limit
            angular_limit=self.startup_angular_limit if stage==1 else .2 if stage==3 else .4
            valid=(packet['epoch']==self.epoch and packet['clock_id']==self.clock_id and
                self.version is not None and version==self.version and sequence>self.last_sequence and
                all(math.isfinite(v) for v in [issued,finished,lease,now]) and
                0<lease<=self.lease_s and issued<=finished<=now and now-issued<lease and
                command.shape==(2,) and np.isfinite(command).all() and
                stage in (1,2,3) and 0<=command[0]<=linear_limit and abs(command[1])<=angular_limit and
                (not command.any() or packet['all_early_brakes_certified'] is True))
        except (KeyError,TypeError,ValueError,OverflowError):valid=False
        if not valid:
            self.last_reason='stale_unversioned_or_uncertified_command';return False
        self.packet=dict(packet,command_vw=command.copy());self.last_sequence=sequence
        self.last_reason='current_command';return True

    def command(self):
        if self.packet is None:return np.zeros(2)
        packet=self.packet
        version=(packet['geometry_epoch'],packet['map_revision'])
        if version!=self.version or self.clock()-packet['observation_wall_monotonic_s']>=packet['valid_for_s']:
            self.packet=None;self.last_reason='expired_or_geometry_changed';return np.zeros(2)
        return packet['command_vw'].copy()
