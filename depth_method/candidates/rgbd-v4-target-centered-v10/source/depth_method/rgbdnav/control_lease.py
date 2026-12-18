"""Depth-side command expiry; conforms to the unchanged shared receiver lease."""
import math
import numpy as np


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

