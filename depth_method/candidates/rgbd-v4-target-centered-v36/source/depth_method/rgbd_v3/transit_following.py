"""Explicit stopped alignment and bounded forward clearance connectors."""
import math
import numpy as np
from rgbdnav.planning import wrap


def speed_cap(clearance,maximum,settings):
    if clearance<settings['slow_below_m']:return min(maximum,.04)
    if clearance<settings['medium_below_m']:return min(maximum,.08)
    return maximum


class ClearanceConnector:
    def __init__(self,point,settings):
        self.point=np.asarray(point,float)[:2].copy()
        self.settings=settings;self.phase='brake'

    def command(self,pose,stopped,clearance,reserve):
        delta=self.point-np.asarray(pose)[:2];distance=float(np.linalg.norm(delta))
        if distance<=self.settings['position_tolerance_m'] and clearance>=reserve:
            return np.zeros(2),bool(stopped)
        error=wrap(math.atan2(delta[1],delta[0])-pose[2])
        if self.phase=='brake':
            if not stopped:return np.zeros(2),False
            self.phase='align'
        if self.phase=='advance' and abs(error)>self.settings['realign_yaw_rad']:
            self.phase='brake';return np.zeros(2),False
        if self.phase=='align':
            if abs(error)>self.settings['alignment_yaw_rad']:
                # Policy requires the original continuous stopped pivot reference.
                return np.array([0.,np.clip(1.5*error,-.4,.4)]),False
            if not stopped:return np.zeros(2),False
            self.phase='advance'
        # Near-zero extra clearance can reject the fixed .04 m/s connector at
        # its very first inter-sample cover. Lower only the requested velocity;
        # the original circle, lease, early brakes and clearance gain still veto.
        cover_speed=max(0.,clearance)*self.settings.get('control_hz',30)
        return np.array([min(.04,max(.008,.7*distance),cover_speed),np.clip(1.5*error,-.15,.15)]),False
