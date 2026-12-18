"""Bound the angular gap between RGB queries without queueing old frames."""
import math


def detection_due(settings,time_s,last_time,yaw,last_yaw):
    elapsed=time_s-last_time
    if elapsed<settings.get('minimum_period_s',0.)-1e-8:return False
    if elapsed>=settings['period_s']-1e-8:return True
    angle=settings.get('sweep_yaw_rad',0.)
    return bool(angle>0. and last_yaw is not None
        and abs(math.atan2(math.sin(yaw-last_yaw),math.cos(yaw-last_yaw)))>=angle-1e-8)
