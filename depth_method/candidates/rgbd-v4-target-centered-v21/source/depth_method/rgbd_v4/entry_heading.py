"""A feasible heading proposal changes neither target identity nor free space."""
import math
import numpy as np
from rgbdnav.planning import wrap


def shared_entry_heading(target,pose,length,stamp,normal_yaw,front_tolerance,center_tolerance):
    pose=np.asarray(pose,float)
    if pose.shape!=(3,) or not np.isfinite(pose).all() or not math.isfinite(length) or length<0:
        return None
    live=target.live(pose,stamp)
    candidates=[normal_yaw]
    if math.isfinite(live.get('centering_yaw_error_rad',math.inf)):
        candidates.append(pose[2]+live['centering_yaw_error_rad'])
    options=[]
    for yaw in candidates:
        if not math.isfinite(yaw):continue
        front_error=wrap(yaw-normal_yaw)
        if abs(front_error)>front_tolerance:continue
        facing=pose.copy();facing[2]=wrap(yaw)
        endpoint=facing+np.array([length*math.cos(yaw),length*math.sin(yaw),0.])
        now=target.live(facing,stamp);end=target.live(endpoint,stamp)
        errors=[now.get('center_error',math.inf),end.get('center_error',math.inf)]
        if not all(math.isfinite(x) and abs(x)<=center_tolerance for x in errors):continue
        options.append(dict(heading_rad=float(facing[2]),front_error_rad=float(front_error),
            current_center_error=float(errors[0]),endpoint_center_error=float(errors[1]),
            rotation_rad=float(wrap(facing[2]-pose[2]))))
    return min(options,key=lambda p:abs(p['rotation_rad'])) if options else None
