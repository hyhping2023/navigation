"""Bounded axis-region candidates; reachability is decided by the SE2 planner.

No scene anchors or reference endpoints are inputs. Lateral offsets stay
inside the original centering tolerance; every motion still needs the full
footprint, known-space, braking and terminal-turn checks.
"""
import math
import numpy as np
from .curvature_map import ArcChecker


def axis_region_candidates(grid,front,settings,alignment,station_validator):
    lo,hi=min(settings['standoffs_m']),max(settings['standoffs_m'])
    count=max(2,int(math.ceil((hi-lo)/(grid.resolution*.5)))+1)
    distances=np.unique(np.r_[settings['standoffs_m'],np.linspace(lo,hi,count)])
    lateral=min(.02,alignment['lateral_tolerance_m']*.5)
    normal=np.asarray(front['normal_xy']);tangent=np.array([-normal[1],normal[0]])
    center=np.asarray(front['center_xy']);yaw=math.atan2(-normal[1],-normal[0])
    rows=[]
    for distance in distances:
        for offset in (0.,-lateral,lateral):
            rows.append(np.r_[center+distance*normal+offset*tangent,yaw,
                2.*(distance-lo)+4.*abs(offset)])
    rows=np.asarray(rows);checker=ArcChecker(grid)
    valid=checker.batch_poses(rows[:,:3])
    rejected=dict(footprint=int((~valid).sum()),final_turn=0)
    accepted=[]
    for row in rows[valid]:
        if station_validator(row[:3]):accepted.append(row)
        else:rejected['final_turn']+=1
    return np.asarray(accepted,float).reshape(-1,4),rejected
