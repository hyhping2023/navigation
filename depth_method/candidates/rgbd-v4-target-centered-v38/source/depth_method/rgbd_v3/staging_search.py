"""Measured-map handovers throughout the existing bounded entry distance."""
import math
import numpy as np
from rgbdnav.planning import wrap


def candidates(circle, goal, minimum, maximum, settings):
    """Scan each measured facade normal, refining blocked-to-clear boundaries.

    This proposes a transit endpoint only. Neither free entry geometry nor
    target identity follows from a clear circular endpoint.
    """
    goal=np.asarray(goal,float)
    if (goal.shape!=(3,) or not np.isfinite(goal).all() or
            not 0<minimum<=maximum):raise ValueError('Invalid handover search')
    step=settings['step_m'];precision=settings['boundary_refinement_m']
    if not 0<precision<=step:raise ValueError('Invalid handover resolution')
    heading=np.array([math.cos(goal[2]),math.sin(goal[2])])
    tangent=np.array([-heading[1],heading[0]])
    lengths=list(np.arange(minimum,maximum,step))+[maximum]
    result=[];tested=0;blocked=0
    for lateral in settings['lateral_offsets_m']:
        def point(length):
            q=goal.copy();q[:2]+=lateral*tangent-length*heading;return q
        previous=None
        for length in lengths:
            q=point(length);valid=circle.clear(q);tested+=1;blocked+=int(not valid)
            if valid:
                if previous is not None and not previous[1]:
                    lo,hi=previous[0],length
                    while hi-lo>precision:
                        middle=(lo+hi)/2;tested+=1
                        if circle.clear(point(middle)):hi=middle
                        else:lo=middle;blocked+=1
                    if length-hi>1e-9:result.append((float(hi),float(lateral),point(hi)))
                result.append((float(length),float(lateral),q))
            previous=(length,valid)
    return result,dict(endpoint_checks=tested,blocked_endpoints=blocked,clear_endpoints=len(result))


def motion_time(pose, route, entry, settings, include_exit=False):
    """Expected movement time, with original speed limits and measured poses."""
    route=np.asarray(route);entry=np.asarray(entry)
    legs=np.diff(route,axis=0);lengths=np.linalg.norm(legs,axis=1)
    directions=np.arctan2(legs[lengths>1e-9,1],legs[lengths>1e-9,0])
    last=float(pose[2]);turns=0.
    for direction in directions:
        turns+=abs(wrap(direction-last));last=float(direction)
    entry_length=float(np.linalg.norm(np.diff(entry[:,:2],axis=0),axis=1).sum())
    return dict(transit_s=float(lengths.sum())/settings['transit_speed_m_s'],
        transit_turn_s=turns/.4,entry_turn_s=abs(wrap(entry[0,2]-last))/.2,
        entry_s=entry_length/settings['precision_speed_m_s'],
        exit_s=entry_length/settings['exit_speed_m_s'] if include_exit else 0.)
