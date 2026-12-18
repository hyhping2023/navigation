"""Time-ranked exact arc proposals; certification remains with the C1 checker."""
import math
import time

import numpy as np

from .arc_planner import checked_arc_prefix
from .curvature_map import advance
from .waypoint_navigator import wrap


def twist(a,b):
    angle=wrap(b[2]-a[2]);heading=a[2]+angle/2
    distance=float((b[:2]-a[:2])@[math.cos(heading),math.sin(heading)]) / np.sinc(angle/(2*np.pi))
    return float(distance),float(angle)


def compress(path):
    result=[np.asarray(path[0],float)]
    for endpoint in path[1:]:
        if len(result)>1:
            d1,a1=twist(*result[-2:]);d2,a2=twist(result[-1],endpoint)
            if (abs(d1)+abs(d2)<1e-8 and a1*a2>0. or
                    d1*d2>0. and abs(a1/d1-a2/d2)<1e-7):
                result[-1]=endpoint;continue
        result.append(endpoint)
    return np.asarray(result)


def route_metrics(path,initial_direction=0):
    distance=reverse=seconds=0.;blocks=0;direction=initial_direction;turns=0
    for a,b in zip(path[:-1],path[1:]):
        d,w=twist(a,b);distance+=abs(d);reverse+=max(0.,-d)
        if abs(d)<1e-8:
            seconds+=abs(w)/.60+.65;turns+=1;continue
        sign=int(np.sign(d));blocks+=int(sign<0 and direction>=0)
        seconds+=max(abs(d)/(.08 if sign>0 else .06),abs(w)/.30)+.12
        if direction and direction!=sign:seconds+=.4
        direction=sign
    return dict(distance=distance,reverse=reverse,reverse_actions=blocks,
                seconds=seconds,pure_turns=turns)


def arc_to_point(pose,point):
    delta=point-pose[:2]
    angle=wrap(2.*(math.atan2(delta[1],delta[0])-pose[2]))
    heading=pose[2]+angle/2
    distance=float(delta@[math.cos(heading),math.sin(heading)])/np.sinc(angle/(2*np.pi))
    return advance(pose,[distance,angle],1.)


def biarc(a,b,middle_heading):
    first=wrap(middle_heading-a[2]);second=wrap(b[2]-middle_heading)
    u=np.sinc(first/(2*np.pi))*np.array([math.cos(a[2]+first/2),math.sin(a[2]+first/2)])
    v=np.sinc(second/(2*np.pi))*np.array([math.cos(middle_heading+second/2),math.sin(middle_heading+second/2)])
    basis=np.column_stack((u,v))
    if abs(np.linalg.det(basis))<.03:return None
    distances=np.linalg.solve(basis,b[:2]-a[:2])
    if np.abs(distances).sum()>.6 or np.abs(distances).min()<.005:return None
    middle=advance(a,[distances[0],first],1.)
    end=advance(middle,[distances[1],second],1.)
    if np.linalg.norm(end[:2]-b[:2])>1e-7:return None
    return middle,end


def shorten(checker,path,goals,distance_left,reverse_left,reverse_actions_left,initial_direction,
            *,maximum_wall_s=10.,maximum_checks=96):
    """Bounded proposal search, never a proof that no shorter route exists."""
    began=time.monotonic();original=route_metrics(path,initial_direction)
    best=compress(path);checked=0;accepted=0
    for iteration in range(3):
        if time.monotonic()-began>=maximum_wall_s:break
        baseline=route_metrics(best,initial_direction)['seconds'];proposals=[]
        def offer(candidate):
            candidate=compress(candidate);m=route_metrics(candidate,initial_direction)
            if (m['seconds']>=baseline-.10 or m['distance']>distance_left+1e-9
                    or m['reverse']>reverse_left+1e-9 or m['reverse_actions']>reverse_actions_left):return
            proposals.append((m['seconds'],candidate))
        # Free arrival yaw allows a single continuous arc to any certified site.
        for i,a in enumerate(best[:-1]):
            for goal in goals:
                offer(np.vstack((best[:i+1],arc_to_point(a,goal))))
        # Two exact signed arcs replace several small stop/turn edges while
        # preserving the endpoint pose and the remaining checked path.
        for i,a in enumerate(best[:-2]):
            for j in range(i+2,len(best)):
                b=best[j]
                for delta in (-1.2,-.9,-.6,-.3,0.,.3,.6,.9,1.2):
                    pair=biarc(a,b,a[2]+delta)
                    if pair is not None:offer(np.vstack((best[:i+1],pair,best[j+1:])))
        found=False
        for _,candidate in sorted(proposals,key=lambda item:item[0]):
            if checked>=maximum_checks or time.monotonic()-began>maximum_wall_s:break
            checked+=1
            if checked_arc_prefix(checker,candidate)[1] is not None:continue
            # These endpoints come from already certified goals or the
            # original certified endpoint, without substituting a raster point.
            best=candidate;accepted+=1;found=True;break
        if not found:break
    metrics=route_metrics(best,initial_direction)
    return best,dict(shortcut_candidates_checked=checked,accepted_shortcuts=accepted,
        shortcut_wall_s=time.monotonic()-began,original_estimated_execution_s=original['seconds'],
        original_pure_turns=original['pure_turns'],pure_turns=metrics['pure_turns'])
