"""Plan an actual entrance and its final approach as one checked trajectory."""
import math
import time
import numpy as np

from .arc_planner import ArcPlanner,checked_arc_prefix
from .checked_connections import checked_inspection_connection
from .clearance_recovery import RecoveryChecker
from .waypoint_navigator import wrap


def joint_docking_route(grid,pose,front,goals,*,budget_s,lateral_limit_m,checker_factory=None):
    factory=checker_factory or RecoveryChecker
    started=time.perf_counter();checker=factory(grid);normal=np.asarray(front['normal_xy'])
    tangent=np.array([-normal[1],normal[0]]);center=np.asarray(front['center_xy'])
    settings=grid.config['axis_docking'];lo,hi=min(settings['standoffs_m']),max(settings['standoffs_m'])
    pairs=[];denials={};admitted=[]
    # A direct terminal pose is useful when it is already approachable. Longer
    # entrances let the robot finish a turn before entering a narrow corridor.
    for goal in goals:
        for length in (0.,.10,.25,.50):
            entry=np.r_[goal[:2]+length*normal,front['heading_rad'],goal[3]+.1*length]
            if not checker.batch_poses([entry[:3]],require_known=True).all():continue
            if length and not checker.motion(entry[:3],[length,0.],1.):continue
            pairs.append((entry,goal,length))
    if not pairs:return np.empty((0,3)),False,dict(reason='no_known_joint_docking_pair'),None
    entries=np.asarray([p[0] for p in pairs])
    def deny(reason):denials[reason]=denials.get(reason,0)+1
    def accept(actual,candidate):
        match=np.flatnonzero(np.max(abs(entries[:,:3]-candidate[:3]),axis=1)<1e-8)
        for index in match:
            entry,goal,length=pairs[index];oriented=np.r_[actual[:2],entry[2]]
            final=np.r_[actual[:2]-length*normal,entry[2]]
            offset=final[:2]-center;distance=float(offset@normal)
            if abs(offset@tangent)>lateral_limit_m or not lo-.025<=distance<=hi+.025:
                deny('actual_final_outside_goal_region');continue
            if not checker.motion(actual,[0.,wrap(entry[2]-actual[2])],1.):
                deny('actual_entrance_turn_blocked');continue
            if length and not checker.motion(oriented,[length,0.],1.):
                deny('actual_final_connector_blocked');continue
            if not checker.motion(final,[0.,wrap(goal[2]-final[2])],1.):
                deny('actual_final_turn_blocked');continue
            admitted.append((actual.copy(),entry.copy(),goal.copy(),float(length),final))
            return True
        return False
    route=checked_inspection_connection(grid,pose,entries,checker_factory=factory)
    if route is not None:
        path,complete,info,selected=route
        matching=entries[np.argmin(np.linalg.norm(entries[:,:2]-selected[:2],axis=1))]
        if not accept(path[-1],matching):route=None
    if route is None:
        remaining=max(.01,budget_s-(time.perf_counter()-started))
        path,complete,info,selected=ArcPlanner(grid.config).plan(grid,pose,entries,
            require_goal_turn=False,precise=True,retain_goal_rotation=True,budget_s=remaining,
            goal_admission=accept,checker_factory=factory,
            goal_turn_validator=lambda q,yaw:checker.motion(q,[0.,wrap(yaw-q[2])],1.))
    if complete and admitted:
        _,entry,goal,length,final=admitted[-1]
        path=np.vstack((path,final)) if length else path
        if abs(wrap(goal[2]-path[-1,2]))>1e-8:path=np.vstack((path,np.r_[path[-1,:2],goal[2]]))
        path,rejected=checked_arc_prefix(checker,path)
        if rejected is not None:complete=False;selected=None
        else:selected=path[-1].copy()
    else:complete=False
    info=dict(info,planner='joint_actual_entrance_and_docking',complete=bool(complete),
        joint_pairs=len(pairs),actual_entrance_rejections=denials,
        full_sweep_checked=True,ordinary_margin_m=grid.motion_margin,planning_margin_m=checker.margin,
        planning_wall_s=time.perf_counter()-started,
        reason='joint_docking_route_found' if complete else 'joint_docking_progress_prefix')
    return path,bool(complete),info,selected
