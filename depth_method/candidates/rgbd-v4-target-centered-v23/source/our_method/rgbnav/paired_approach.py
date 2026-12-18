"""Joint docking: reach a checked entry pose, then approach on axis.

Every final candidate is paired with an executable known-free entrance. The
camera-facing turn happens before the tight final corridor. No new arrival
predicate, map clearing or reduced footprint margin is introduced.
"""
import math,time
import numpy as np
from .arc_planner import checked_arc_prefix,ArcPlanner
from .checked_connections import checked_inspection_connection
from .curvature_map import ArcChecker
from .clearance_recovery import RecoveryChecker as KnownSpaceChecker


def paired_route(grid,pose,front,goals,terminal_validator,*,budget_s=1.5):
    started=time.perf_counter();normal=np.asarray(front['normal_xy']);pairs=[];corridors=[];ends=[]
    known=KnownSpaceChecker(grid)
    lengths=grid.config.get('docking_transitions',{}).get('adaptive_entry_distances_m',(.30,.50,.70))
    if not lengths or any(not np.isfinite(v) or not .08<=v<=.70 for v in lengths):
        raise ValueError('Entry distances must be finite and inside0.08..0.70m')
    for goal in goals:
        for length in lengths:
            entry=np.r_[goal[:2]+length*normal,goal[2]]
            pairs.append((np.r_[entry,goal[3]+.1*length],goal.copy(),length))
            count=max(2,int(math.ceil(length/(grid.resolution*.4)))+1)
            corridors.append(np.column_stack((np.linspace(entry[:2],goal[:2],count),np.full(count,goal[2]))))
            ends.append(count)
    if not pairs:return None,dict(reason='no_checked_entry_final_pair',wall_s=time.perf_counter()-started)
    valid=known.batch_poses(np.vstack(corridors),require_known=True)
    cuts=np.r_[0,np.cumsum(ends)]
    pairs=[pair for i,pair in enumerate(pairs) if valid[cuts[i]:cuts[i+1]].all()]
    if not pairs:return None,dict(reason='no_known_free_entry_final_corridor',wall_s=time.perf_counter()-started)
    if time.perf_counter()-started>=budget_s:
        return None,dict(reason='pair_construction_budget',pairs=len(pairs),wall_s=time.perf_counter()-started)
    entries=np.array([pair[0] for pair in pairs])
    route=checked_inspection_connection(grid,pose,entries)
    if route is None:
        remaining=budget_s-(time.perf_counter()-started)
        if remaining<=0.:return None,dict(reason='pair_construction_budget',pairs=len(pairs),wall_s=time.perf_counter()-started)
        path,complete,info,selected=ArcPlanner(grid.config).plan(grid,pose,entries,
            require_goal_turn=False,precise=True,retain_goal_rotation=True,budget_s=remaining,
            goal_turn_validator=lambda q,yaw:actual_turn_clear(known,q,yaw))
        if not complete:return None,dict(reason='entry_route_incomplete',pairs=len(pairs),search=info,wall_s=time.perf_counter()-started)
        route=(path,complete,info,selected)
    path,complete,info,selected=route
    distances=np.linalg.norm(entries[:,:2]-selected[:2],axis=1)
    order=np.argsort(distances+abs(np.arctan2(np.sin(entries[:,2]-selected[2]),np.cos(entries[:,2]-selected[2]))))
    for index in order:
        if distances[index]>.026:break
        entry,goal,length=pairs[index]
        final=np.r_[selected[:2]-length*normal,front['heading_rad']]
        offset=final[:2]-front['center_xy'];tangent=np.array([-normal[1],normal[0]])
        distance=float(offset@normal)
        cfg=grid.config
        if (abs(offset@tangent)>cfg['front_alignment']['lateral_tolerance_m']
                or distance<min(cfg['axis_docking']['standoffs_m'])-1e-8
                or distance>max(cfg['axis_docking']['standoffs_m'])+1e-8):continue
        if not terminal_validator(final,final[2]):continue
        if not known.motion(path[-1],[length,0.],1.):continue
        result=np.vstack((path,final))
        checked,rejected=checked_arc_prefix(known,result)
        if rejected is not None:continue
        if time.perf_counter()-started>budget_s:
            return None,dict(reason='complete_route_over_budget',pairs=len(pairs),wall_s=time.perf_counter()-started)
        return (checked,final),dict(reason='checked_entry_and_final_axis_route',pairs=len(pairs),
            wall_s=time.perf_counter()-started,entry=path[-1].tolist(),final=final.tolist(),
            approach_length_m=length,all_edges_known_and_swept=True,
            reduced_footprint_margin=False,entry_distances_m=list(lengths),search=info)
    return None,dict(reason='actual_entry_final_connector_invalid',pairs=len(pairs),wall_s=time.perf_counter()-started)


def actual_turn_clear(checker,pose,yaw):
    delta=math.atan2(math.sin(yaw-pose[2]),math.cos(yaw-pose[2]))
    return checker.motion(pose,[0.,delta],1.)
