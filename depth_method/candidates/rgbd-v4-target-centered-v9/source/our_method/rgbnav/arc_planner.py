"""Hybrid search with forward/reverse circular arcs and full rectangular sweeps."""
import heapq
import math
import time
import numpy as np
from .curvature_map import ArcChecker,advance


def terminal_translation_pose(nodes, index):
    """Arrival before a terminal in-place turn, not its already-rotated tail."""
    endpoint = nodes[index][0]
    while nodes[index][1] >= 0:
        parent = nodes[index][1]
        if np.linalg.norm(nodes[parent][0][:2]-endpoint[:2]) > 1e-8:
            break
        index = parent
    return nodes[index][0]


def checked_arc_prefix(checker, path):
    """Check saved edges with the same parametrization used by replay audits."""
    for index, (a, b) in enumerate(zip(path[:-1], path[1:])):
        angle=math.atan2(math.sin(b[2]-a[2]),math.cos(b[2]-a[2]))
        direction=np.array([math.cos(a[2]+angle/2),math.sin(a[2]+angle/2)])
        chord=b[:2]-a[:2]
        distance=float(chord@direction)/float(np.sinc(angle/(2*np.pi)))
        if abs(float(np.cross(direction,chord)))>1e-7 or not checker.motion(a,(distance,angle),1.):
            return (path[:index+1].copy() if index else np.empty((0,3))), index
    return path, None


class ArcPlanner:
    def __init__(self,config):self.config=config

    def plan(self,grid,start,goals,*,require_goal_turn=True,budget_s=None,goal_turn_validator=None,precise=False,retain_goal_rotation=False,goal_admission=None,checker_factory=None):
        started=time.perf_counter();p=self.config["curvature"]
        start=np.asarray(start,float);goals=np.asarray(goals,float).reshape(-1,4)
        if not len(goals):return np.empty((0,3)),False,{"reason":"no_goal_candidates"},None
        checker=(checker_factory or ArcChecker)(grid)
        forward_only = self.config.get('forward_navigation', {}).get('enabled', False)
        safety = self.config.get('navigation_safety', {})
        guidance = None
        if safety.get('enabled'):
            from .active_search import goal_distance_field
            guidance = goal_distance_field(grid, goals)
        goal_turn_space=None;goal_turn_rejections=0
        if require_goal_turn and self.config.get('front_alignment',{}).get('enabled') and self.config.get('waypoints',{}).get('enabled'):
            from .waypoint_navigator import TargetTurnSpace
            goal_turn_space=TargetTurnSpace(grid)
        cell_size=.04 if precise else .08;yaw_bins=64 if precise else 32
        goal_tolerance=.025 if precise else .12
        def key(q):return (round(q[0]/cell_size),round(q[1]/cell_size),round(q[2]/(2*math.pi/yaw_bins))%yaw_bins)
        def heuristic(q):
            delta=goals[:,:2]-q[:2]
            heading=np.abs(np.arctan2(np.sin(np.arctan2(delta[:,1],delta[:,0])-q[2]),np.cos(np.arctan2(delta[:,1],delta[:,0])-q[2])))
            turn_cost = .20*heading if forward_only else .10*np.minimum(heading,math.pi-heading)
            distances = np.linalg.norm(delta,axis=1)
            terminal_cost = np.zeros(len(goals))
            if self.config.get('axis_docking', {}).get('enabled'):
                # A narrow docking bay may admit the final rectangle while
                # forbidding a large in-place turn. Guide prefixes toward the
                # required approach attitude before entering that bay.
                yaw_error = np.abs(np.arctan2(np.sin(goals[:,2]-q[2]),np.cos(goals[:,2]-q[2])))
                terminal_cost = .35*np.clip(1.-distances/.8,0.,1.)*yaw_error
            euclidean = float(np.min(distances+goals[:,3]+turn_cost+terminal_cost))
            cell = grid.cells(q[:2])
            if guidance is not None and grid.inside(cell) and np.isfinite(guidance[tuple(cell)]):
                return max(euclidean, float(guidance[tuple(cell)]))
            return euclidean
        nodes=[(start,-1,0.)];costs={key(start):0.};queue=[(heuristic(start),0)];expanded=0
        best=0;best_h=heuristic(start);best_distance=float(np.min(np.linalg.norm(goals[:,:2]-start[:2],axis=1)+goals[:,3]));complete=False;selected=None
        primitives=[(.25,w,.8) for w in (0.,-.6,.6)]+[(-.12,w,1.) for w in (0.,-.5,.5)]+[(0.,w,.5) for w in (-.7,.7)]
        if forward_only:primitives=[q for q in primitives if q[0]>=0.]
        while queue and expanded<p["planner_max_expansions"]:
            _,index=heapq.heappop(queue);q,_,g=nodes[index]
            if g>costs.get(key(q),math.inf)+1e-9:continue
            expanded+=1
            interval=8 if self.config.get('hierarchical',{}).get('enabled') else 32
            if expanded%interval==0 and time.perf_counter()-started>(p["planner_budget_s"] if budget_s is None else budget_s):break
            h=heuristic(q)
            spatial=float(np.min(np.linalg.norm(goals[:,:2]-q[:2],axis=1)+goals[:,3]))
            if guidance is not None and h<best_h-.015:
                # A useful detour may initially move away from the object.
                # Preserve geodesic progress when returning a budgeted prefix.
                best,best_h,best_distance=index,h,spatial
            elif guidance is None and spatial<best_distance-.015:
                best,best_h,best_distance=index,h,spatial
            elif guidance is None and best_distance>=float(np.min(np.linalg.norm(goals[:,:2]-start[:2],axis=1)+goals[:,3]))-.015 and h<best_h:
                best,best_h=index,h
            distances=np.linalg.norm(goals[:,:2]-q[:2],axis=1)
            near=np.flatnonzero(distances<=goal_tolerance)
            if len(near):
                for candidate in near[np.argsort(distances[near]+goals[near,3])]:
                    goal=goals[candidate,:3]
                    # A collision-free final heading alone is insufficient.
                    # Search must reserve the actual arrival-to-target turn at
                    # the selected XY, otherwise the same bad near goal wins
                    # every replan and hides other reachable stations.
                    validator=goal_turn_validator or (goal_turn_space.clear if goal_turn_space is not None else None)
                    terminal_pose=q if precise else np.r_[goal[:2],q[2]]
                    if self.config.get('axis_docking', {}).get('enabled'):
                        entry = terminal_translation_pose(nodes, index)
                        terminal_pose = np.r_[terminal_pose[:2], entry[2]]
                    if validator is not None and not validator(terminal_pose,goal[2]):
                        goal_turn_rejections+=1;continue
                    if goal_admission is not None and not goal_admission(q,goal):continue
                    selected=goal.copy()
                    if precise:selected[:2]=q[:2]  # Executable endpoint, no unplanned sideways connector.
                    best=index;complete=True;break
                if complete:break
            local=primitives
            if precise and distances.min()<.35:
                local=[(.2,w,.25) for w in (0.,-.6,.6)]+[(-.12,w,.35) for w in (0.,-.5,.5)]+[(0.,w,.25) for w in (-.7,.7)]
                if forward_only:local=[q for q in local if q[0]>=0.]
            for v,w,dt in local:
                following=advance(q,(v,w),dt);k=key(following)
                cell=grid.cells(following[:2])
                if not grid.inside(cell):continue
                extra=abs(v)*dt*(1. if v>=0 else 1.5)+.12*abs(w)*dt+.025
                clearance=float(checker.clearance[tuple(cell)])
                extra+=abs(v)*dt*.6*math.exp(-clearance/.3)
                if safety.get('enabled'):
                    half_width=min(abs(grid.config['robot']['footprint_xy_m'][1]),abs(grid.config['robot']['footprint_xy_m'][3]))
                    gap=max(0.,clearance-half_width-checker.margin)
                    extra+=abs(v)*dt*safety['clearance_cost_weight']*math.exp(-gap/.20)
                total=g+extra
                if total>=costs.get(k,math.inf)-1e-9:continue
                if (self.config.get('axis_docking', {}).get('enabled') and precise
                        and abs(v)<1e-8 and distances.min()<.2
                        and goal_turn_validator is not None
                        and not goal_turn_validator(q, following[2])):
                    continue
                if not checker.motion(q,(v,w),dt):continue
                costs[k]=total;nodes.append((following,index,total))
                heapq.heappush(queue,(total+1.15*heuristic(following),len(nodes)-1))
        route=[]
        if best or complete:
            index=best
            while index>=0:
                route.append(nodes[index][0]);index=nodes[index][1]
            route=route[::-1]
        path=np.asarray(route,float).reshape(-1,3)
        if complete and retain_goal_rotation and len(path):
            angle=math.atan2(math.sin(selected[2]-path[-1,2]),math.cos(selected[2]-path[-1,2]))
            if abs(angle)>1e-8:path=np.vstack((path,np.r_[path[-1,:2],selected[2]]))
        if complete and self.config.get('axis_docking', {}).get('enabled') and not retain_goal_rotation:
            # Parking owns the reserved final turn after braking. Do not save
            # a hidden rotation tail whose last yaw conceals the true arrival.
            while len(path)>1 and np.linalg.norm(path[-1,:2]-path[-2,:2])<1e-8:
                path=path[:-1]
        path,rejected_edge=checked_arc_prefix(checker,path)
        if rejected_edge is not None:
            complete=False;selected=None
        info={"planner":"curved_SE2_hybrid_search","expanded_states":expanded,"wall_s":time.perf_counter()-started,
              "complete":complete,"path_poses":len(path),"effective_margin_m":checker.margin,
              "full_sweep_checked":True,"goal_candidates":len(goals),
              "canonical_edge_revalidation":True,"canonical_sweep_rejection_edge":rejected_edge,
              "goal_turn_rejections":goal_turn_rejections,
              "goal_position_tolerance_m":goal_tolerance,"precision_search":bool(precise),
              "forward_only_primitives":forward_only,
              "reason":"path_found" if len(path) else "no_feasible_curved_path"}
        if rejected_edge is not None:info['reason']='path_trimmed_after_canonical_sweep_check'
        return path,complete,info,selected
