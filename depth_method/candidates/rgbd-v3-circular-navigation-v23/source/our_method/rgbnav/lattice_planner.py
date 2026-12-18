"""SE(2) A*: rectangular swept-footprint validation for exclusive-drive primitives.

The lattice is anchored at the measured RGB pose, including its exact heading.
Integer direction vectors keep translation endpoints on the same lattice without
introducing implicit steering. Primitives are internal geometry, not model tokens.
"""
import heapq
import math
import time
import numpy as np
from .robust_map import FootprintChecker


def wrap(value):return math.atan2(math.sin(value),math.cos(value))


class LatticePlanner:
    def __init__(self,config):
        self.config=config
        quadrant=[(1,0),(3,1),(2,1),(3,2),(1,1),(2,3),(1,2),(1,3)]
        vectors=[]
        for x,y in quadrant:
            for a,b in ((x,y),(-y,x),(-x,-y),(y,-x)):vectors.append((a,b))
        self.vectors=np.array(sorted(set(vectors),key=lambda p:math.atan2(p[1],p[0])%(2*math.pi)),int)
        self.angles=np.arctan2(self.vectors[:,1],self.vectors[:,0])
        self.stats={}

    def plan(self,grid,start,goals):
        started=time.perf_counter();p=self.config["lattice"]
        start=np.asarray(start,float);goals=np.atleast_2d(np.asarray(goals,float))
        if not len(goals):return np.empty((0,3)),False,{"reason":"no_goal_candidates"}
        bias=goals[:,3].copy() if goals.shape[1]==4 else np.zeros(len(goals))
        goals=goals[:,:3]
        check=FootprintChecker(grid)
        n=len(self.angles);r=grid.resolution
        c,s=math.cos(start[2]),math.sin(start[2]);rotation=np.array([[c,-s],[s,c]])
        # Quantize only the candidate goals; the actual robot start is exact.
        goal_states={}
        for goal in goals:
            ij=np.rint((goal[:2]-start[:2])@rotation/r).astype(int)
            heading=int(np.argmin(np.abs(np.arctan2(np.sin(self.angles+start[2]-goal[2]),np.cos(self.angles+start[2]-goal[2])))))
            goal_states[(int(ij[0]),int(ij[1]),heading)]=goal
        origin=(0,0,0)
        pose_cache={}
        def pose(state):
            if state not in pose_cache:
                xy=start[:2]+rotation@np.array(state[:2])*r
                pose_cache[state]=np.array([*xy,wrap(start[2]+self.angles[state[2]])])
            return pose_cache[state]
        def heuristic(state):
            q=pose(state)
            distances=np.linalg.norm(goals[:,:2]-q[:2],axis=1)
            angle=np.abs(np.arctan2(np.sin(goals[:,2]-q[2]),np.cos(goals[:,2]-q[2])))
            return float(np.min(distances+p["rotation_cost_m_per_rad"]*angle+bias))
        costs={origin:0.};parents={};queue=[(heuristic(origin),0.,origin)]
        best,best_h=origin,heuristic(origin);expanded=0;complete=False
        while queue and expanded<p["max_expansions"]:
            _,g,state=heapq.heappop(queue)
            if g>costs.get(state,math.inf)+1e-9:continue
            expanded+=1
            if expanded%128==0 and time.perf_counter()-started>p["search_wall_budget_s"]:break
            h=heuristic(state)
            if h<best_h:best,best_h=state,h
            if state in goal_states:
                best=state;complete=True;break
            q=pose(state);k=state[2]
            for dk in (-1,1):
                destination=(state[0],state[1],(k+dk)%n)
                angle=wrap(self.angles[destination[2]]-self.angles[k])
                if check.sweep(q,angle=angle):
                    extra=p["rotation_cost_m_per_rad"]*abs(angle)+p["primitive_switch_cost_m"]
                    self._push(queue,costs,parents,state,destination,g+extra,heuristic,p)
            for sign in (1,-1):
                vector=self.vectors[k]*sign
                destination=(state[0]+int(vector[0]),state[1]+int(vector[1]),k)
                distance=sign*float(np.linalg.norm(vector)*r)
                point=pose(destination)
                cell=grid.cells(point[:2])
                if not grid.inside(cell):continue
                if not check.sweep(q,distance=distance):continue
                clearance=float(check.clearance[tuple(cell)])
                obstacle_cost=p["clearance_cost"]*math.exp(-clearance/.35)
                extra=abs(distance)*((1. if sign>0 else p["reverse_cost_multiplier"])+obstacle_cost)
                self._push(queue,costs,parents,state,destination,g+extra,heuristic,p)
        route=[]
        if best!=origin or complete:
            route=[best]
            while route[-1]!=origin:route.append(parents[route[-1]])
            route=route[::-1]
        path=np.array([pose(v) for v in route],float).reshape(-1,3)
        info={"planner":"exclusive_SE2_Astar","expanded_states":expanded,"wall_s":time.perf_counter()-started,
              "complete":complete,"path_poses":len(path),"effective_margin_m":check.margin,
              "full_sweep_checked":True,"goal_candidates":len(goals),"reason":"path_found" if len(path) else "no_feasible_SE2_path"}
        return path,complete,info

    @staticmethod
    def _push(queue,costs,parents,source,destination,cost,heuristic,params):
        if cost+1e-9<costs.get(destination,math.inf):
            costs[destination]=cost;parents[destination]=source
            heapq.heappush(queue,(cost+params["heuristic_weight"]*heuristic(destination),cost,destination))


def coalesce(path):
    """Merge collinear moves and consecutive same-sign turns, preserving cusps."""
    if len(path)<2:return []
    segments=[]
    for a,b in zip(path[:-1],path[1:]):
        vector=b[:2]-a[:2];angle=wrap(b[2]-a[2])
        turn=np.linalg.norm(vector)<1e-6
        signed=angle if turn else float(vector@np.array([math.cos(a[2]),math.sin(a[2])]))
        kind="turn" if turn else "move"
        if segments and segments[-1]["kind"]==kind and segments[-1]["value"]*signed>0 and (
            (turn and abs(segments[-1]["value"]+signed)<2.5) or
            (not turn and abs(wrap(segments[-1]["end"][2]-a[2]))<1e-5)):
            segments[-1]["end"]=b.copy();segments[-1]["value"]+=signed
        else:segments.append({"kind":kind,"start":a.copy(),"end":b.copy(),"value":signed})
    return segments
