"""Connected-space frontier planning and continuous angle/distance control.

No kitchen coordinates, expert waypoints, category-specific terminal poses or
action-token sequence are read here. All poses are relative to RGB odometry.
"""
import heapq
import math
import numpy as np
from scipy import ndimage


def wrap(value):return math.atan2(math.sin(value),math.cos(value))


def dijkstra(free, start, resolution, costs=None):
    """Eight-connected search, prohibiting diagonal corner cutting."""
    shape=free.shape
    distance=np.full(shape,np.inf,np.float32)
    parent=np.full((*shape,2),-1,np.int32)
    start=tuple(int(x) for x in start)
    if not (0<=start[0]<shape[0] and 0<=start[1]<shape[1]) or not free[start]:return distance,parent
    distance[start]=0.
    queue=[(0.,*start)]
    while queue:
        cost,x,y=heapq.heappop(queue)
        if cost>float(distance[x,y])+1e-5:continue
        for dx,dy in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
            nx,ny=x+dx,y+dy
            if not(0<=nx<shape[0] and 0<=ny<shape[1]) or not free[nx,ny]:continue
            if dx and dy and not(free[x+dx,y] and free[x,y+dy]):continue
            step=resolution*(math.sqrt(2) if dx and dy else 1.)
            new=cost+step*(1. if costs is None else float(costs[nx,ny]))
            if new+1e-5<float(distance[nx,ny]):
                distance[nx,ny]=new;parent[nx,ny]=[x,y];heapq.heappush(queue,(new,nx,ny))
    return distance,parent


def trace_path(parent, start, end):
    start,end=tuple(start),tuple(end)
    route=[end]
    for _ in range(parent.shape[0]*parent.shape[1]):
        if route[-1]==start:return np.asarray(route[::-1],int)
        p=tuple(int(v) for v in parent[route[-1]])
        if p[0]<0:return np.empty((0,2),int)
        route.append(p)
    raise RuntimeError("Invalid cyclic parent map")


class FrontierNavigator:
    def __init__(self,config):
        self.config,self.p=config,config["navigation"]
        self.reset()

    def reset(self):
        self.category=None
        self.path=np.empty((0,2))
        self.goal=None
        self.mode="initial_scan"
        self.covered=np.zeros(12,bool)
        self.scan_complete=False
        self.scan_start=None
        self.scan_direction=1
        self.scan_travel=0.
        self.last_yaw=None
        self.last_plan=-1e6
        self.blocked_since=None
        self.lost_since=None
        self.last_pose=None
        self.history=[]
        self.failed=[]
        self.aligning=True
        self.alignment_start=None
        self.recovery_turn=0.
        self.arrival_count=0
        self.plan_info={}
        self.last_sweep={}
        self.terminal=False

    def search_map(self,grid,xy):
        known,occupied=grid.layers()
        radius=self.config["robot"]["planning_radius_m"]
        free=known&~occupied&(grid.obstacle_distance()>=radius)
        start=grid.cells(xy)
        # The measured/estimated present chassis is occupied by the robot itself.
        # No unobserved neighbour is opened to connect disconnected components.
        if grid.inside(start) and known[tuple(start)] and not occupied[tuple(start)]:free[tuple(start)]=True
        costs=1.+np.minimum(grid.visits,5.)*.08
        distance,parent=dijkstra(free,start,grid.resolution,costs)
        return known,occupied,free,start,distance,parent

    def plan(self,grid,xy,yaw,target,time_s):
        known,occupied,free,start,distance,parent=self.search_map(grid,xy)
        connected=np.isfinite(distance)
        info={"reachable_cells":int(connected.sum()),"goal_source":"online_geometry",
              "frontier_count":0,"target_confirmed":target.confirmed(time_s)}
        if target.confirmed(time_s):
            center=target.center
            options=[]
            direction=math.atan2(xy[1]-center[1],xy[0]-center[0])
            for radius in self.p["target_standoff_candidates_m"]:
                for offset in np.linspace(-math.pi,math.pi,32,endpoint=False):
                    angle=direction+offset
                    point=center[:2]+radius*np.array([math.cos(angle),math.sin(angle)])
                    heading=math.atan2(center[1]-point[1],center[0]-point[0])
                    cell=grid.cells(point)
                    if not grid.inside(cell) or not connected[tuple(cell)]:continue
                    if not grid.pose_safe(point,heading)[0]:continue
                    score=float(distance[tuple(cell)])+.15*abs(radius-self.p["preferred_standoff_m"])+.08*abs(offset)
                    options.append((score,point,heading,cell))
            if options:
                _,point,heading,cell=min(options,key=lambda x:x[0])
                route=trace_path(parent,start,cell)
                info.update(mode="approach",target_candidates=len(options),goal_pose=[*point.tolist(),heading])
                return grid.xy(route),(point,heading),info
        frontier=free&ndimage.binary_dilation(~known,iterations=2)&connected
        labels,count=ndimage.label(frontier,structure=np.ones((3,3)))
        information=ndimage.uniform_filter((~known).astype(np.float32),size=21)
        semantic=grid.semantic_values()
        relevant=semantic[grid.semantic_weight>0]
        lo,hi=(np.quantile(relevant,[.1,.9]) if len(relevant)>5 else [0.,1.])
        best=None
        for label in range(1,count+1):
            cluster=np.argwhere(labels==label)
            if len(cluster)<3:continue
            info["frontier_count"]+=1
            for cell in cluster[::max(1,len(cluster)//8)]:
                travel=float(distance[tuple(cell)])
                if travel<self.p["min_frontier_distance_m"]:continue
                point=grid.xy(cell)
                if any(time_s-t<10. and np.linalg.norm(point-v)<.5 for t,v in self.failed):continue
                sem=float(np.clip((semantic[tuple(cell)]-lo)/max(float(hi-lo),.03),0.,1.)) if grid.semantic_weight[tuple(cell)]>0 else .5
                bearing=math.atan2(point[1]-xy[1],point[0]-xy[0])
                score=(self.p["semantic_weight"]*sem+self.p["information_weight"]*float(information[tuple(cell)])
                       -.32*travel-.10*abs(wrap(bearing-yaw))-.15*float(grid.visits[tuple(cell)]))
                if best is None or score>best[0]:best=(score,cell,sem,travel)
        if best is None:
            info.update(mode="no_frontier")
            return np.empty((0,2)),None,info
        score,cell,sem,travel=best
        route=trace_path(parent,start,cell)
        # Observation goals are placed inside the known side of the frontier.
        # Following the route updates the map before reaching its unknown edge.
        backup=max(1,int(self.p["frontier_observation_offset_m"]/grid.resolution))
        if len(route)>backup+3:route=route[:-backup]
        path=grid.xy(route)
        point=path[-1]
        heading=math.atan2(grid.xy(cell)[1]-point[1],grid.xy(cell)[0]-point[0])
        info.update(mode="explore",frontier_value=sem,selected_score=float(score),path_cost_m=travel,
                    goal_pose=[*point.tolist(),heading])
        return path,(point,heading),info

    def invalidate(self,time_s):
        if self.goal is not None:self.failed.append((time_s,self.goal[0].copy()))
        self.failed=self.failed[-20:]
        self.path=np.empty((0,2));self.goal=None;self.last_plan=-1e6

    def turn(self,grid,xy,yaw,error,reason,info):
        e=abs(error)
        alpha=self.config["execution"]["angular_acceleration_rad_s2"]
        w=math.copysign(min(self.config["execution"]["angular_speed_rad_s"],1.8*e,math.sqrt(2*alpha*e)),error)
        # A close obstacle can permit a slow look but prohibit the maximum
        # speed's braking sweep. Reduce speed before declaring the turn blocked.
        for factor in (1., .5, .25):
            candidate=w*factor
            sweep=candidate*.1+math.copysign(candidate*candidate/(2*alpha)+.025,candidate)
            ok,blocked,risk=grid.sweep(xy,yaw,angle=sweep,observation_turn=True)
            info.update(rotation_unknown_fraction=risk,rotation_check=blocked)
            if ok:return self.result([0.,candidate],reason,info)
        return self.result([0.,0.],blocked,info)

    def result(self,command,reason,info,failure=None,terminal=False):
        info.update(reason=reason,phase=self.mode,initial_scan_complete=self.scan_complete,
                    scan_heading_bins=int(self.covered.sum()),scan_travel_rad=self.scan_travel)
        return {"command_vw":[float(v) for v in command],"terminal":terminal,"reason":reason,
                "controller_state":info,"failure":failure}

    def step(self,grid,geometry,target,time_s):
        xy=geometry.map_from_base[:2,3]
        yaw=math.atan2(geometry.map_from_base[1,0],geometry.map_from_base[0,0])
        info={"pose_xy":xy.tolist(),"pose_yaw":yaw}
        if self.terminal:return self.result([0.,0.],"arrival_latched",info,terminal=True)
        if not geometry.tracked:
            if self.lost_since is None:self.lost_since=time_s
            return self.result([0.,0.],"visual_tracking_lost",info,
                failure="localization_lost" if time_s-self.lost_since>self.p["lost_timeout_s"] else None)
        self.lost_since=None
        if self.last_yaw is not None:self.scan_travel+=abs(wrap(yaw-self.last_yaw)) if self.mode=="initial_scan" else 0.
        self.last_yaw=yaw
        self.covered[int(((yaw+math.pi)%(2*math.pi))/(2*math.pi)*12)%12]=True
        if self.scan_start is None:self.scan_start=time_s
        if not self.scan_complete:
            done=(self.covered.sum()>=12 or self.scan_travel>=2*math.pi-.12 or
                  time_s-self.scan_start>=self.p["initial_scan_timeout_s"])
            if not done:
                for sign in [self.scan_direction,-self.scan_direction]:
                    check=grid.sweep(xy,yaw,angle=sign*.24,observation_turn=True)
                    if check[0]:
                        self.scan_direction=sign
                        return self.turn(grid,xy,yaw,sign*1.,"initial_panorama",info)
                # A blocked panorama is logged as partial, not claimed complete.
                if time_s-self.scan_start<2.:
                    return self.result([0.,0.],"initial_scan_obstructed",info)
            self.scan_complete=True;self.mode="explore";self.last_plan=-1e6
            info["panorama_full_coverage"]=bool(self.covered.sum()>=12 or self.scan_travel>=2*math.pi-.12)
        desired_mode="approach" if target.confirmed(time_s) else "explore"
        if desired_mode=="approach" and self.mode!="approach":self.last_plan=-1e6
        reached=self.goal is not None and np.linalg.norm(self.goal[0]-xy)<self.p["waypoint_tolerance_m"]
        if (self.goal is None or time_s-self.last_plan>=self.p["replan_period_s"] or reached) and not(self.mode=="approach" and reached):
            self.path,self.goal,self.plan_info=self.plan(grid,xy,yaw,target,time_s)
            self.mode=self.plan_info["mode"]
            self.last_plan=time_s
        info.update(self.plan_info)
        if self.goal is not None and self.mode=="approach" and np.linalg.norm(self.goal[0]-xy)<self.p["arrival_position_m"]:
            error=wrap(self.goal[1]-yaw)
            if abs(error)>self.p["arrival_heading_rad"]:
                return self.turn(grid,xy,yaw,error,"terminal_visual_alignment",info)
            self.arrival_count=self.arrival_count+1 if time_s-target.last_seen<.6 else 0
            if self.arrival_count>=3:
                self.terminal=True
                return self.result([0.,0.],"visual_approach_complete",info,terminal=True)
            return self.result([0.,0.],"confirm_visual_arrival",info)
        self.arrival_count=0
        if len(self.path)>1:
            nearest=int(np.argmin(np.linalg.norm(self.path-xy,axis=1)))
            selected=min(nearest+1,len(self.path)-1)
            for i in range(nearest+1,len(self.path)):
                selected=i
                if np.linalg.norm(self.path[i]-xy)>=self.p["lookahead_m"]:break
            waypoint=self.path[selected]
            vector=waypoint-xy
            error=wrap(math.atan2(vector[1],vector[0])-yaw)
            info.update(waypoint_xy=waypoint.tolist(),heading_error_rad=error,path_points=len(self.path))
            if abs(error)>(.045 if self.aligning else .09):
                self.aligning=True
                if self.alignment_start is None:self.alignment_start=time_s
                if time_s-self.alignment_start>self.p["alignment_timeout_s"]:
                    self.invalidate(time_s);self.alignment_start=None
                result=self.turn(grid,xy,yaw,error,"align_route_heading",info)
                if any(result["command_vw"]):self.blocked_since=None
                return self.watch(result,time_s)
            self.aligning=False;self.alignment_start=None
            remaining=float(np.linalg.norm(self.goal[0]-xy))
            maximum=min(self.config["execution"]["linear_speed_m_s"],.8*remaining)
            accel=self.config["execution"]["linear_acceleration_m_s2"]
            for velocity in [maximum,min(maximum,.12),min(maximum,.07)]:
                distance=velocity*.1+velocity**2/(2*accel)+.025
                ok,reason,risk=grid.sweep(xy,yaw,distance=distance)
                info.update(translation_check=reason,translation_unknown_fraction=risk)
                if ok and velocity>.015:
                    self.blocked_since=None
                    return self.result([velocity,0.],"follow_connected_route",info)
            self.invalidate(time_s)
        # Observe another direction before attempting a bounded retreat along
        # already traversed space. Neither action reads the simulator map.
        if self.recovery_turn<math.pi:
            for sign in [self.scan_direction,-self.scan_direction]:
                if grid.sweep(xy,yaw,angle=sign*.24,observation_turn=True)[0]:
                    self.recovery_turn+=self.config["execution"]["angular_speed_rad_s"]*.1
                    return self.watch(self.turn(grid,xy,yaw,sign*.5,"observe_frontier_boundary",info),time_s)
        if grid.sweep(xy,yaw,distance=-.12)[0]:
            return self.watch(self.result([-.08,0.],"retreat_in_observed_space",info),time_s)
        return self.watch(self.result([0.,0.],"no_reachable_observation_pose",info),time_s)

    def watch(self,result,time_s):
        if self.blocked_since is None:self.blocked_since=time_s
        if time_s-self.blocked_since>self.p["blocked_timeout_s"]:
            result["failure"]="exploration_stalled"
            result["command_vw"]=[0.,0.]
        return result
