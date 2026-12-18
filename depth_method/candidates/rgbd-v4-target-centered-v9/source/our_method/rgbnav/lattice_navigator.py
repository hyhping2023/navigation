"""Stable mission goals and SE(2) segment execution with shared sweep checks."""
import math
import numpy as np
from scipy import ndimage
from .lattice_planner import LatticePlanner,coalesce,wrap
from .robust_map import FootprintChecker


class LatticeNavigator:
    def __init__(self,config):
        self.config=config;self.p=config["navigation"];self.planner=LatticePlanner(config)
        self.reset()

    def reset(self):
        self.path=np.empty((0,2));self.path_se2=np.empty((0,3));self.segments=[];self.index=0
        self.goal=None;self.mode="initial_scan";self.scan_complete=False;self.covered=np.zeros(12,bool)
        self.scan_travel=0.;self.last_yaw=None;self.scan_start=None;self.scan_direction=1
        self.scan_blocked_since=None;self.last_plan=-1e6;self.plan_info={};self.plan_complete=False
        self.blocked_since=None;self.lost_since=None;self.progress_anchor=None;self.terminal=False
        self.last_command=np.zeros(2);self.plan_id=0;self.failed_frontiers=[]
        self.command_history=[];self.time_s=0.
        self.verify_start=None;self.arrival_count=0;self.category=None

    def result(self,command,reason,info,*,failure=None,terminal=False):
        command=np.asarray(command,float)
        self.last_command=command.copy()
        self.command_history.append((self.time_s,command.copy()))
        self.command_history=[(t,v) for t,v in self.command_history if self.time_s-t<=.65]
        info.update(phase=self.mode,reason=reason,initial_scan_complete=self.scan_complete,
            scan_heading_bins=int(self.covered.sum()),scan_travel_rad=self.scan_travel,
            plan_id=self.plan_id,segment_index=self.index,segments=len(self.segments),
            planner_info=self.plan_info)
        return {"command_vw":command.tolist(),"terminal":bool(terminal),"reason":reason,
                "controller_state":info,"failure":failure}

    def target_goals(self,grid,pose,target):
        checker=FootprintChecker(grid);center=target.center[:2]
        direction=math.atan2(pose[1]-center[1],pose[0]-center[0])
        goals=[]
        for radius in sorted(self.p["target_standoff_candidates_m"],key=lambda x:abs(x-self.p["preferred_standoff_m"])):
            for offset in np.linspace(-math.pi,math.pi,32,endpoint=False):
                angle=direction+offset
                xy=center+radius*np.array([math.cos(angle),math.sin(angle)])
                yaw=math.atan2(center[1]-xy[1],center[0]-xy[0])
                preference=2.*abs(radius-self.p["preferred_standoff_m"])
                if checker.pose(xy,yaw,"move")[0]:goals.append([*xy,yaw,preference])
        return np.array(goals,float).reshape(-1,4)

    def frontier_goals(self,grid,pose,time_s):
        known,occupied=grid.layers();distance=grid.obstacle_distance()
        frontier=known&~occupied&ndimage.binary_dilation(~known,iterations=2)
        frontier&=distance>.28
        labels,count=ndimage.label(frontier,np.ones((3,3)))
        info_gain=ndimage.uniform_filter((~known).astype(np.float32),size=21)
        values=grid.semantic_values();checker=FootprintChecker(grid);candidates=[]
        for label in range(1,count+1):
            cluster=np.argwhere(labels==label)
            if len(cluster)<3:continue
            for cell in cluster[::max(1,len(cluster)//5)]:
                xy=grid.xy(cell);delta=xy-pose[:2];length=float(np.linalg.norm(delta))
                if length<.5:continue
                heading=math.atan2(delta[1],delta[0])
                # Observe from the known side, including space for the complete body.
                xy=xy-delta/length*.35
                if any(time_s-t<20 and np.linalg.norm(xy-q)<.5 for t,q in self.failed_frontiers):continue
                if not checker.pose(xy,heading,"move")[0]:continue
                value=float(values[tuple(cell)]) if grid.semantic_weight[tuple(cell)]>0 else .15
                score=4.*value+1.5*float(info_gain[tuple(cell)])-.25*length
                candidates.append((score,[*xy,heading]))
        candidates.sort(key=lambda x:x[0],reverse=True)
        return np.array([q for _,q in candidates[:6]],float).reshape(-1,3)

    def replan(self,grid,pose,target,time_s):
        approach=target.confirmed(time_s)
        self.mode="approach" if approach else "explore"
        goals=self.target_goals(grid,pose,target) if approach else self.frontier_goals(grid,pose,time_s)
        path,complete,info=self.planner.plan(grid,pose,goals)
        self.plan_info=info;self.plan_complete=complete;self.last_plan=time_s;self.plan_id+=1
        self.path_se2=path;self.path=path[:,:2];self.segments=coalesce(path);self.index=0
        self.goal=path[-1].copy() if len(path) else None
        self.blocked_since=None;self.verify_start=None

    def turn_command(self,checker,pose,error):
        alpha=self.config["execution"]["angular_acceleration_rad_s2"]
        w=math.copysign(min(self.config["execution"]["angular_speed_rad_s"],1.5*abs(error),math.sqrt(2*alpha*abs(error))),error)
        prior=max((abs(v[1]) for t,v in self.command_history if self.time_s-t<=.65),default=0.)
        for scale in (1.,.5,.25):
            speed=max(abs(w*scale),prior)
            sweep=math.copysign(speed*.1+speed*speed/(2*alpha)+.02,w)
            if checker.sweep(pose,angle=sweep):return np.array([0.,w*scale])
        return np.zeros(2)

    def step(self,grid,geometry,target,time_s):
        self.time_s=time_s
        xy=geometry.map_from_base[:2,3];yaw=math.atan2(geometry.map_from_base[1,0],geometry.map_from_base[0,0])
        pose=np.array([*xy,yaw]);checker=FootprintChecker(grid)
        info={"pose_xy":xy.tolist(),"pose_yaw":yaw,"effective_margin_m":checker.margin,
              "target_confirmed":target.confirmed(time_s),"motion_constraints":"full_rectangular_sweep_exclusive_axes"}
        if self.terminal:return self.result([0.,0.],"arrival_latched",info,terminal=True)
        if not geometry.tracked:
            if self.lost_since is None:self.lost_since=time_s
            return self.result([0.,0.],"visual_tracking_lost",info,
                failure="localization_lost" if time_s-self.lost_since>self.p["lost_timeout_s"] else None)
        self.lost_since=None
        if self.last_yaw is not None and not self.scan_complete:self.scan_travel+=abs(wrap(yaw-self.last_yaw))
        self.last_yaw=yaw
        self.covered[int(((yaw+math.pi)%(2*math.pi))/(2*math.pi)*12)%12]=True
        if self.scan_start is None:self.scan_start=time_s
        if not self.scan_complete:
            complete=self.covered.sum()==12 or self.scan_travel>=2*math.pi-.12
            if not complete and time_s-self.scan_start<self.p["initial_scan_timeout_s"]:
                for sign in (self.scan_direction,-self.scan_direction):
                    command=self.turn_command(checker,pose,sign)
                    if abs(command[1])>.01:
                        self.scan_direction=sign;self.scan_blocked_since=None
                        return self.result(command,"initial_panorama",info)
                if self.scan_blocked_since is None:self.scan_blocked_since=time_s
                if time_s-self.scan_blocked_since<1.:
                    return self.result([0.,0.],"initial_scan_obstructed",info)
            self.scan_complete=True;self.mode="approach" if target.confirmed(time_s) else "explore"
            self.progress_anchor=(xy.copy(),time_s)
            info["panorama_full_coverage"]=bool(complete)
        if self.progress_anchor is None or np.linalg.norm(xy-self.progress_anchor[0])>.10:
            self.progress_anchor=(xy.copy(),time_s)
        if time_s-self.progress_anchor[1]>self.config["lattice"]["no_translation_timeout_s"]:
            return self.result([0.,0.],"no_translation_progress",info,failure="navigation_stalled")
        # A confirmed target replaces exploration immediately, but leaving the
        # camera view never replaces a confirmed approach goal with exploration.
        new_target=target.confirmed(time_s) and self.mode!="approach"
        finished=self.index>=len(self.segments)
        if new_target or self.goal is None or (finished and (not self.plan_complete or self.mode=="explore")):
            if finished and self.goal is not None and self.mode=="explore":
                self.failed_frontiers.append((time_s,self.goal[:2].copy()))
            if self.last_plan<time_s-.4 or new_target:self.replan(grid,pose,target,time_s)
        info["goal_pose"]=self.goal.tolist() if self.goal is not None else None
        if self.index>=len(self.segments):
            if self.goal is not None and self.plan_complete and self.mode=="approach":
                if self.verify_start is None:self.verify_start=time_s
                error=wrap(math.atan2(target.center[1]-xy[1],target.center[0]-xy[0])-yaw)
                if abs(error)>.07:
                    command=self.turn_command(checker,pose,error)
                    if command.any():return self.result(command,"terminal_visual_alignment",info)
                fresh=time_s-target.last_seen<self.config["landmarks"]["freshness_s"]
                self.arrival_count=self.arrival_count+1 if fresh and abs(error)<.10 else 0
                if self.arrival_count>=3:
                    self.terminal=True
                    return self.result([0.,0.],"visual_approach_complete",info,terminal=True)
                if time_s-self.verify_start>5.:
                    return self.result([0.,0.],"target_not_reacquired",info,failure="target_not_reacquired")
                return self.result([0.,0.],"confirm_visual_arrival",info)
            return self.result([0.,0.],"waiting_for_feasible_SE2_path",info)
        segment=self.segments[self.index];kind=segment["kind"]
        if kind=="turn":
            error=wrap(segment["end"][2]-yaw);info["heading_error_rad"]=error
            if abs(error)<.055:
                self.index+=1;self.blocked_since=None
                return self.result([0.,0.],"planned_turn_complete",info)
            command=self.turn_command(checker,pose,error)
            reason="follow_planned_rotation"
        else:
            heading=float(segment["end"][2]);direction=np.array([math.cos(heading),math.sin(heading)])
            error=wrap(heading-yaw)
            remaining=float((segment["end"][:2]-xy)@direction)
            cross=abs(float(np.cross(direction,xy-segment["start"][:2])))
            info.update(heading_error_rad=error,cross_track_error_m=cross,remaining_distance_m=remaining)
            sign=math.copysign(1.,segment["value"])
            tolerance=min(.035,abs(segment["value"])*.2)
            if remaining*sign<tolerance and cross<.08:
                self.index+=1;self.blocked_since=None
                return self.result([0.,0.],"planned_translation_complete",info)
            if cross>.09:
                self.replan(grid,pose,target,time_s)
                return self.result([0.,0.],"replan_cross_track_deviation",info)
            if abs(error)>.12:
                command=self.turn_command(checker,pose,error);reason="bounded_heading_correction"
            else:
                accel=self.config["execution"]["linear_acceleration_m_s2"]
                maximum=self.config["execution"]["linear_speed_m_s"]
                if sign<0:maximum=min(maximum,.12)
                velocity=max(.05,min(maximum,.9*abs(remaining),math.sqrt(2*accel*abs(remaining))))
                command=np.zeros(2)
                speed=max(velocity,max((abs(v[0]) for t,v in self.command_history if time_s-t<=.65),default=0.))
                distance=sign*(speed*.1+speed*speed/(2*accel)+.035)
                if checker.sweep(pose,distance=distance):command[0]=sign*velocity
                reason="follow_planned_translation"
        info.update(sweep_check=checker.last_reason,unknown_body_fraction=checker.last_risk)
        if command.any():self.blocked_since=None
        else:
            if self.blocked_since is None:self.blocked_since=time_s
            if time_s-self.blocked_since>.4:
                self.replan(grid,pose,target,time_s)
                reason="replan_observed_blockage"
        return self.result(command,reason,info)
