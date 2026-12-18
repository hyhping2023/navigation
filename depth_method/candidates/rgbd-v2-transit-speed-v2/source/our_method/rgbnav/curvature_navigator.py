"""Target-priority continuous approach, curved travel, then visual docking."""
import math
import numpy as np
from .lattice_navigator import LatticeNavigator
from .arc_planner import ArcPlanner
from .curvature_map import ArcChecker
from .predictive_controller import PredictiveController


class CurvatureNavigator(LatticeNavigator):
    def __init__(self,config):
        super().__init__(config);self.planner=ArcPlanner(config);self.controller=PredictiveController(config)

    def reset(self):
        super().reset();self.last_target_center=None;self.plan_start=None
        self.scan_exit_reason=None;self.arrival_stamps=set();self.blocked_start=None
        self.controller_preview=np.empty((0,3))
        self.dock_refined=False
        self.goal_role="none";self.goal_center=None
        if hasattr(self,"controller"):self.controller.reset()

    def standing_goals(self,grid,pose,center,*,precision=False):
        checker=ArcChecker(grid);goals=[]
        direction=math.atan2(pose[1]-center[1],pose[0]-center[0])
        preferred=self.p['preferred_standoff_m']
        for radius in self.p['target_standoff_candidates_m']:
            if precision and radius>preferred+.10:continue
            for offset in np.linspace(-math.pi,math.pi,32,endpoint=False):
                angle=direction+offset;xy=center[:2]+radius*np.array([math.cos(angle),math.sin(angle)])
                yaw=math.atan2(center[1]-xy[1],center[0]-xy[0])
                if checker.pose(xy,yaw,'move')[0]:goals.append([*xy,yaw,2.*abs(radius-preferred)])
        return np.asarray(goals,float).reshape(-1,4)

    def target_goals(self,grid,pose,target):
        return self.standing_goals(grid,pose,target.center)

    def replan(self,grid,pose,target,time_s,*,docking=False):
        approach=target.confirmed(time_s);self.mode="approach" if approach else "explore"
        fine=target.fine_center(time_s) if approach else None
        center=fine if docking and fine is not None else target.center
        goals=self.standing_goals(grid,pose,center,precision=docking) if approach else self.frontier_goals(grid,pose,time_s)
        self.goal_role="precision" if docking and fine is not None else "transit" if approach else "search"
        if approach and not len(goals):
            # Locally observed approach points may reveal more free space.
            # They are transit points and can never trigger ARRIVE. Semantic
            # relevance does not participate after target confirmation.
            checker=ArcChecker(grid);delta=center[:2]-pose[:2];distance=np.linalg.norm(delta)
            direction=delta/max(distance,1e-8);candidates=[]
            for step in (.12,.24,.36):
                if distance-step<min(self.p['target_standoff_candidates_m']):continue
                xy=pose[:2]+step*direction;yaw=math.atan2(direction[1],direction[0])
                if checker.pose(xy,yaw,'move')[0]:candidates.append([*xy,yaw,.36-step])
            goals=np.asarray(candidates,float).reshape(-1,4);self.goal_role="transit"
        if goals.shape[1]==3:goals=np.column_stack((goals,np.zeros(len(goals))))
        if docking:goals[:,3]*=2.
        path,complete,info,selected=self.planner.plan(grid,pose,goals)
        self.plan_id+=1;self.last_plan=time_s;self.plan_start=pose.copy();self.plan_info=info
        self.path_se2=path;self.path=path[:,:2];self.plan_complete=complete
        self.goal=selected if complete else (path[-1].copy() if len(path) else None)
        self.last_target_center=target.center.copy() if approach else None
        self.goal_center=center.copy() if approach else None
        self.dock_refined=bool(complete and self.goal_role=='precision')

    def output(self,command,reason,info,*,failure=None,terminal=False):
        info.update(stage=info.get("stage",self.mode),scan_exit_reason=self.scan_exit_reason,
                    path_points=len(self.path_se2),controller_preview_poses=len(self.controller_preview),
                    docking_goal_refined=self.dock_refined,goal_role=self.goal_role,
                    map_roles={"obstacles":"reachability_path_speed_and_collision_gate",
                               "semantics":"unconfirmed_target_search_direction_only",
                               "segmentation":"near_position_and_final_center_bearing"})
        return self.result(command,reason,info,failure=failure,terminal=terminal)

    def step(self,grid,geometry,target,time_s):
        self.time_s=time_s;T=geometry.map_from_base
        pose=np.array([*T[:2,3],math.atan2(T[1,0],T[0,0])]);checker=ArcChecker(grid)
        confirmed=target.confirmed(time_s)
        info={"pose_xy":pose[:2].tolist(),"pose_yaw":pose[2],"effective_margin_m":checker.margin,
              "global_drift_soft_margin_m":grid.config["robot"]["obstacle_margin_m"]+grid.uncertainty_m,
              "target_confirmed":confirmed,"motion_constraints":"differential_drive_curved_rectangular_sweep"}
        if confirmed:
            fine=target.fine_center(time_s)
            info.update(target_center_range_m=float(np.linalg.norm(fine[:2]-pose[:2])) if fine is not None else None,
                target_center_bearing_error_rad=target.bearing_error(pose,time_s),
                segmentation_source_age_s=float(time_s-target.last_seen))
        if self.terminal:return self.output([0.,0.],"arrival_latched",info,terminal=True)
        if not geometry.tracked:
            if self.lost_since is None:self.lost_since=time_s
            return self.output([0.,0.],"visual_tracking_lost",info,
                failure="localization_lost" if time_s-self.lost_since>self.p["lost_timeout_s"] else None)
        self.lost_since=None
        if self.last_yaw is not None and not self.scan_complete:
            self.scan_travel+=abs(math.atan2(math.sin(pose[2]-self.last_yaw),math.cos(pose[2]-self.last_yaw)))
        self.last_yaw=pose[2]
        self.covered[int(((pose[2]+math.pi)%(2*math.pi))/(2*math.pi)*12)%12]=True
        if self.scan_start is None:self.scan_start=time_s
        if not self.scan_complete:
            early=(confirmed and time_s-target.last_seen<self.config["landmarks"]["freshness_s"] and
                   checker.motion(pose,(.1,0.),.5) and len(self.standing_goals(grid,pose,target.center,precision=True))>0)
            full=self.covered.sum()==12 or self.scan_travel>=2*math.pi-.12
            if early or full or time_s-self.scan_start>=self.p["initial_scan_timeout_s"]:
                self.scan_complete=True;self.scan_exit_reason="confirmed_target_priority" if early else ("panorama_complete" if full else "scan_budget")
                self.progress_anchor=(pose[:2].copy(),time_s)
                self.controller.last_command=self.last_command.copy()
            else:
                for sign in (self.scan_direction,-self.scan_direction):
                    command=np.array([0.,sign*.7])
                    if checker.controls(pose,np.tile(command,(3,1)),.2):
                        # Unknown body corners are allowed only during initial
                        # observation turns, with the same logged 25% budget.
                        self.scan_direction=sign
                        return self.output(command,"initial_panorama",info)
                    if checker.motion(pose,command,.35,observation=True):
                        self.scan_direction=sign
                        return self.output(command,"initial_panorama",info)
                if self.scan_blocked_since is None:self.scan_blocked_since=time_s
                if time_s-self.scan_blocked_since<1.:
                    return self.output([0.,0.],"initial_scan_obstructed",info)
                self.scan_complete=True;self.scan_exit_reason="scan_obstructed"
                self.progress_anchor=(pose[:2].copy(),time_s)
        if self.progress_anchor is None or np.linalg.norm(pose[:2]-self.progress_anchor[0])>.10:
            self.progress_anchor=(pose[:2].copy(),time_s)
        if time_s-self.progress_anchor[1]>self.config["lattice"]["no_translation_timeout_s"]:
            return self.output([0.,0.],"no_translation_progress",info,failure="navigation_stalled")
        new_target=confirmed and self.mode!="approach"
        moved=self.plan_start is not None and np.linalg.norm(pose[:2]-self.plan_start[:2])>.08
        end_near=len(self.path_se2)>0 and np.linalg.norm(pose[:2]-self.path_se2[-1,:2])<.25
        only_turn=len(self.path_se2)>1 and np.max(np.linalg.norm(self.path_se2[:,:2]-self.path_se2[0,:2],axis=1))<.02
        turn_done=only_turn and abs(math.atan2(math.sin(self.path_se2[-1,2]-pose[2]),math.cos(self.path_se2[-1,2]-pose[2])))<.08
        partial_done=(not self.plan_complete or self.mode=="explore") and end_near and (moved or turn_done)
        shifted=(confirmed and self.last_target_center is not None and
                 np.linalg.norm(target.center[:2]-self.last_target_center[:2])>.35)
        stale_empty=not len(self.path_se2) and time_s-self.last_plan>1.
        if new_target or self.plan_start is None or stale_empty or ((partial_done or shifted) and time_s-self.last_plan>1.):
            self.replan(grid,pose,target,time_s)
        info["goal_pose"]=self.goal.tolist() if self.goal is not None else None
        if self.mode=="approach" and self.plan_complete and self.goal is not None:
            distance=float(np.linalg.norm(self.goal[:2]-pose[:2]))
            fresh=time_s-target.last_seen<self.config["landmarks"]["freshness_s"]
            fine=target.fine_center(time_s)
            target_range=float(np.linalg.norm(fine[:2]-pose[:2])) if fine is not None else None
            range_ok=target_range is not None and min(self.p['target_standoff_candidates_m'])-.06<=target_range<=self.p['preferred_standoff_m']+.10
            fine_shifted=(fine is not None and self.goal_center is not None and np.linalg.norm(fine[:2]-self.goal_center[:2])>.12)
            if distance<.30 and fresh and fine is not None and time_s-self.last_plan>.5 and (not self.dock_refined or (distance<.10 and (not range_ok or fine_shifted))):
                # Refine after closer RGB geometry, without a minimum travel
                # requirement. A deadband prevents chasing every center update.
                self.replan(grid,pose,target,time_s,docking=True)
                info["goal_pose"]=self.goal.tolist() if self.goal is not None else None
                distance=float(np.linalg.norm(self.goal[:2]-pose[:2])) if self.goal is not None else float("inf")
            info["goal_distance_m"]=distance if np.isfinite(distance) else None
            info['target_center_range_m']=target_range
            info['target_center_bearing_error_rad']=target.bearing_error(pose,time_s)
            info['segmentation_source_age_s']=float(time_s-target.last_seen)
            info["stage"]="dock" if distance<self.config["curvature"]["dock_distance_m"] else "cruise"
            if self.plan_complete and self.dock_refined and range_ok and distance<self.config["curvature"]["dock_position_tolerance_m"]:
                info["stage"]="visual_align";error=target.bearing_error(pose,time_s)
                info["heading_error_rad"]=error
                fresh=time_s-target.last_seen<self.config["landmarks"]["freshness_s"]
                if abs(error)<.07 and fresh:
                    self.arrival_stamps.add(float(target.last_seen))
                    if len(self.arrival_stamps)>=2:
                        self.terminal=True
                        return self.output([0.,0.],"visual_approach_complete",info,terminal=True)
                else:self.arrival_stamps.clear()
                if self.verify_start is None:self.verify_start=time_s
                if time_s-self.verify_start>5.:
                    return self.output([0.,0.],"target_not_reacquired",info,failure="target_not_reacquired")
                command=np.array([0.,np.clip(1.4*error,-.5,.5)]) if abs(error)>.04 else np.zeros(2)
                if not checker.controls(pose,command[None],.25):command[:]=0.
                self.controller.last_command=command.copy()
                return self.output(command,"terminal_visual_alignment" if command.any() else "confirm_visual_arrival",info)
            self.verify_start=None;self.arrival_stamps.clear()
        if not len(self.path_se2):
            return self.output([0.,0.],"waiting_for_feasible_curved_path",info)
        only_turn=len(self.path_se2)>1 and np.max(np.linalg.norm(self.path_se2[:,:2]-self.path_se2[0,:2],axis=1))<.02
        turn_done=only_turn and abs(math.atan2(math.sin(self.path_se2[-1,2]-pose[2]),math.cos(self.path_se2[-1,2]-pose[2])))<.08
        if only_turn and not turn_done:
            error=math.atan2(math.sin(self.path_se2[-1,2]-pose[2]),math.cos(self.path_se2[-1,2]-pose[2]))
            command=np.array([0.,np.clip(1.4*error,-.7,.7)])
            if not checker.controls(pose,command[None],.25):command[:]=0.
            return self.output(command,"necessary_in_place_turn",info)
        self.controller.last_command=self.last_command.copy()
        command,control=self.controller.command(grid,pose,self.path_se2,self.goal if self.plan_complete else None)
        self.controller_preview=self.controller.preview.copy();info.update(control)
        if command.any():self.blocked_start=None
        else:
            if self.blocked_start is None:self.blocked_start=time_s
            if time_s-self.blocked_start>.5 and time_s-self.last_plan>.8:
                self.replan(grid,pose,target,time_s)
        return self.output(command,control["reason"],info)
