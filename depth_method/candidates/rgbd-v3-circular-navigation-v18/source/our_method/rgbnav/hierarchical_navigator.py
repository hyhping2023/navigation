"""Rolling safe transit, then position-first front-axis parking.

Transit endpoints have no observation/target-facing contract. Only the final
parking point reserves that turn. Both phases keep the same rectangular sweep,
unknown-space and braking checks; no simulator geometry enters the planner.
"""
import math
import time
import numpy as np
from .front_navigator import FrontAxisNavigator
from .curvature_map import ArcChecker
from .waypoint_navigator import wrap, TargetTurnSpace
from .object_front import front_errors


class HierarchicalNavigator(FrontAxisNavigator):
    def reset(self):
        super().reset()
        self.parking=False
        self.navigation_phase='cruise'
        self.planning_wall_s=0.
        self.goal_front_center=None
        self.position_reverse=None
        self.route_index=0
        self.failed_station_checks=0
        self.idle_anchor=None
        self.last_effective_motion_s=None
        self.exit_failure=None

    @property
    def h(self):return self.config['hierarchical']

    def record_station_detection(self,time_s,detection_count,*,accepted=True):
        super().record_station_detection(time_s,detection_count,accepted=accepted)
        # This budget belongs to the episode, not one observation station.
        # Replanning clears station_checks but must not grant unlimited retries.
        if self.station_checks[-1][1]>0:self.failed_station_checks=0
        else:self.failed_station_checks+=1

    def termination_check(self,pose,time_s):
        """Bound ineffective waiting across replans and phase transitions.

        RGB VO jitter alone cannot refresh this timer. A commanded motion must
        also produce measurable translation/rotation. A failed exit remains a
        failure; it never sets the successful ARRIVE flag.
        """
        if self.idle_anchor is None:
            self.idle_anchor=np.asarray(pose,float).copy()
            self.last_effective_motion_s=float(time_s)
        translated=(abs(self.last_command[0])>=.015
            and np.linalg.norm(pose[:2]-self.idle_anchor[:2])>=.01)
        rotated=(abs(self.last_command[1])>=.04
            and abs(wrap(pose[2]-self.idle_anchor[2]))>=.02)
        if translated or rotated:
            self.idle_anchor=np.asarray(pose,float).copy()
            self.last_effective_motion_s=float(time_s)
        if self.failed_station_checks>=self.h.get('max_failed_station_checks',6):
            return 'target_reacquisition_exhausted','target_not_reacquired'
        if time_s-self.last_effective_motion_s>=self.h.get('idle_timeout_s',3.)-1e-8:
            return 'no_effective_motion_timeout','navigation_stalled'
        return None

    def progress_failure(self,pose,time_s,target):
        if self.station_phase!='travel' or self.progress_phase!='travel':
            return super().progress_failure(pose,time_s,target)
        commanded_translation=any(abs(v[0])>=.015 for t,v in self.command_history if time_s-t<=.65)
        if commanded_translation and np.linalg.norm(pose[:2]-self.phase_anchor[:2])>=.03:
            self.phase_anchor=pose.copy();self.phase_progress_time=time_s
        return time_s-self.phase_progress_time>self.config['lattice']['no_translation_timeout_s']

    def parking_turn_clear(self,grid,pose,heading,*,reserve=True):
        # The final XY controller has a smaller stop tolerance than transit.
        checker=ArcChecker(grid)
        margin=checker.margin+(self.h['parking_reserve_m'] if reserve else 0.)
        angle=wrap(heading-pose[2]);wiggle=self.config['waypoints']['recheck_heading_reserve_rad']
        lo,hi=min(0.,angle-wiggle),max(0.,angle+wiggle)
        poses=np.tile(np.asarray(pose,float),(max(2,int(math.ceil((hi-lo)/.03))+1),1))
        poses[:,2]+=np.linspace(lo,hi,len(poses))
        return bool(checker.batch_poses(poses,margin=margin,require_known=True).all())

    def candidate_goals(self,grid,pose,target,t):
        front=target.front_pose(t,provisional=True);checker=ArcChecker(grid)
        if front is None:
            self.front_plan_kind='acquire_front_view'
            return self.standing_goals(grid,pose,target.center),False
        c,n=front['center_xy'],front['normal_xy'];tan=np.array([-n[1],n[0]])
        desired=c+self.alignment['preferred_standoff_m']*n
        near=bool(np.linalg.norm(desired-pose[:2])<=self.h['fine_planning_distance_m'])
        verified=front.get('geometry_ready',front['ready'])
        self.front_plan_kind='front_axis' if verified else 'verify_front_view'
        goals=[];rejections={'footprint':0,'final_turn':0}
        radii=self.h['parking_standoffs_m'] if near and verified else [.8,1.,1.2,1.4]
        offsets=[0.,-.025,.025] if verified else [0.,-.2,.2,-.4,.4]
        for d in radii:
            for lateral in offsets:
                xy=c+d*n+lateral*tan;yaw=math.atan2(c[1]-xy[1],c[0]-xy[0])
                if any(t-stamp<30. and np.linalg.norm(xy-point)<.15 for stamp,point in self.visited_stations) and not self.revisit_allowed(xy,pose,target,t):continue
                if not checker.pose(xy,yaw)[0]:rejections['footprint']+=1;continue
                if near and not self.parking_turn_clear(grid,[*xy,yaw],yaw):
                    rejections['final_turn']+=1;continue
                cost=2.*abs(d-self.alignment['preferred_standoff_m'])+.6*abs(lateral)
                goals.append([*xy,yaw,cost])
        self.candidate_rejections=rejections
        return np.asarray(goals,float).reshape(-1,4),near

    def replan(self,grid,pose,target,time_s,*,docking=False):
        started=time.perf_counter();confirmed=target.confirmed(time_s)
        self.mode='approach' if confirmed else 'explore'
        center=self.approach_center(target,time_s,target.fine_center(time_s)) if confirmed else None
        self.candidate_rejections={}
        goals,near=self.candidate_goals(grid,pose,target,time_s) if confirmed else (self.frontier_goals(grid,pose,time_s),False)
        # If final parking is not yet visible, move through known free space
        # toward a fresh view. These candidates never satisfy the ARRIVE gate.
        if confirmed and not len(goals):
            checker=ArcChecker(grid);direction=math.atan2(center[1]-pose[1],center[0]-pose[0]);transit=[]
            for distance in (.25,.5,.8):
                for offset in (0.,-.5,.5,-1.,1.):
                    angle=direction+offset;xy=pose[:2]+distance*np.array([math.cos(angle),math.sin(angle)])
                    if np.linalg.norm(center[:2]-xy)<.65:continue
                    if checker.pose(xy,angle)[0]:transit.append([*xy,angle,.3*np.linalg.norm(center[:2]-xy)])
            goals=np.array(transit,float).reshape(-1,4);near=False
        budget=self.h['fine_planner_budget_s'] if near else self.h['cruise_planner_budget_s']
        inspection=bool(confirmed and self.config.get('inspection_observation',{}).get('enabled')
            and (getattr(self,'view_goals_override',None) is not None or getattr(self,'primary_inspection_only',False)))
        direct=self.direct_axis_route(grid,pose,goals) if inspection else None
        if direct is not None:
            path,complete,info,selected=direct
        else:
            path,complete,info,selected=self.planner.plan(grid,pose,goals,require_goal_turn=False,budget_s=budget,
                goal_turn_validator=(lambda q,yaw:self.parking_turn_clear(grid,q,yaw)) if near or inspection else None,
                precise=near or inspection,retain_goal_rotation=inspection)
        parking=False
        if complete and near and selected is not None:
            front=target.front_pose(time_s,provisional=True)
            if front is not None:
                # A near observation can verify geometry before it is accurate
                # enough for ARRIVE; it must not become a rolling endpoint loop.
                parking=self.parking_turn_clear(grid,[*selected[:2],path[-1,2]],selected[2])
        self.plan_id+=1;self.last_plan=time_s;self.plan_start=pose.copy();self.plan_info=info
        self.goal=None;self.path_se2=np.empty((0,3));self.parking=False
        if len(path):
            lengths=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(path[:,:2],axis=0),axis=1))]
            endpoint=complete and selected is not None and lengths[-1]<=self.h['transit_horizon_m']+.2
            if endpoint:
                self.path_se2=path;self.goal=selected.copy();self.parking=bool(parking)
            elif lengths[-1]>=.04:
                index=max(1,int(np.searchsorted(lengths,self.h['transit_horizon_m'],side='right')-1))
                self.path_se2=path[:index+1];self.goal=path[index].copy()
            elif len(path)>1:
                self.path_se2=path;self.goal=path[-1].copy()
            if self.goal is not None:
                self.station_heading=math.atan2(center[1]-self.goal[1],center[0]-self.goal[0]) if confirmed else self.goal[2]
                self.goal[2]=self.path_se2[-1,2]
        self.path=self.path_se2[:,:2];self.plan_complete=bool(complete)
        self.navigation_phase='fine_position' if self.parking else 'cruise'
        self.station_phase='travel';self.station_reserved=self.parking;self.station_radius=None
        self.station_id+=int(self.goal is not None);self.station_checks=[];self.arrival_stamps.clear()
        self.goal_role='transit';self.goal_center=center.copy() if confirmed else None
        self.goal_front_center=center.copy() if confirmed else None
        self.controller.reset();self.planning_wall_s=time.perf_counter()-started
        self.position_reverse=None
        self.route_index=0
        self.plan_info.update(planner_budget_s=budget,planning_total_wall_s=self.planning_wall_s,
            navigation_phase=self.navigation_phase,station_rotation_reserved=self.parking,
            candidate_rejections=self.candidate_rejections,station_id=self.station_id)
        if inspection:self.record_region_plan(selected,complete)

    def output(self,command,reason,info,*,failure=None,terminal=False):
        info.update(navigation_phase=self.navigation_phase,parking_goal=self.parking,
            planning_total_wall_s=self.planning_wall_s,
            observation_cycle='rolling_transit_then_position_brake_rotate_verify',
            motion_constraints='checked_curves_and_braking_at_each_RGB_update')
        info['termination_watchdog']=dict(
            consecutive_failed_station_checks=self.failed_station_checks,
            maximum_failed_station_checks=self.h.get('max_failed_station_checks',6),
            idle_seconds=max(0.,self.time_s-self.last_effective_motion_s) if self.last_effective_motion_s is not None else 0.,
            idle_timeout_s=self.h.get('idle_timeout_s',3.),
            failure_latched=self.exit_failure is not None)
        result=super().output(command,reason,info,failure=failure,terminal=terminal)
        result['controller_state']['observation_cycle']='rolling_transit_then_position_brake_rotate_verify'
        return result

    def step(self,grid,geometry,target,time_s):
        self.time_s=time_s;T=geometry.map_from_base
        pose=np.r_[T[:2,3],math.atan2(T[1,0],T[0,0])];checker=ArcChecker(grid)
        confirmed=target.confirmed(time_s);front=target.front_pose(time_s,provisional=True)
        self.active_front=front
        bearing=self.target_bearing(target,pose,time_s) if confirmed else 0.
        fine=target.fine_center(time_s) if confirmed else None
        distance=float(np.linalg.norm(fine[:2]-pose[:2])) if fine is not None else None
        info=dict(pose_xy=pose[:2].tolist(),pose_yaw=float(pose[2]),target_confirmed=confirmed,
            target_center_range_m=distance,target_center_bearing_error_rad=bearing,
            station_target_heading_rad=wrap(pose[2]+bearing),segmentation_source_age_s=float(time_s-target.last_seen),
            effective_margin_m=checker.margin,front_plan_kind=self.front_plan_kind,
            front_pose_ready=bool(front is not None and front['ready']),
            arrival_contract='front_axis_distance_normal_heading_and_fresh_views')
        if front is not None:info['front_errors']=front_errors(front,pose,self.alignment['preferred_standoff_m'])
        if self.terminal:return self.output([0.,0.],'arrival_latched',info,terminal=True)
        if self.exit_failure is not None:
            return self.output([0.,0.],self.exit_failure[0],info,failure=self.exit_failure[1])
        if not geometry.tracked:
            if self.lost_since is None:self.lost_since=time_s
            return self.output([0.,0.],'visual_tracking_lost',info,
                failure='localization_lost' if time_s-self.lost_since>self.p['lost_timeout_s'] else None)
        self.lost_since=None
        if not self.scan_complete:
            if self.scan_start is None:self.scan_start=time_s
            if self.last_yaw is not None:self.scan_travel+=abs(wrap(pose[2]-self.last_yaw))
            self.last_yaw=pose[2]
            self.covered[int(((pose[2]+math.pi)%(2*math.pi))/(2*math.pi)*12)%12]=True
            if confirmed and time_s-self.last_plan>=1.:
                self.replan(grid,pose,target,time_s)
            if self.goal is not None or self.scan_travel>2*math.pi-.12 or time_s-self.scan_start>=self.p['initial_scan_timeout_s']:
                self.scan_complete=True;self.station_phase='travel'
                self.scan_exit_reason='reachable_safe_transit' if self.goal is not None else 'panorama_complete'
            else:
                for sign in (self.scan_direction,-self.scan_direction):
                    command=np.array([0.,sign*.7])
                    if checker.controls(pose,command[None],.25) or checker.motion(pose,command,.35,observation=True):
                        self.scan_direction=sign;return self.output(command,'initial_panorama',info)
                return self.output([0.,0.],'initial_scan_obstructed',info)
        exit_failure=self.termination_check(pose,time_s)
        if exit_failure is not None:
            self.exit_failure=exit_failure
            return self.output([0.,0.],exit_failure[0],info,failure=exit_failure[1])
        if self.progress_failure(pose,time_s,target):
            return self.output([0.,0.],'no_navigation_progress',info,failure='navigation_stalled')
        if self.plan_start is None or (self.goal is None and time_s-self.last_plan>=.6):
            self.replan(grid,pose,target,time_s)
        if confirmed and self.mode!='approach':self.replan(grid,pose,target,time_s)
        if self.goal is None:return self.no_station_result(grid,pose,target,time_s,info)
        remaining=float(np.linalg.norm(self.goal[:2]-pose[:2]))
        info.update(goal_pose=self.goal.tolist(),goal_distance_m=remaining)
        if self.station_phase=='travel':
            local_goal=None;local_path=None
            if self.parking and remaining<self.h['parking_tolerance_m'] and self.parking_turn_clear(grid,pose,wrap(pose[2]+bearing),reserve=False):
                self.station_phase='settle';self.station_started=time_s
                return self.output([0.,0.],'brake_at_near_target_position',info)
            # Preserve explicit rotation edges of the precise SE2 route. An
            # XY lookahead can otherwise skip them and approach a tight parking
            # spot with an orientation that was never checked by the search.
            if self.parking:
                while self.route_index<len(self.path_se2)-1:
                    a,b=self.path_se2[self.route_index:self.route_index+2]
                    if np.linalg.norm(a[:2]-b[:2])<1e-6:
                        error=wrap(b[2]-pose[2])
                        if np.linalg.norm(pose[:2]-a[:2])>=.06:
                            self.replan(grid,pose,target,time_s)
                            return self.output([0.,0.],'precise_route_position_deviation',info)
                        if np.linalg.norm(pose[:2]-a[:2])<.06 and abs(error)>.05:
                            command=self.turn(checker,pose,error)
                            if not command.any() and time_s-self.last_plan>.6:self.replan(grid,pose,target,time_s)
                            return self.output(command,'follow_precise_route_rotation',info)
                        self.route_index+=1
                    elif np.linalg.norm(pose[:2]-b[:2])<.018:self.route_index+=1
                    else:
                        local_goal=b.copy();local_path=self.path_se2[self.route_index:self.route_index+2]
                        break
            only_turn=np.max(np.linalg.norm(self.path_se2[:,:2]-self.path_se2[0,:2],axis=1))<.02
            if only_turn and remaining<.03 and abs(wrap(self.goal[2]-pose[2]))>.06:
                return self.output(self.turn(checker,pose,wrap(self.goal[2]-pose[2])),'transit_route_heading',info)
            if not self.parking and remaining<self.h['rolling_replan_distance_m']:
                if time_s-self.last_plan>=.3:
                    self.replan(grid,pose,target,time_s)
                    if self.goal is None:return self.no_station_result(grid,pose,target,time_s,info)
                    remaining=float(np.linalg.norm(self.goal[:2]-pose[:2]))
                    info.update(goal_pose=self.goal.tolist(),goal_distance_m=remaining)
            self.controller.last_command=self.last_command.copy()
            direction=wrap(math.atan2(self.goal[1]-pose[1],self.goal[0]-pose[0])-pose[2])
            longitudinal=min(abs(direction),abs(wrap(direction-math.pi)))<.4
            if local_goal is not None:
                # Track the planned backout/curve BEFORE aiming at the final
                # XY. A valid nonholonomic route may temporarily increase the
                # distance to a parking point only centimeters away.
                command,control=self.controller.command(grid,pose,local_path,local_goal)
                control['precise_tracker_reason']=control['reason']
                control['reason']='follow_precise_route_translation'
                control['precise_route_node']=self.route_index+1
                control['precise_route_node_pose']=local_goal.tolist()
            elif self.parking and remaining<.1 and longitudinal:
                # Signed XY feedback does not impose the final object yaw.
                command=self.position_command(pose,remaining)
                if checker.controls(pose,command[None],.25):control={'reason':'parking_position_feedback'}
                else:command,control=self.controller.command(grid,pose,self.path_se2,self.goal)
            else:
                command,control=self.controller.command(grid,pose,self.path_se2,self.goal)
            self.controller_preview=self.controller.preview.copy();info.update(control)
            if command.any():self.blocked_start=None
            elif self.blocked_start is None:self.blocked_start=time_s
            elif time_s-self.blocked_start>.6 and time_s-self.last_plan>.6:self.replan(grid,pose,target,time_s)
            return self.output(command,control['reason'],info)
        if self.station_phase=='settle':
            if time_s-self.station_started<self.h['parking_settle_s']:
                return self.output([0.,0.],'final_parking_braking',info)
            self.station_phase='align';self.navigation_phase='final_alignment'
        if self.station_phase=='align':
            error=self.alignment_error(target,pose,time_s,bearing) if confirmed else wrap(self.station_heading-pose[2])
            info['station_required_turn_heading_rad']=wrap(pose[2]+error)
            if not self.parking_turn_clear(grid,pose,wrap(pose[2]+error),reserve=False):
                self.visited_stations.append((time_s,pose[:2].copy()));self.visited_stations=self.visited_stations[-20:]
                self.replan(grid,pose,target,time_s)
                return self.output([0.,0.],'final_turn_blocked_replan',info)
            if abs(error)>.015:return self.output(self.turn(checker,pose,error),'rotate_after_position_reached',info)
            self.station_phase='observe';self.observe_started=time_s;self.station_checks=[]
            return self.output([0.,0.],'request_fresh_station_detection',info)
        if self.station_phase=='observe':
            checks=[(t,n) for t,n in self.station_checks if t>=self.observe_started]
            good=[t for t,n in checks if n and time_s-target.last_seen<.6]
            if len(checks)>=2:
                if len(good)>=2 and self.arrival_ready(target,pose,time_s,distance,bearing):
                    self.goal_role='precision';self.dock_refined=True;self.terminal=True
                    return self.output([0.,0.],'visual_approach_complete',info,terminal=True)
                if good and self.final_position_ready(target,pose,time_s,distance) and self.observation_alignment_needed(target,pose,time_s,bearing):
                    self.station_phase='align'
                    return self.output([0.,0.],'refine_final_heading',info)
                self.visited_stations.append((time_s,pose[:2].copy()));self.visited_stations=self.visited_stations[-20:]
                self.replan(grid,pose,target,time_s)
                return self.output([0.,0.],'fresh_station_observation_replan',info)
            return self.output([0.,0.],'await_fresh_station_detection',info)
        raise RuntimeError(self.station_phase)

    def position_command(self,pose,remaining):
        delta=self.goal[:2]-pose[:2];bearing=wrap(math.atan2(delta[1],delta[0])-pose[2])
        if self.position_reverse is None:self.position_reverse=abs(bearing)>math.pi/2 and self.config['execution']['allow_backward']
        # Retain the approach direction around +/-90 degrees, rather than
        # alternating forward/reverse headings on centimeter-scale VO noise.
        if self.position_reverse and abs(bearing)<1.:self.position_reverse=False
        elif not self.position_reverse and abs(bearing)>2.1 and self.config['execution']['allow_backward']:self.position_reverse=True
        reverse=self.position_reverse
        error=wrap(bearing-math.pi) if reverse else bearing
        speed=min(.12 if reverse else .18,max(.015,1.4*(remaining-.006)))
        return np.array([(-speed if reverse else speed)*max(0.,math.cos(error)) if abs(error)<.5 else 0.,
            np.clip(2.5*error,-.7,.7)])
