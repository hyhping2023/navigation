"""Mobile inspection endpoints, settled posture, then fresh source detection."""
import math
import numpy as np

from .v75_transitions import V75TransitionsNavigator
from .forward_controller import ForwardRouteController
from .clearance_recovery import RecoveryChecker
from .checked_connections import checked_inspection_connection
from .depth_safety import reachable_prefix
from .inspection_observation import observation_departure,StoppedAlignment
from .laser_front import laser_pose_quality
from .waypoint_navigator import wrap


class InspectionController(ForwardRouteController):
    def __init__(self,config,owner):
        self.owner=owner
        super().__init__(config)

    def command(self,grid,pose,path,goal=None,*,parking=False,terminal_stop=False):
        stop=terminal_stop or (self.owner.using_target_view and self.owner.inspection_route_complete)
        return super().command(grid,pose,path,goal,parking=parking,terminal_stop=stop)


class V75InspectionNavigator(V75TransitionsNavigator):
    def __init__(self,config):
        super().__init__(config)
        self.controller=InspectionController(config,self)

    def reset(self):
        super().reset()
        self.controller=InspectionController(self.config,self)
        self.inspection_route_complete=False
        self.inspection_state=None;self.inspection_alignment=None
        self.inspection_checks=[];self.inspection_last_check=-math.inf
        self.inspection_last_result=None;self.inspection_transactions=0
        self.inspection_replans_suppressed=0
        self._mobility_map_stamp=None;self._mobility_cache={}

    @property
    def inspection_settings(self):return self.config['inspection_observation']

    def mobility(self,grid,pose):
        stamp=(grid.time,getattr(grid,'revision',None))
        if stamp!=self._mobility_map_stamp:
            self._mobility_map_stamp=stamp;self._mobility_cache={}
        key=tuple(np.asarray(pose,float))
        if key not in self._mobility_cache:self._mobility_cache[key]=observation_departure(grid,pose)
        return self._mobility_cache[key]

    def inspection_goals(self,grid,pose,target,t):
        goals=super().inspection_goals(grid,pose,target,t)
        if not len(goals):return goals
        # Apply the parent's cooldown to frontal additions as well.
        valid=np.ones(len(goals),bool)
        for stamp,previous in self.inspection_history:
            if t-stamp<self.continuous['view_retry_cooldown_s']:
                valid&=np.linalg.norm(goals[:,:2]-previous[:2],axis=1)>.20
        goals=goals[valid].copy()
        for goal in goals:
            if self.mobility(grid,goal[:3])[0] is None:
                goal[3]+=self.inspection_settings['immobility_cost_m']
        # Nonmobile intents remain available for budgeted rolling prefixes.
        # Only complete observation endpoints require a departure certificate.
        return goals

    def direct_axis_route(self,grid,pose,goals):
        if self.view_goals_override is not None or self.primary_inspection_only:
            eligible=[q for q in goals if self.mobility(grid,q[:3])[0] is not None]
            return checked_inspection_connection(grid,pose,np.asarray(eligible).reshape(-1,4))
        return super().direct_axis_route(grid,pose,goals)

    def parking_turn_clear(self,grid,pose,heading,*,reserve=True):
        if not super().parking_turn_clear(grid,pose,heading,reserve=reserve):return False
        if reserve and (self.view_goals_override is not None or self.primary_inspection_only):
            return self.mobility(grid,np.r_[np.asarray(pose)[:2],heading])[0] is not None
        return True

    def record_region_plan(self,selected,complete):
        super().record_region_plan(selected,complete)
        context=self.view_goals_override is not None or self.primary_inspection_only
        self.inspection_route_complete=bool(context and complete and selected is not None and self.goal is not None
            and len(self.path_se2)
            and np.linalg.norm(self.goal[:2]-np.asarray(selected)[:2])<1e-7
            and abs(wrap(self.goal[2]-selected[2]))<1e-7
            and np.linalg.norm(self.path_se2[-1,:2]-np.asarray(selected)[:2])<1e-7
            and abs(wrap(self.path_se2[-1,2]-selected[2]))<1e-7)
        if self.inspection_route_complete:
            path,info=self.mobility(self._grid,self.goal[:3])
            self.plan_info.update(inspection_departure_required=True,
                inspection_departure_path=None if path is None else path.tolist(),inspection_departure_info=info)

    def rolling_ready(self,pose):
        if self.using_target_view and self.inspection_route_complete:return False
        return super().rolling_ready(pose)

    def replan(self,grid,pose,target,t,*,docking=False):
        if self.inspection_state is not None:
            self.inspection_replans_suppressed+=1;return
        self.inspection_route_complete=False
        return super().replan(grid,pose,target,t,docking=docking)

    def station_detection_due(self,t):
        if self.inspection_state is not None:
            return bool(self.inspection_state['phase']=='observe'
                and self.precision_quality_good
                and t-self.inspection_last_check>=self.inspection_settings['check_period_s']-1e-8)
        return super().station_detection_due(t)

    def record_station_detection(self,time_s,detection_count,*,accepted=True):
        previous_failures=self.failed_station_checks
        super().record_station_detection(time_s,detection_count,accepted=accepted)
        state=self.inspection_state
        if state is not None and state['phase']=='observe' and time_s>=state['observation_started_s']:
            # A search view can legitimately miss the object. Its bounded
            # observation/approach budgets apply, not the ARRIVE retry budget.
            self.failed_station_checks=0 if accepted and detection_count else previous_failures
            self.inspection_last_check=time_s
            self.inspection_checks.append(dict(time_s=float(time_s),count=int(detection_count),accepted=bool(accepted)))

    def command_checker(self,grid):
        if self.inspection_state is not None:return RecoveryChecker(grid)
        return super().command_checker(grid)

    def finish_inspection(self,pose,t,result):
        self.inspection_last_result=dict(self.inspection_state,result=result,finished_s=float(t),
            checks=list(self.inspection_checks),actual_pose=pose.tolist())
        self.inspection_history.append((t,pose.copy()))
        self.inspection_state=None;self.inspection_alignment=None;self.inspection_checks=[]
        self.inspection_route_complete=False
        self.clear_travel_route();self.using_target_view=False;self.parking=False
        self.station_phase='travel';self.station_checks=[]
        self.planning_trigger='fresh_inspection_complete_from_actual_stopped_pose'

    def inspection_step(self,grid,geometry,target,t,pose):
        state=self.inspection_state
        for check in self.inspection_checks:
            if abs(check['time_s']-t)<1e-8:check['source_pose_good']=bool(self.precision_quality_good)
        failure=self.termination_check(pose,t)
        if failure:
            self.finish_inspection(pose,t,failure[0])
            return self.output([0.,0.],failure[0],{},failure=failure[1])
        if not self.precision_quality_good:
            maximum=self.inspection_settings['angular_settle_timeout_s']+self.inspection_settings['fresh_observation_timeout_s']
            if t-state['started_s']>maximum:
                self.finish_inspection(pose,t,'inspection_pose_quality_timeout')
                return self.output([0.,0.],'inspection_pose_quality_timeout',{})
            return self.output([0.,0.],'inspection_wait_for_reliable_pose',{})
        if state['phase']=='align':
            command,info=self.inspection_alignment.command(pose,self.safety_velocity,state['heading_rad'],t)
            if info.get('failure'):
                self.finish_inspection(pose,t,info['failure'])
                return self.output([0.,0.],'inspection_alignment_exhausted',{})
            if info['complete']:
                state.update(phase='observe',observation_started_s=float(t))
                self.inspection_last_check=-math.inf;self.inspection_checks=[]
                state['actual_departure_available']=self.mobility(grid,pose)[0] is not None
                return self.output([0.,0.],'inspection_request_fresh_detection',{})
            return self.output(command,info.get('reason','inspection_alignment'),{})
        state['actual_departure_available']=self.mobility(grid,pose)[0] is not None
        fresh=bool(self.inspection_checks and self.inspection_checks[-1]['accepted']
            and self.inspection_checks[-1].get('source_pose_good')
            and self.inspection_checks[-1]['count']>0 and getattr(target,'visual_horizontal_complete',False)
            and getattr(target,'visual_last_seen',-math.inf)>=state['observation_started_s'])
        expired=t-state['observation_started_s']>=self.inspection_settings['fresh_observation_timeout_s']
        if fresh or expired:
            self.finish_inspection(pose,t,'fresh_complete_target' if fresh else 'fresh_view_exhausted')
            return self.output([0.,0.],'inspection_fresh_view_complete',{})
        return self.output([0.,0.],'inspection_wait_for_current_source_detection',{})

    def step(self,grid,geometry,target,t):
        self.update_actuator_velocity(t)
        base=geometry.map_from_base;pose=np.r_[base[:2,3],math.atan2(base[1,0],base[0,0])]
        self._grid,self._pose,self.time_s=grid,pose,t;self.actual_target=self._raw_target=target
        self.precision_quality_good=laser_pose_quality(geometry,t,self.docking)
        available=target.confirmed(t) or getattr(target,'pursuit',lambda stamp:None)(t) is not None
        if not available and (self.using_target_view or self.inspection_route_complete or self.inspection_state is not None):
            if self.inspection_state is not None:self.finish_inspection(pose,t,'target_information_expired')
            else:
                self.clear_travel_route();self.inspection_route_complete=False
        if self.inspection_state is not None and (not geometry.tracked or self.emergency_brake_started is not None
                or self.clearance_recovery.active or self.exit_failure is not None):
            self.finish_inspection(pose,t,'interrupted_by_navigation_safety')
        if (self.inspection_state is None and self.scan_complete and self.using_target_view
                and not self.terminal and not self.region_captured
                and self.inspection_route_complete and self.goal is not None and geometry.tracked
                and (not self.inspection_settings.get('finish_route_before_feedback',False)
                    or (len(self.path_se2)>0 and self.controller.cursor>=len(self.path_se2)-1))
                and self.precision_quality_good and self.station_phase=='travel'
                and not self.clearance_recovery.active and self.emergency_brake_started is None
                and self.exit_failure is None
                and np.linalg.norm(self.goal[:2]-pose[:2])<=self.inspection_settings['endpoint_radius_m']
                and self.remaining_route_length(pose)<=self.inspection_settings['endpoint_radius_m']
                and reachable_prefix(RecoveryChecker(grid),pose,self.safety_velocity,[0.,0.],.35)):
            self.inspection_state=dict(phase='align',started_s=float(t),heading_rad=float(self.goal[2]),
                planned_pose=self.goal.tolist(),arrival_permission=False)
            self.inspection_alignment=StoppedAlignment(self.config,timeout_s=self.inspection_settings['angular_settle_timeout_s'])
            self.inspection_transactions+=1
        if self.inspection_state is not None:
            self.update_terminal_front(geometry,target,t)
            return self.inspection_step(grid,geometry,target,t,pose)
        return super().step(grid,geometry,target,t)

    def output(self,command,reason,info,*,failure=None,terminal=False):
        info.update(inspection_observation_active=self.inspection_state is not None,
            inspection_transaction=None if self.inspection_state is None else dict(self.inspection_state),
            inspection_transactions=self.inspection_transactions,
            inspection_last_result=self.inspection_last_result,
            inspection_full_route_selected=self.inspection_route_complete,
            inspection_replans_suppressed=self.inspection_replans_suppressed)
        return super().output(command,reason,info,failure=failure,terminal=terminal)
