"""Owned frontal observation and checked emergency braking transitions.

Explicit configuration selects these transitions; the original V7.5 r1 and
stable V7.3 behavior remain available without the new transition flag.
"""
import math
import numpy as np
from rgbnav.v75_navigator import V75Navigator
from rgbnav.clearance_recovery import ClearanceRecovery,RecoveryChecker
from rgbnav.depth_safety import reachable_prefix,zero_command_stopping_pose
from rgbnav.laser_front import laser_pose_quality
from rgbnav.geometry import camera_intrinsics
from .frontal_confirmation import FrontalConfirmation


class V75TransitionsNavigator(V75Navigator):
    def reset(self):
        super().reset()
        settings=self.config.get('docking_transitions',{})
        self.frontal_confirmation=FrontalConfirmation(
            maximum_seconds=settings.get('frontal_confirmation_seconds',2.5),
            turn_rad=settings.get('frontal_confirmation_turn_rad',.08))
        if settings.get('source_relative_frustum_views'):
            from .frustum_confirmation import FrustumConfirmation
            self.frontal_confirmation=FrustumConfirmation(self.config)
        self.emergency_brake_started=None;self.emergency_recovery_owned=False
        self.emergency_recovery_entries=0;self.emergency_recovery_releases=0
        if settings.get('recovery_corridor_max_distance_m'):
            from .corridor_recovery import ForwardCorridorRecovery
            self.clearance_recovery=ForwardCorridorRecovery(self.config)

    def _begin_clearance_recovery(self,grid,pose):
        started=super()._begin_clearance_recovery(grid,pose)
        if started and getattr(self.clearance_recovery,'curved',False):
            self.plan_info.update(self.clearance_recovery.last_info,
                recovery_hard_margin_m=self.clearance_recovery.margin)
        return started

    def clear_travel_route(self):
        self.goal=self.plan_start=None;self.path_se2=np.empty((0,3));self.path=self.path_se2[:,:2]
        self.route_brake_until=None;self.controller.reset();self.using_target_view=False

    def prepare_support_front(self,grid,pose,target,hint,t,geometry=None):
        # A verified emergency escape must reach normal padding before target
        # staging can replace its route transaction.
        if self.emergency_recovery_owned and self.clearance_recovery.active:return
        return super().prepare_support_front(grid,pose,target,hint,t,geometry=geometry)

    def current_horizontal_support(self,target,geometry,front):
        views=target.metric_memory.center_views
        if len(views)!=1:return None
        view=views[0];v,u=np.nonzero(view['mask']);K=camera_intrinsics(self.config['camera'])
        rays=np.column_stack(((u-K[0,2])/K[0,0],(v-K[1,2])/K[1,1],np.ones(len(u))))
        source=view['camera'];direction=rays@source[:3,:3].T;normal=front['normal_xy']
        denominator=direction[:,:2]@normal
        distance=np.divide(front['metric_plane_offset_m']-normal@source[:2,3],denominator,
            out=np.full(len(u),np.nan),where=abs(denominator)>.05)
        world=source[:3,3]+direction*distance[:,None];camera=geometry.map_from_camera
        optical=(world-camera[:3,3])@camera[:3,:3]
        valid=np.isfinite(optical).all(1)&(distance>.1)&(optical[:,2]>.1)
        if not valid.all():return None
        projected=optical[:,0]/optical[:,2]*K[0,0]+K[0,2]
        return float(projected.min()),float(projected.max()),K[0,0],K[0,2],self.config['camera']['width']

    def station_detection_due(self,time_s):
        peek=self.frontal_confirmation
        if (self.config.get('docking_transitions',{}).get('source_relative_frustum_views')
                and peek.active and peek.phase=='observe' and time_s-self.last_station_check>=.3
                and np.max(abs(self.safety_velocity))<=.02):return True
        return super().station_detection_due(time_s)

    def step(self,grid,geometry,target,time_s):
        self.update_actuator_velocity(time_s)
        base=geometry.map_from_base
        pose=np.r_[base[:2,3],math.atan2(base[1,0],base[0,0])]
        self._grid,self._pose,self.time_s=grid,pose,time_s
        self.actual_target=self._raw_target=target
        self.precision_quality_good=laser_pose_quality(geometry,time_s,self.docking)
        if self.emergency_brake_started is not None:
            duration=time_s-self.emergency_brake_started
            maximum=self.config.get('docking_transitions',{}).get('emergency_brake_timeout_s',1.5)
            if duration>maximum:
                return self.output([0.,0.],'emergency_braking_timeout',{},failure='clearance_braking_timeout')
            if not self.precision_quality_good or np.max(abs(self.safety_velocity))>.005:
                return self.output([0.,0.],'emergency_brake_before_checked_recovery',
                    dict(recovery_hard_margin_m=self.safety['escape_hard_margin_m'],
                        command_braking_checked=True,checked_command_horizon_s=.35,
                        live_depth_and_braking_gate=True))
            self.emergency_brake_started=None
            self.clear_travel_route()
            if not self._begin_clearance_recovery(grid,pose):
                return self.output([0.,0.],'stopped_emergency_recovery_route_lost',{},
                    failure='clearance_recovery_unavailable')
            self.emergency_recovery_owned=True;self.emergency_recovery_releases+=1
        if self.emergency_recovery_owned and not self.clearance_recovery.active:
            self.emergency_recovery_owned=False
        if (self.metric_installed and self.scan_complete and geometry.tracked
                and not self.terminal_owned and not self.clearance_recovery.active
                and self.exit_failure is None):
            front=target.metric_memory.front
            peek=self.frontal_confirmation
            frustum_mode=self.config.get('docking_transitions',{}).get('source_relative_frustum_views')
            if not peek.active:
                if frustum_mode:
                    views=target.metric_memory.center_views
                    peek.start(time_s,pose,geometry.map_from_camera,front,
                        confirmed=target.confirmed(time_s),pose_good=self.precision_quality_good,
                        source_view=views[0] if len(views)==1 else None)
                else:
                    support=self.current_horizontal_support(target,geometry,front) if front is not None else None
                    if support is not None:
                        peek.start(time_s,pose,geometry.map_from_camera,front,
                            confirmed=target.confirmed(time_s),pose_good=self.precision_quality_good,
                            horizontal_support=support)
            if peek.active:
                extra={}
                if frustum_mode:
                    checker=RecoveryChecker(grid)
                    extra['turn_clear']=lambda q,yaw:checker.motion(q,[0.,math.atan2(math.sin(yaw-q[2]),math.cos(yaw-q[2]))],1.)
                command=peek.command(time_s,pose,self.safety_velocity,front,
                    confirmed=target.confirmed(time_s),pose_good=self.precision_quality_good,**extra)
                if command is not None:
                    self.update_terminal_front(geometry,target,time_s)
                    return self.output(command[0],command[1],dict(command_braking_checked=True,
                        checked_command_horizon_s=.35,live_depth_and_braking_gate=True))
                # A new confirmed center or expired observation resumes from
                # the actual stopped pose, after any residual angular braking.
                self.clear_travel_route()
                acceleration=np.array([self.config['execution']['linear_acceleration_m_s2'],
                    self.config['execution']['angular_acceleration_rad_s2']])
                self.route_brake_until=time_s+float(np.max(abs(self.safety_velocity)/acceleration))+.1
        return super().step(grid,geometry,target,time_s)

    def validate_final_command(self,result):
        prior_failure=result.get('failure')
        result=super().validate_final_command(result)
        if prior_failure is None and result.get('failure')=='final_command_gate_blocked':
            self.queue_emergency_brake(result)
        return result

    def queue_emergency_brake(self,result):
        if (self.terminal_owned or not self.precision_quality_good or self.clearance_recovery.active
                or self.emergency_brake_started is not None or self.clearance_recovery.attempts>=2):return False
        state=result['controller_state'];previous=state['safety_previous_velocity_vw']
        hard=RecoveryChecker(self._grid);hard.margin=self.safety['escape_hard_margin_m']
        if not reachable_prefix(hard,self._pose,previous,[0.,0.],.35):
            state['emergency_recovery_rejection']='zero_command_braking_not_known_free'
            return False
        stopped_pose=self._pose
        if self.config.get('docking_transitions',{}).get('recovery_plan_from_braked_pose'):
            stopped_pose=zero_command_stopping_pose(self._pose,previous,self.config)
        probe=type(self.clearance_recovery)(self.config);probe.attempts=self.clearance_recovery.attempts
        if not probe.plan(self._grid,stopped_pose,self.time_s):
            state['emergency_recovery_rejection']=dict(reason='no_complete_stopped_pose_recovery',
                stopped_pose=stopped_pose.tolist(),plan=probe.last_info)
            return False
        self.emergency_brake_started=self.time_s;self.emergency_recovery_entries+=1
        self.frontal_confirmation.active=False
        if self.frontal_confirmation.used:self.frontal_confirmation.result='interrupted_by_clearance_braking'
        state['rejected_final_command_gate']=dict(state.get('final_command_gate',{}))
        state.update(recovery_hard_margin_m=hard.margin,command_braking_checked=True,
            checked_command_horizon_s=.35,live_depth_and_braking_gate=True,
            final_gate_braking_checked=True,reason='emergency_brake_for_checked_clearance_recovery',
            emergency_recovery_candidate=dict(probe.last_info,provisional_stopped_pose=stopped_pose.tolist(),
                replan_from_measured_stopped_pose_required=True),
            final_command_gate=dict(passed=True,actual_command_vw=[0.,0.],
                model='zero_command_acceleration_and_full_braking_in_existing_recovery_margin',margin_m=hard.margin))
        result.update(command_vw=[0.,0.],reason='emergency_brake_for_checked_clearance_recovery',
            terminal=False,failure=None)
        self.last_command=np.zeros(2);self.terminal=False;self.exit_failure=None
        return True

    def output(self,command,reason,info,*,failure=None,terminal=False):
        if self._pose is not None:
            info.setdefault('pose_xy',self._pose[:2].tolist());info.setdefault('pose_yaw',float(self._pose[2]))
        if self.clearance_recovery.active:
            # Zero commands during recovery's settle phase need the same
            # explicit hard-margin brake certificate as its moving commands.
            info.update(recovery_hard_margin_m=self.clearance_recovery.margin,
                command_braking_checked=True,checked_command_horizon_s=.35,
                live_depth_and_braking_gate=True)
        paused=(self.frontal_confirmation.active or self.emergency_brake_started is not None
            or self.emergency_recovery_owned)
        old=self.using_target_view
        if paused:self.using_target_view=False
        try:result=super().output(command,reason,info,failure=failure,terminal=terminal)
        finally:self.using_target_view=old
        result['controller_state'].update(metric_frontal_confirmation_active=self.frontal_confirmation.active,
            metric_frontal_confirmation_phase=self.frontal_confirmation.phase,
            metric_frontal_confirmation_result=self.frontal_confirmation.result,
            metric_frontal_observation_started_s=getattr(self.frontal_confirmation,'observation_started',None),
            metric_frontal_view_goals=(self.frontal_confirmation.poses.tolist() if hasattr(self.frontal_confirmation,'poses') else None),
            metric_frontal_plan_info=getattr(self.frontal_confirmation,'plan_info',None),
            emergency_brake_started_s=self.emergency_brake_started,
            emergency_recovery_owned=self.emergency_recovery_owned,
            emergency_recovery_entries=self.emergency_recovery_entries,
            emergency_recovery_releases=self.emergency_recovery_releases,
            target_route_paused_for_bounded_transition=bool(paused))
        return result
