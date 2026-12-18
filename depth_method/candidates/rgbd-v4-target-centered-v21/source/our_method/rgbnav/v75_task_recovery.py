"""Progress-qualified recovery episodes and unconfirmed-cue search handoffs.

Only an explicit development configuration selects this navigator. Every
recovery keeps the existing per-event attempt limit, known-space hard margin,
stopped-pose replan and braking gates. A failed tentative cue can return to
semantic search after independent negative views; safety failures and
confirmed-target docking are never suppressed by that transition.
"""
import math
import numpy as np

from .clearance_recovery import RecoveryChecker
from .depth_safety import reachable_prefix,command_horizon
from .recovery_progress import RecoveryProgressBudget
from .v75_inspection import V75InspectionNavigator
from .weak_cue_recovery import WeakCueRecovery


class SearchCueTarget:
    def __init__(self,target,cues):self.target,self.cues=target,cues
    def __getattr__(self,name):return getattr(self.target,name)
    def pursuit(self,stamp):
        hint=self.target.pursuit(stamp)
        return hint if self.cues.allowed(hint,confirmed=self.target.confirmed(stamp)) else None
    def front_pose(self,stamp,*,provisional=False):
        hint=self.target.pursuit(stamp)
        if not self.cues.allowed(hint,confirmed=self.target.confirmed(stamp)):return None
        return self.target.front_pose(stamp,provisional=provisional)


class V75TaskRecoveryNavigator(V75InspectionNavigator):
    @property
    def task_recovery_settings(self):return self.config['task_recovery']

    def reset(self):
        super().reset();settings=self.task_recovery_settings
        self.recovery_progress=RecoveryProgressBudget(distance_m=settings['renewal_distance_m'],
            forward_seconds=settings['renewal_forward_seconds'],target_progress_m=settings['renewal_target_progress_m'],
            new_area_m2=settings['renewal_new_area_m2'],maximum_speed_m_s=self.config['execution']['linear_speed_m_s'])
        self.weak_cues=WeakCueRecovery();self.unfiltered_target=None
        self.recovery_completion_seen=None;self.last_progress_renewal=None
        self.cue_search_suspensions=0;self.last_cue_search_handoff=None

    def step(self,grid,geometry,target,stamp):
        self.unfiltered_target=target
        planning=(SearchCueTarget(target,self.weak_cues)
            if self.task_recovery_settings.get('weak_cue_search_enabled') else target)
        return super().step(grid,geometry,planning,stamp)

    def finish_inspection(self,pose,stamp,result):
        super().finish_inspection(pose,stamp,result)
        raw=self.unfiltered_target
        if raw is not None and self.task_recovery_settings.get('weak_cue_search_enabled'):
            self.weak_cues.record(raw.pursuit(stamp),self.inspection_last_result)

    def _target_xy(self):
        raw=self.unfiltered_target
        center=getattr(raw,'center',None)
        if center is None and raw is not None:
            hint=raw.pursuit(self.time_s)
            if hint and hint.get('metric_position'):center=hint.get('center_xyz')
        if center is None:return None
        value=np.asarray(center,float)
        return value[:2] if value.shape==(3,) and np.isfinite(value).all() else None

    def update_progress_recovery(self,result):
        if (not self.task_recovery_settings.get('recovery_renewal_enabled') or self._grid is None
                or self._pose is None or result.get('failure') or result.get('terminal')
                or self.clearance_recovery.active or self.emergency_brake_started is not None):return
        recovery=self.clearance_recovery;checker=RecoveryChecker(self._grid)
        area=float(self._grid.layers()[0].sum()*self._grid.resolution**2)
        if (recovery.stage=='completed' and getattr(recovery,'started',None)!=self.recovery_completion_seen
                and self.precision_quality_good and checker.batch_poses([self._pose],require_known=True).all()):
            # started identifies a real new recovery transaction. Resetting
            # its attempt counter must not re-arm this same completion again.
            self.recovery_completion_seen=recovery.started
            self.recovery_progress.begin(self.time_s,self._pose,target_xy=self._target_xy(),known_area_m2=area)
            return
        if not self.recovery_progress.armed:return
        state=result['controller_state'];gate=state.get('final_command_gate') or {}
        previous=np.asarray(state.get('safety_previous_velocity_vw',[0.,0.]),float)
        ordinary=bool(gate.get('passed') and gate.get('margin_m',0.)>=self._grid.motion_margin-1e-8)
        if ordinary:
            ordinary=reachable_prefix(checker,self._pose,previous,result['command_vw'],
                command_horizon(result['command_vw'],self.safety))
        ready,info=self.recovery_progress.observe(self.time_s,self._pose,forward_velocity=previous[0],
            ordinary_checked=ordinary,pose_good=self.precision_quality_good,known_area_m2=area)
        if ready:
            self.last_progress_renewal=dict(time_s=self.time_s,previous_attempts=recovery.attempts,**info)
            recovery.attempts=0

    def maybe_resume_weak_cue_search(self,result):
        raw=self.unfiltered_target;state=result['controller_state']
        if (not self.task_recovery_settings.get('weak_cue_search_enabled') or raw is None
                or self.metric_installed or self.terminal_owned or result.get('terminal')
                or not state.get('target_directed_pursuit') or state.get('active_semantic_search')):return False
        hint=raw.pursuit(self.time_s)
        if not self.weak_cues.may_resume_search(hint,confirmed=raw.confirmed(self.time_s),
                failure=result.get('failure'),zero_command_checked=True):return False
        gate=state.get('final_command_gate') or {};command=np.asarray(result['command_vw'],float)
        if (command.shape!=(2,) or np.max(abs(command))>1e-9 or not gate.get('passed')
                or self._grid is None or self._pose is None):return False
        previous=state.get('safety_previous_velocity_vw',[0.,0.])
        if not reachable_prefix(RecoveryChecker(self._grid),self._pose,previous,[0.,0.],.35):return False
        original_failure=result['failure'];self.weak_cues.suspend(hint);self.cue_search_suspensions+=1
        self.last_cue_search_handoff=dict(time_s=self.time_s,source_time_s=self.weak_cues.stamp(hint),
            independent_negative_views=len(self.weak_cues.views),original_subgoal_failure=original_failure,
            actual_zero_braking_checked=True,arrival_permission=False)
        self.clear_travel_route();self.inspection_route_complete=False
        self.axis_anchor=self.axis_first_seen=self.axis_last_update=None
        self.boundary_front=self.boundary_selection=None;self.boundary_samples=[]
        self.boundary_required=False
        self.docking_station=self.docking_standoff=None
        self.parking=False;self.parking_anchor=self.parking_front=self.parking_geometry_anchor=None
        self.station_phase='travel';self.station_reserved=False;self.primary_inspection_only=False
        self.approach_progress_center=self.approach_progress_time=self.approach_distance_field=None
        self.approach_field_origin=None;self.approach_best_distance=self.approach_best_target_range=math.inf
        self._searching=False;self._search_anchor=self._search_progress_time=None
        self._search_area=0.;self._search_plan_time=-math.inf
        self.station_blocked_since=None;self.goal_role='none';self.pursuit_active=False
        self.exit_failure=None;self.terminal=False;self.last_command=np.zeros(2)
        reason='unconfirmed_cue_suspended_for_semantic_search'
        result.update(command_vw=[0.,0.],reason=reason,failure=None,terminal=False)
        state.update(reason=reason,stage='cue_search_handoff',phase='cue_search_handoff',
            goal_role='none',path_points=0,target_reobservation_goal=False,
            target_directed_pursuit=False,planning_target_available=False,active_semantic_search=False,
            cue_subgoal_failure_preserved=original_failure)
        if state.get('termination_watchdog'):state['termination_watchdog']['failure_latched']=False
        return True

    def output(self,command,reason,info,*,failure=None,terminal=False):
        result=super().output(command,reason,info,failure=failure,terminal=terminal)
        self.update_progress_recovery(result);self.maybe_resume_weak_cue_search(result)
        result['controller_state'].update(recovery_progress_renewals=self.recovery_progress.renewals,
            last_recovery_progress_renewal=self.last_progress_renewal,
            current_recovery_episode_attempts=self.clearance_recovery.attempts,
            weak_cue_negative_views=len(self.weak_cues.views),cue_search_suspensions=self.cue_search_suspensions,
            suspended_cue_source_times_s=sorted(self.weak_cues.blocked_sources),
            last_cue_search_handoff=self.last_cue_search_handoff)
        return result
