"""Stopped geometry commits and short signed stage-two routes on existing maps."""
import math
import numpy as np
from rgbdnav.planning import wrap
from rgbd_v3.trajectory import transit_command
from rgbd_v3.checker import RetraceChecker
from .operable import OperablePolicy
from .edge_reference import EdgeReference
from .view_refresh_track import ViewRegionTrack
from .staging_plan import release


class ViewReverseChecker(RetraceChecker):
    stage2_reverse_enabled=False

    def certify_native_lease(self,pose,previous,requested):
        requested,previous=np.asarray(requested,float),np.asarray(previous,float)
        if not self.stage2_reverse_enabled or requested.shape!=(2,) or requested[0]>=0:
            return super().certify_native_lease(pose,previous,requested)
        speed=self.grid.config['development']['stage2_navigation']['v3']['exploration_speed_m_s']
        if (previous.shape!=(2,) or not np.isfinite([requested,previous]).all() or
            not -speed<=requested[0]<0 or abs(requested[1])>.4 or
            abs(previous[0])>.15 or abs(previous[1])>.6 or self.startup_rotation):return False
        valid=self._signed_lease(pose,previous,requested)
        if valid:self.last_reason='v18_stage2_reverse_lease_and_all_early_brakes'
        return valid

    def stats(self):
        result=super().stats()
        result.update(reverse_scope='stage3_retrace_or_v18_short_stage2_route',
            scoped_stage2_reverse_enabled=self.stage2_reverse_enabled)
        return result


class ViewRefreshPolicy(OperablePolicy):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.checker=ViewReverseChecker(self.grid,self.settings['depth_v2'])
        self._initialize_view_refresh()

    def _initialize_view_refresh(self):
        self.target=ViewRegionTrack(self.config,self.category,self.adapter,self.odometry)
        self._stationary_since=None
        self._view_action=None
        self._view_considered_sequence=-1
        self._signed_path=None;self._reverse_route=False
        self._geometry_seen=0
        self.geometry_events=[]

    def reset_goal_observation(self,category):
        super().reset_goal_observation(category)
        self._initialize_view_refresh()

    def _new_edge_reference(self):
        return EdgeReference(self.config,self.adapter,self.odometry)

    def update_semantics(self,frame,pose):
        stopped=np.max(abs(self.current_applied))<=.005
        if not stopped:self._stationary_since=None
        elif self._stationary_since is None:self._stationary_since=frame.time_s
        state=self.staging_orientation
        since=(state.get('observe_since_s') if state is not None else self._stationary_since)
        self.target.view_refresh_allowed_since_s=since if stopped and self.stage==2 else None
        # The parent overwrites the observation window; call its semantic
        # implementation directly and synchronize geometry before fitting edges.
        from .policy import TargetCenteredPolicy
        TargetCenteredPolicy.update_semantics(self,frame,pose)
        if self.target.geometry_revision!=self._geometry_seen:
            self._geometry_seen=self.target.geometry_revision
            release(self,'stopped_complete_geometry_replaced',frame.time_s)
            self.edge=self._new_edge_reference()
            self.last_edge_update=-math.inf
            self.transit_path=None;self.transit_role=None;self.transit_brake_pending=True
            self.staging_orientation=None;self.staging_region=None;self.observation_waypoint=None
            self.view_correction=None;self.view_correction_origin=None;self.clipped_view_observation=None
            self.completed_view_bridge=None;self.completed_view_bridge_receipt=None
            self.view_reposition_required=False;self._view_action=None
            self.reobserve=None;self.recovery.pending=None
            self._signed_path=None;self._reverse_route=False
            self.geometry_events.append(dict(time_s=frame.time_s,revision=self._geometry_seen,
                source_sequence=self.target.fix['sequence'],source_time_s=self.target.fix['time_s'],
                confirmation_sequences=self.target.association_diagnostics['confirmation_sequences']))
            self.geometry_events=self.geometry_events[-16:]
        if self.target.fix is not None and frame.time_s-self.last_edge_update>=.3-1e-8:
            self.last_edge_update=frame.time_s
            self.edge.update(frame,pose,self.target.center())
        self.edge_diagnostic=self.edge.diagnostics(pose,frame.time_s)
        self.edge_diagnostic['map_reference_valid']=self._mapped_edge_ready()

    def _transit_command(self,pose,path,speed,**kwargs):
        if self._signed_path is not path:
            self._signed_path=path;self._reverse_route=False
            points=np.asarray(path,float)
            if len(points)>1:
                direction=points[1]-np.asarray(pose)[:2]
                length=np.linalg.norm(np.diff(points,axis=0),axis=1).sum()
                backwards=direction@np.array([math.cos(pose[2]),math.sin(pose[2])])<0
                self._reverse_route=bool(backwards and length<=self.v4['maximum_local_entry_m'])
        if not self._reverse_route:return transit_command(pose,path,speed,**kwargs)
        virtual=np.array(pose,float);virtual[2]=wrap(virtual[2]+math.pi)
        command,done=transit_command(virtual,path,min(speed,self.v3['exploration_speed_m_s']),**kwargs)
        command[0]=-command[0]
        return command,done

    def _reverse_command_allowed(self,command):
        if self.stage==2:
            return bool(self._reverse_route and self.transit_path is self._signed_path and
                self.transit_path is not None and self.settings.get('reverse_allowed') and
                -self.v3['exploration_speed_m_s']<=command[0]<0 and abs(command[1])<=.4)
        return super()._reverse_command_allowed(command)

    def _lease_safe(self,pose,applied,command):
        self.checker.stage2_reverse_enabled=bool(self.stage==2 and self._reverse_command_allowed(command))
        try:return super()._lease_safe(pose,applied,command)
        finally:self.checker.stage2_reverse_enabled=False

    def _start_view_action(self,frame,pose,observation):
        if observation['sequence']<=self._view_considered_sequence:return False
        if self.recovery.attempts>=self.op['maximum_recoveries']:return False
        self._view_considered_sequence=observation['sequence']
        both=observation['crop']['left'] and observation['crop']['right']
        bearing=wrap(self.target.bearing_yaw()-pose[2])
        # Reuse the existing angular action, observation window, displacement
        # bound and recovery budget. No separate clipped-target planner/budget.
        if not both and abs(bearing)>self.op['staging_yaw_rad']:
            yaw=wrap(pose[2]+np.clip(bearing,-self.op['reobserve_yaw_rad'],self.op['reobserve_yaw_rad']))
            self._view_action=dict(started_s=frame.time_s,yaw=float(yaw),sequence=observation['sequence'])
            self.recovery.attempts+=1
            self.recovery.last=dict(action='cropped_bearing_turn',attempt=self.recovery.attempts,
                started_s=frame.time_s,target_yaw=float(yaw),source_sequence=observation['sequence'])
            return True
        distance=self.op['clipped_view_lateral_limit_m']
        endpoint=np.asarray(pose)[:2]-distance*np.array([math.cos(pose[2]),math.sin(pose[2])])
        circle=self._planning_circle()
        if not circle.clear(endpoint):return False
        path=circle.plan(pose,endpoint)
        if path is None or np.linalg.norm(np.diff(path,axis=0),axis=1).sum()>self.v4['maximum_local_entry_m']:return False
        self.transit_path=path;self.transit_role='view_retreat';self.staging_orientation=None
        self.view_reposition_required=False;self.handover_scan=None
        self.recovery.attempts+=1
        self.recovery.last=dict(action='cropped_view_retreat',attempt=self.recovery.attempts,
            started_s=frame.time_s,source_sequence=observation['sequence'],point=endpoint.tolist())
        return True

    def _observe_current_view(self,frame,pose,stopped):
        observation=self.target.latest_observation
        if observation is None or not 0<=frame.time_s-observation['time_s']<=self.v4['identity_source_age_s']:
            self._view_action=None;return None
        if self._view_action is not None:
            action=self._view_action
            if frame.time_s-action['started_s']>=self.op['staging_observe_s']:
                self._view_action=None;return None
            if not stopped and abs(self.current_applied[0])>.005:
                self.status='v18_brake_for_complete_view';return np.zeros(2)
            error=wrap(action['yaw']-pose[2])
            if abs(error)>self.op['staging_yaw_rad']:
                command=np.array([0.,np.clip(1.5*error,-.2,.2)])
                self.status='v18_turn_toward_cropped_target'
                if self._waiting_for_pivot_reference(command):return np.zeros(2)
                return command if self._gate(pose,command) else np.zeros(2)
            self.status='v18_wait_for_stopped_complete_view';return np.zeros(2)
        if observation['complete_view']:
            if self.target.fix is not None:return None
            if not stopped:
                self.status='v18_brake_for_complete_view';return np.zeros(2)
            if self._stationary_since is not None and frame.time_s-self._stationary_since<self.op['staging_observe_s']:
                self.status='v18_wait_for_stopped_complete_view';return np.zeros(2)
            return None
        if self._start_view_action(frame,pose,observation):
            self.status='v18_observation_action_selected';return np.zeros(2)
        return None

    def _travel(self,frame,pose,stopped):
        # Signed temporary observation routes are held just like the parent's
        # staging route, but do not silently reconnect to the old formal goal.
        if self.transit_role=='view_retreat':
            if self.staging_orientation is not None:self.staging_orientation=None
            return self._follow_view_retreat(frame,pose,stopped)
        if self.target.fix is None or self._view_action is not None:
            command=self._observe_current_view(frame,pose,stopped)
            if command is not None:return command
        return super()._travel(frame,pose,stopped)

    def _orient_staging(self,frame,pose,stopped):
        observation=self.target.latest_observation
        if observation is not None and not observation['complete_view']:
            command=self._observe_current_view(frame,pose,stopped)
            if command is not None:
                # Stop tying the observation window to a stale edge heading.
                self.staging_orientation=None
                return command
        return super()._orient_staging(frame,pose,stopped)

    def _follow_view_retreat(self,frame,pose,stopped):
        from rgbd_v3.transit_clearance import path_deviation
        self.travel_history.record(self.odometry,pose,frame.time_s,frame.sequence)
        if not self._refresh_circle().clear(pose):return self._transit_stop_replan('v18_view_retreat_space_unavailable')
        command,done=self._transit_command(pose,self.transit_path,self.v3['exploration_speed_m_s'],
            endpoint_tolerance=self.op['target_endpoint_tolerance_m'],lookahead=.2)
        if done:
            if not stopped:return np.zeros(2)
            self.transit_path=None;self.transit_role=None
            self._view_action=dict(started_s=frame.time_s,yaw=float(pose[2]),sequence=frame.sequence)
            self._stationary_since=frame.time_s;self.status='v18_view_retreat_complete'
            return np.zeros(2)
        if path_deviation(pose,self.transit_path)>.04:
            return self._transit_stop_replan('v18_view_retreat_route_changed')
        if (abs(command[0])>0 and self.odometry.stationary_rotation and
                not self.odometry.translation_handover_ready(frame)):
            self.status='v18_observe_before_reverse_translation';return np.zeros(2)
        if self._waiting_for_pivot_reference(command):return np.zeros(2)
        if not self._gate(pose,command):return self._transit_stop_replan('v18_view_retreat_motion_rejected')
        self.status='v18_view_retreat';return command

    def step_native(self,frame,applied_vw=(0.,0.)):
        packet=super().step_native(frame,applied_vw)
        path=self.transit_path
        active=bool(self.stage==2 and self._reverse_route and path is self._signed_path and path is not None)
        packet['v4'].update(geometry_events=self.geometry_events.copy(),
            observation_action=None if self._view_action is None else self._view_action.copy(),
            stage2_reverse=dict(active=active,path_length_m=0. if not active else
                float(np.linalg.norm(np.diff(path,axis=0),axis=1).sum())))
        return packet
