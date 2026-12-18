"""Front-free basin approach; stop for first metric acquisition before resuming transit."""
import math
import copy
import numpy as np
from rgbdnav.planning import wrap
from rgbd_v3.trajectory import path_clear
from rgbd_v3.transit_clearance import path_deviation,margin
from rgbd_v3.transit_following import speed_cap
from .workarea_control import WorkareaControl
from .policy import TargetCenteredPolicy
from .operable_config import validate_operable
from .fusion import FusedPivotSLAM
from .dual_map import DualRayMap
from .view_refresh_policy import ViewReverseChecker
from .associated_surface import AssociatedSurfaceEdge
from .workarea_view import WorkareaViewTrack
from .basin_track import BasinTrack
from .basin_depth_track import BasinDepthTrack
from .basin_plane import fit_basin_orientation
from .basin_arrival import basin_arrival,BasinConfirmation
from .approach import Confirmation
from .surface_edge import StoppedEdge, SurfaceEdgeReference
from .route_memory import RouteBudget,RoutePlanner
from .route_tracking import RouteTracking
from .staging_plan import release,resolve
from .target import base_points, world_points


class NoBasinEdge:
    def current(self):return None
    def diagnostics(self,*args):return dict(valid=False,required=False,reason='basin_uses_center_and_current_range')
    def update(self,*args):raise RuntimeError('Basin control must not fit a front edge')


class BasinDepthContinuityPolicy(WorkareaControl):
    def __init__(self,config,category,detector=None,peek_side=0):
        self.op=validate_operable(config)
        config['sensors'].update(imu=True,wheel_odometry_for_localization=True)
        config['development']['wheel_localization']=True
        super().__init__(config,category,detector,peek_side)
        self.odometry=FusedPivotSLAM(config,self.adapter)
        self.grid=DualRayMap(config,self.odometry)
        self.checker=ViewReverseChecker(self.grid,self.settings['depth_v2'])
        self._initialize_goal()

    def _initialize_goal(self):
        self.target=(BasinDepthTrack if self.category=='sink' else WorkareaViewTrack)(self.config,self.category,self.adapter,self.odometry)
        self.recovery=RouteBudget(self.op)
        self.route_tracking=None
        self.edge=self._new_edge_reference()
        self.local_edge=StoppedEdge(self.config,self.adapter,self.odometry,self._new_edge_reference)
        self.edge_diagnostic={};self.rejection_events=[];self.last_edge_update=-math.inf
        self.staging_heading=None;self.staging_region=None;self.staging_orientation=None
        self.staging_gap_floor=self.op['staging_gap_floor_m']
        self.committed_staging=None;self.observation_waypoint=None
        self.staging_plan_events=[];self.staging_plan_generation=0
        self.local_confirmation_since=None;self.local_confirmation_sources=set()
        self._stationary_since=None;self._geometry_seen=0;self.geometry_version=0
        self.geometry_events=[];self._signed_path=None;self._reverse_route=False
        self._view_considered_sequence=-1;self.handover_scan=None
        # The current contract has no unused centering-retry state.
        self.__dict__.pop('center_recoveries',None)
        self.__dict__.pop('observation_moves',None)
        self.transfer_required=self.leg>0 or self.category=='sink'
        self.transfer_state='locate' if self.transfer_required else 'not_required'
        self.transfer_source=None;self.transfer_destination=None
        self.transfer_observe_since=None;self.transfer_started_s=None
        self.transfer_events=[];self.transfer_candidates=[]
        self.basin_orientation_source=None;self.basin_staging_reached=False
        self.confirmation=(BasinConfirmation if self.category=='sink' else Confirmation)(self.v4)

    def reset_goal_observation(self,category):
        super().reset_goal_observation(category)
        self._initialize_goal()
        if self.op.get('next_goal_local_scan'):
            from .goal_scan import NextGoalScan
            self.handover_scan=NextGoalScan(self.op['next_goal_scan_max_s'])

    def _new_edge_reference(self):
        if self.category=='sink':
            return NoBasinEdge()
        return AssociatedSurfaceEdge(self.config,self.adapter,self.odometry,self.target)

    def _invalidate_plans(self,reason,stamp):
        release(self,reason,stamp)
        self.transit_path=None;self.transit_role=None;self.transit_brake_pending=True
        self._signed_path=None;self._reverse_route=False;self._lease_cache=None
        self.route_tracking=None
        self.staging_region=None;self.observation_waypoint=None
        self.recovery.finish(reason,stamp);self.recovery.pending=None
        self.geometry_version+=1
        self.geometry_events.append(dict(version=self.geometry_version,reason=reason,time_s=stamp,
            target_revision=self.target.geometry_revision))
        self.geometry_events=self.geometry_events[-32:]

    def _front_update_semantics(self,frame,pose):
        stopped=bool(np.max(abs(self.current_applied))<=.005)
        if not stopped:self._stationary_since=None
        elif self._stationary_since is None:self._stationary_since=frame.time_s
        state=self.staging_orientation
        since=state.get('observe_since_s') if state is not None else None
        if since is None:since=self._stationary_since
        if self.transfer_required and self.transfer_state in ('observe','front'):
            since=self.transfer_observe_since
        self.target.view_refresh_allowed_since_s=since if stopped and self.stage==2 else None
        TargetCenteredPolicy.update_semantics(self,frame,pose)
        if self.transfer_required:
            self._geometry_seen=self.target.geometry_revision
            self._update_transfer_observation(frame,pose,stopped)
            self.edge_diagnostic=self.edge.diagnostics(pose,frame.time_s)
            self.edge_diagnostic['map_reference_valid']=self._mapped_edge_ready()
            self.edge_diagnostic['geometry_version']=self.geometry_version
            return
        if self.target.geometry_revision!=self._geometry_seen:
            self._geometry_seen=self.target.geometry_revision
            self._invalidate_plans('complete_target_geometry_changed',frame.time_s)
            self.edge=self._new_edge_reference();self.local_edge.reset()
            self.last_edge_update=-math.inf
            self.staging_orientation=(dict(started_s=frame.time_s,observe_since_s=None)
                if state is not None and self.stage==2 else None)
        if self.target.fix is not None:
            if self.stage==3 or self.staging_orientation is not None:
                previous=self.local_edge.reference
                self.local_edge.observe(frame,pose,self.target.latest_center(),stopped)
                if self.local_edge.reference is not None and self.local_edge.reference is not previous:
                    self._commit_surface_reference(self.local_edge.reference,frame)
            if self.local_edge.reference is None and frame.time_s-self.last_edge_update>=.3-1e-8:
                self.last_edge_update=frame.time_s
                self.edge.update(frame,pose,self.target.center())
        self.edge_diagnostic=self.edge.diagnostics(pose,frame.time_s)
        self.edge_diagnostic['map_reference_valid']=self._mapped_edge_ready()
        self.edge_diagnostic['geometry_version']=self.geometry_version

    def _commit_surface_reference(self,reference,frame):
        old=self.edge.current();new=reference.current()
        changed=bool(old is None or abs(wrap(new['yaw']-old['yaw']))>self.op['edge_update_step_rad'] or
            np.linalg.norm(new['point']-old['point'])>self.op['region_update_limit_m'])
        self.edge=reference
        if changed:
            self._invalidate_plans('associated_front_geometry_changed',frame.time_s)
            if self.phase=='entry' and self.dock_plan is not None:
                self._request_entry_recovery('associated_front_geometry_changed')

    def _mapped_edge_ready(self):
        edge=self.edge.current()
        return bool(edge is not None and edge['confirmations']>=self.op['edge_confirmation_frames'])

    def _orient_staging(self,frame,pose,stopped):
        observation=self.target.latest_observation
        if observation is not None and not observation['complete_view']:
            command=self._observe_current_view(frame,pose,stopped)
            if command is not None:return command
        if not self.local_edge.ready(frame.time_s):
            plan=resolve(self)
            if plan is not None and abs(wrap(plan['yaw']-pose[2]))>self.op['staging_yaw_rad']:
                if not stopped:self.status='v36_brake_before_observation_heading';return np.zeros(2)
                if self._select_view_turn(frame,pose,plan['yaw'],require_heading=True):
                    self.status='v36_observation_heading_selected';return np.zeros(2)
            return self._local_hold(frame,pose,'v36_wait_for_associated_front')
        self.local_wait_since=None
        state=self.staging_orientation;error=wrap(self.edge.current()['yaw']-pose[2])
        state.update(target_yaw_rad=self.edge.current()['yaw'],time_s=frame.time_s)
        if abs(error)>self.op['staging_yaw_rad']:
            state['observe_since_s']=None
            if abs(self.current_applied[0])>.005:return np.zeros(2)
            command=np.array([0.,np.clip(1.5*error,-.2,.2)])
            if self._waiting_for_pivot_reference(command):return np.zeros(2)
            if self._gate(pose,command):self.status='v36_orient_to_current_front';return command
            return self._local_hold(frame,pose,'v36_front_turn_blocked')
        if not stopped:return np.zeros(2)
        if state['observe_since_s'] is None:state['observe_since_s']=frame.time_s
        live=self.target.live(pose,frame.time_s);self.live_target=live
        if (live.get('valid') and self.target.identity_seen_s is not None and
            self.target.identity_seen_s>=state['observe_since_s'] and self.target.fix['horizontal_complete'] and
            self.target.fix['time_s']>=state['observe_since_s']):
            self.target.begin_local_reference(frame.time_s)
            self.staging_orientation=None;self.stage=3;self.phase='entry_turn'
            self.center_started=frame.time_s;self.status='v36_current_geometry_handover';return np.zeros(2)
        if frame.time_s-state['observe_since_s']>=self.op['staging_observe_s']:
            self.staging_orientation=None;self.view_reposition_required=True
            self.staging_gap_floor=min(.5,self.staging_gap_floor+.05)
            return self._transit_stop_replan('v36_complete_view_unavailable')
        self.status='v36_observe_at_current_front';return np.zeros(2)

    def _front_align(self,frame,pose,stopped):
        if self.phase not in ('exit','recovery_brake') and not self.local_edge.ready(frame.time_s):
            self.local_confirmation_since=None;self.local_confirmation_sources.clear()
            self.arrival_result=dict(eligible=False,edge_aligned=False,reason='associated_stopped_front_required')
            return self._local_hold(frame,pose,'v36_wait_for_associated_front')
        return super()._align(frame,pose,stopped)

    def _local_hold(self,frame,pose,reason):
        self.status=reason
        if self.local_wait_since is None:self.local_wait_since=frame.time_s
        if frame.time_s-self.local_wait_since<self.v4['local_wait_s']:return np.zeros(2)
        self.local_wait_since=None
        if self.phase=='entry' and self.dock_plan is not None:self._request_entry_recovery(reason)
        else:
            self.stage=2;self.phase='transit';self.staging_orientation=None
            self.transit_path=None;self.transit_role=None;self.view_reposition_required=True
            self.recovery.reject(reason,frame.time_s,pose,None,{})
        return np.zeros(2)

    def _planning_circle(self):
        self._refresh_circle()
        return RoutePlanner(self.reserved_routes,self.recovery,self.odometry,self.grid.time)

    def _route_deviation_limit(self):
        return self.v3['transit_replan_deviation_m']

    def _transit_stop_replan(self,status):
        circle=self._refresh_circle();pose=self.grid.current_pose
        diagnostic=dict(previous_motion_certificate=self.transit_clearance_diagnostic.copy(),
            current_map_revision=self.grid.revision,current_geometry_epoch=self.grid.geometry_epoch,
            current_circle_clear=bool(circle.clear(pose)),current_circle_margin_m=margin(circle,pose))
        self.recovery.remember(self.odometry,self.grid.current_pose,self.transit_path,self.grid.time,
            status,diagnostic)
        self.route_tracking=None
        return super()._transit_stop_replan(status)

    def _transit_command(self,pose,path,speed,**kwargs):
        if self._signed_path is not path:
            self._signed_path=path;self._reverse_route=False
            points=np.asarray(path,float)
            if len(points)>1:
                direction=points[1]-np.asarray(pose)[:2]
                self._reverse_route=bool(direction@np.array([math.cos(pose[2]),math.sin(pose[2])])<0 and
                    np.linalg.norm(np.diff(points,axis=0),axis=1).sum()<=self.v4['maximum_local_entry_m'])
        self._refresh_circle()
        if self.route_tracking is None or self.route_tracking.path is not path:
            self.route_tracking=RouteTracking(path,self.reserved_routes,self.v3['clearance_following'])
        virtual=np.array(pose,float)
        if self._reverse_route:
            virtual[2]=wrap(virtual[2]+math.pi);speed=min(speed,self.v3['exploration_speed_m_s'])
        command,done=self.route_tracking.command(virtual,speed,self.reserved_routes,
            bool(np.max(abs(self.current_applied))<=.005),**kwargs)
        if self._reverse_route:command[0]=-command[0]
        return command,done

    def _reverse_command_allowed(self,command):
        if self.stage!=2:return super()._reverse_command_allowed(command)
        path=self.transit_path
        return bool(self._reverse_route and path is self._signed_path and path is not None and
            0<np.linalg.norm(np.diff(path,axis=0),axis=1).sum()<=self.v4['maximum_local_entry_m'] and
            -self.v3['exploration_speed_m_s']<=command[0]<0 and abs(command[1])<=.4)

    def _lease_safe(self,pose,applied,command):
        if np.any(command) and not self.grid.motion_ready():return False
        if command[0]<0 and not self._reverse_command_allowed(command):return False
        self.checker.exit_enabled=bool(self.phase=='exit' and self.pending_category is not None)
        self.checker.startup_rotation=self.stage==1
        self.checker.stage2_reverse_enabled=bool(self.stage==2 and self._reverse_command_allowed(command))
        try:
            anchor=None if self.checker.anchor is None else tuple(self.checker.anchor)
            key=(self.grid.time,self.grid.geometry_epoch,self.grid.revision,self.stage,self.phase,
                self.grid.applied_pose_recovery_revision,self.odometry.correction_revision,
                self.checker.exit_enabled,self.checker.stage2_reverse_enabled,anchor,
                tuple(pose),tuple(applied),tuple(command))
            if self._lease_cache is not None and self._lease_cache[0]==key:
                self.lease_cache_hits+=1;return self._lease_cache[1]
            self.lease_evaluations+=1
            # This is the original continuous padded-body and ALL early-brake
            # certificate. A circle remains a planning preference/exit goal.
            passed=bool(self.checker.certify_native_lease(pose,applied,command))
            self.transit_clearance_diagnostic=dict(passed=passed,reason=self.checker.last_reason,
                execution_geometry='actual_full_height_body_and_all_early_brakes',
                circle_role='route_and_staging_selection',blocking_volume=self.checker.diagnostic())
            self._lease_cache=(key,passed)
            return passed
        finally:self.checker.stage2_reverse_enabled=False

    def _finish_action(self,frame,reason):
        self.recovery.finish(reason,frame.time_s)
        self.transit_path=None;self.transit_role=None;self._signed_path=None;self._reverse_route=False
        self._lease_cache=None;self.transit_brake_pending=False;self.status='v36_'+reason
        self.route_tracking=None

    def _select_body_recovery(self,frame,pose):
        if self.recovery.active is not None:return False
        circle=self._refresh_circle();limit=min(self.op['clipped_view_lateral_limit_m'],self.v4['maximum_local_entry_m'])
        step=self.op['target_endpoint_tolerance_m']
        lengths=np.unique(np.r_[np.arange(step,limit,step),limit])
        region=resolve(self)
        for length in lengths:
            for direction in (-1,1):
                endpoint=np.asarray(pose,float).copy()
                endpoint[:2]+=direction*length*np.array([math.cos(pose[2]),math.sin(pose[2])])
                if not circle.clear(endpoint,step):continue
                if not path_clear(self.checker,np.array([pose,endpoint])):continue
                continuation=None if region is None else self._planning_circle().plan(endpoint,region['center'])
                if region is not None and continuation is None:continue
                if self._select_linear_action('body_recovery',frame,pose,endpoint,direction):
                    self.recovery.active.update(continuation_required=region is not None,
                        continuation_plan_id=None if region is None else region['plan_id'])
                    self.recovery.continuation=dict(selected_s=frame.time_s,
                        required=region is not None,proposed_endpoint=endpoint[:2].tolist(),
                        proposed_route=None if continuation is None else continuation.tolist(),
                        actual_continuation_confirmed=False)
                    return True
                return False
        return False

    def _body_continuation(self,frame,pose,action):
        region=resolve(self)
        required=action['continuation_required']
        matching=region is not None and region['plan_id']==action['continuation_plan_id']
        path=self._planning_circle().plan(pose,region['center']) if required and matching else None
        ready=not required or path is not None
        self.recovery.continuation=dict(self.recovery.continuation or {},checked_s=frame.time_s,
            actual_circle_recovered=True,actual_continuation_confirmed=bool(required and ready),
            formal_goal_matches=matching,continuation_route=None if path is None else path.tolist())
        return ready,path,region

    def _select_linear_action(self,kind,frame,pose,endpoint,direction):
        path=np.array([pose[:2],endpoint[:2]],float)
        selected=self.recovery.select(kind,frame,path=path,origin=np.asarray(pose,float).copy(),direction=direction,
            geometry_epoch=self.grid.geometry_epoch,correction_revision=self.odometry.correction_revision)
        if selected:
            self.transit_path=path;self.transit_role=kind;self._signed_path=path;self._reverse_route=direction<0
            self.staging_orientation=None;self._lease_cache=None
        return selected

    def _select_view_turn(self,frame,pose,yaw,require_heading=False):
        # One bounded observation episode. Heading comes from an already
        # committed route or current RGB bearing, not a new arrival certificate.
        return self.recovery.select('view_turn',frame,
            anchor=int(self.odometry.anchor_id),origin=np.asarray(pose,float).copy(),
            relative_yaw=wrap(yaw-pose[2]),require_heading=require_heading)

    def _start_view_action(self,frame,pose,observation):
        if observation['sequence']<=self._view_considered_sequence:return False
        if self.recovery.attempts>=self.op['maximum_recoveries']:return False
        self._view_considered_sequence=observation['sequence']
        plan=resolve(self) if self.staging_orientation is not None else None
        yaw=plan['yaw'] if plan is not None else self.target.bearing_yaw()
        if yaw is None:return False
        both=observation['crop']['left'] and observation['crop']['right']
        if not both and abs(wrap(yaw-pose[2]))>self.op['staging_yaw_rad']:
            return self._select_view_turn(frame,pose,yaw,require_heading=plan is not None)
        # The existing retreat remains available when turning cannot open view.
        distance=self.op['clipped_view_lateral_limit_m'];endpoint=np.asarray(pose,float).copy()
        endpoint[:2]-=distance*np.array([math.cos(pose[2]),math.sin(pose[2])])
        if not self._planning_circle().clear(endpoint):return False
        if not path_clear(self.checker,np.array([pose,endpoint])):return False
        return self._select_linear_action('view_retreat',frame,pose,endpoint,-1)

    def _observe_current_view(self,frame,pose,stopped):
        observation=self.target.latest_observation
        if observation is None or not 0<=frame.time_s-observation['time_s']<=self.v4['identity_source_age_s']:return None
        if self.target.fix is None and not observation.get('metric_ready',False):return None
        if observation['complete_view']:
            if self.target.fix is not None:return None
            if not stopped or (self._stationary_since is not None and frame.time_s-self._stationary_since<self.op['staging_observe_s']):
                self.status='v36_wait_for_complete_measurement';return np.zeros(2)
            return None
        if not stopped:self.status='v36_brake_before_view_action';return np.zeros(2)
        if self._start_view_action(frame,pose,observation):
            self.status='v36_view_action_selected';return np.zeros(2)
        return None

    def _begin_reobserve(self,frame,pose):
        pending=self.recovery.pending
        if pending is None or frame.time_s-pending['time_s']<self.op['recovery_after_s']:return False
        if self.recovery.attempts>=self.op['maximum_recoveries']:
            self.terminal=True;self.status='v4_recovery_budget_exhausted';return False
        live=self.target.live(pose,frame.time_s)
        bearing=live.get('bearing_rad') if self.target.fix is not None else None
        sign=1. if bearing is None or bearing>=0 else -1.
        return self.recovery.select('reobserve',frame,yaw=wrap(pose[2]+sign*self.op['reobserve_yaw_rad']))

    def _execute_action(self,frame,pose,stopped):
        action=self.recovery.active;kind=action['kind']
        if action['issued_s'] is None and not stopped:
            self.status='v36_brake_before_recovery';return np.zeros(2)
        timeout=self.op['reobserve_s'] if kind=='reobserve' else self.op['local_entry_reference_max_s']
        if action['issued_s'] is not None and frame.time_s-action['issued_s']>=timeout:
            self._finish_action(frame,'recovery_timed_out');return np.zeros(2)
        if kind=='view_turn':
            observation=self.target.latest_observation
            current=bool(observation is not None and
                0<=frame.time_s-observation['time_s']<=self.v4['identity_source_age_s'])
            source=self.odometry.source_pose(action['anchor'],action['origin'])
            error=wrap(source[2]+action['relative_yaw']-pose[2])
            restored=bool(current and observation['complete_view'] and observation.get('metric_ready') and
                (not action['require_heading'] or abs(error)<=self.op['staging_yaw_rad']))
            if restored:
                if stopped:self._finish_action(frame,'observation_view_restored')
                else:self.status='v36_brake_for_restored_view'
                return np.zeros(2)
            if abs(error)<=self.op['staging_yaw_rad']:
                # Heading alone is not completion. Stop for an independent
                # current observation; unresolved cropping finishes as failure.
                if not stopped:return np.zeros(2)
                since=action.setdefault('observe_since_s',frame.time_s)
                if frame.time_s-since>=self.op['staging_observe_s']:
                    self._finish_action(frame,'observation_view_unresolved')
                else:self.status='v36_observe_after_heading'
                return np.zeros(2)
            command=np.array([0.,np.clip(1.5*error,-.2,.2)])
        elif kind=='reobserve':
            error=wrap(action['yaw']-pose[2])
            if abs(error)<=.025:
                if stopped:self._finish_action(frame,'recovery_completed')
                return np.zeros(2)
            command=np.array([0.,np.clip(1.5*error,-.2,.2)])
        else:
            self.travel_history.record(self.odometry,pose,frame.time_s,frame.sequence)
            path=action['path'];origin=action['origin']
            if (action['geometry_epoch']!=self.grid.geometry_epoch or action['correction_revision']!=self.odometry.correction_revision or
                self.transit_path is not path or self._signed_path is not path or
                path_deviation(pose,path)>self.v4['local_corridor_deviation_m'] or
                abs(wrap(pose[2]-origin[2]))>self.op['entry_yaw_rad'] or
                np.linalg.norm(np.asarray(pose)[:2]-origin[:2])>self.v4['maximum_local_entry_m']):
                self._finish_action(frame,'recovery_reference_invalid');return np.zeros(2)
            done=(self._refresh_circle().clear(pose,self.op['target_endpoint_tolerance_m']) if kind=='body_recovery' else
                  np.linalg.norm(np.asarray(pose)[:2]-path[-1])<=self.op['target_endpoint_tolerance_m'])
            continuation=None;region=None
            if done and kind=='body_recovery':
                done,continuation,region=self._body_continuation(frame,pose,action)
            if done:
                if stopped:
                    self._finish_action(frame,'recovery_completed')
                    if continuation is not None:
                        self.transit_path=continuation;self.transit_role='target'
                        self.staging_heading=region['yaw'];self.staging_region=region
                        self.status='v36_recovery_route_ready'
                return np.zeros(2)
            if np.dot(path[-1]-np.asarray(pose)[:2],path[-1]-path[0])<=0:
                self._finish_action(frame,'recovery_endpoint_reached');return np.zeros(2)
            if self.odometry.stationary_rotation and not self.odometry.translation_handover_ready(frame):
                self.status='v36_recovery_wait_for_translation_reference';return np.zeros(2)
            command=np.array([action['direction']*self.v4['local_speed_m_s'],0.])
        if self._waiting_for_pivot_reference(command):return np.zeros(2)
        if not self._gate(pose,command):self.status='v36_recovery_motion_unavailable';return np.zeros(2)
        self.recovery.issue(frame,command);self.status='v36_'+kind;return command

    def _front_travel(self,frame,pose,stopped):
        if self.recovery.active is not None:return self._execute_action(frame,pose,stopped)
        if not self._refresh_circle().clear(pose):
            if not stopped:self.status='v36_brake_before_body_recovery';return np.zeros(2)
            if self._select_body_recovery(frame,pose):return self._execute_action(frame,pose,stopped)
        if self.recovery.pending is not None:
            if not stopped:self.status='v36_brake_before_reobserve';return np.zeros(2)
            if self._begin_reobserve(frame,pose):return self._execute_action(frame,pose,stopped)
            # A rejected observation is still pending during its cooldown.
            # Do not fall through into a new millimetre-scale XY destination.
            self.status=self.status if self.terminal else 'v36_wait_for_reobserve'
            return np.zeros(2)
        if self.transfer_required:
            command=self._transfer_travel(frame,pose,stopped)
            if command is not None:return command
        if self.target.fix is None:
            command=self._observe_current_view(frame,pose,stopped)
            if command is not None:return command
        return super()._travel(frame,pose,stopped)

    def step_native(self,frame,applied_vw=(0.,0.)):
        self.recovery.observe_applied(frame,applied_vw)
        if self.stage==2 and self.target.local_reference is not None:self.target.end_local_reference()
        self.odometry.prepare_motion(frame)
        packet=super().step_native(frame,applied_vw)
        path=self.transit_path
        active=bool(self.stage==2 and self._reverse_route and path is self._signed_path and path is not None)
        packet['v4'].update(transfer_observation=self._transfer_diagnostic(frame),task_region=self.target.diagnostics(),workarea_edge=self.edge_diagnostic,
            staging_region=self.staging_region,formal_staging_region=resolve(self),
            staging_plan_events=self.staging_plan_events.copy(),stage2_orientation=self.staging_orientation,
            recovery=self.recovery.diagnostics(),geometry_version=self.geometry_version,geometry_events=self.geometry_events.copy(),
            local_surface_edge=dict(self.local_edge.last,ready=self.local_edge.ready(frame.time_s)),
            stage2_reverse=dict(active=active,path_length_m=0. if not active else float(np.linalg.norm(np.diff(path,axis=0),axis=1).sum())),
            transit_clearance=self.transit_clearance_diagnostic,rejection_events=self.rejection_events,
            route_tracking=None if self.route_tracking is None else self.route_tracking.last.copy(),
            failed_routes=self.recovery.current_failures(self.odometry),
            map_layers=self.grid.map_layer_diagnostic,sensor_fusion=self.odometry.fusion_diagnostic,
            seeded_depth=self.odometry.seeded_depth_diagnostic,translation_handover=self.odometry.translation_handover_diagnostic,
            next_goal_scan=None if self.handover_scan is None else self.handover_scan.diagnostics(),
            arm_workspace_verified=False)
        packet['v3']['transit_clearance']=self.transit_clearance_diagnostic
        packet['heading_tolerance_rad']=self.op['arrival_yaw_rad']
        return packet

    def _transfer_center(self):
        source=self.transfer_source
        if source is None:return None
        pose=self.odometry.source_pose(source['anchor'],source['pose'])
        return world_points(source['point'][None,:],pose)[0]

    def _transfer_point(self):
        source=self.transfer_destination
        if source is None:return None
        pose=self.odometry.source_pose(source['anchor'],source['pose'])
        return world_points(source['point'][None,:],pose)[0,:2]

    def _transfer_event(self,event,frame,**values):
        self.transfer_events.append(dict(event=event,sequence=int(frame.sequence),
            time_s=float(frame.time_s),**values))

    def _front_select_transfer_observation(self,frame,pose):
        center=self._transfer_center();routes=self._planning_circle()
        radius=self.op['transfer_observation_radius_m']
        tolerance=self.op['target_endpoint_tolerance_m']
        if np.linalg.norm(center[:2]-pose[:2])<=radius and routes.clear(pose):
            point=np.asarray(pose)[:2].copy();path=None
        else:
            angle=math.atan2(pose[1]-center[1],pose[0]-center[0])
            radii=sorted({radius,*[r for r in self.v4['staging_target_distances_m'] if r<radius]},reverse=True)
            candidates=[];self.transfer_candidates=[]
            for r in radii:
                # Retain the existing arrival tolerance inside the requested disk.
                r=min(r,radius-tolerance)
                for offset in self.v4['staging_bearing_offsets_rad']:
                    q=center[:2]+r*np.array([math.cos(angle+offset),math.sin(angle+offset)])
                    candidates.append(((-r,float(np.linalg.norm(q-pose[:2])),abs(offset)),q))
            point=None;path=None
            for _,q in sorted(candidates,key=lambda item:item[0]):
                clear=bool(routes.clear(q))
                path=routes.plan(pose,q) if clear else None
                self.transfer_candidates.append(dict(point=q.tolist(),circle_clear=clear,
                    clear_path=path is not None,target_distance_m=float(np.linalg.norm(q-center[:2]))))
                if path is not None:point=q;break
            if point is None:return False
        self.transfer_destination=dict(anchor=int(self.odometry.anchor_id),pose=np.array(pose),
            point=base_points(np.array([[*point,0.]]),pose)[0])
        self.transit_path=path;self.transit_role='target' if path is not None else None
        self.route_tracking=None;self._signed_path=None;self._reverse_route=False
        self.transfer_state='transit' if path is not None else 'face'
        self.transfer_started_s=frame.time_s
        self.handover_scan=None
        self._transfer_event('observation_position_selected',frame,point=point.tolist(),
            center=center.tolist(),target_source_sequence=self.transfer_source['sequence'],
            already_in_range=path is None,front_required=False)
        return True

    def _start_transfer_observation(self,frame,pose):
        self.transit_path=None;self.transit_role=None;self.route_tracking=None
        self._signed_path=None;self._reverse_route=False
        self.transfer_state='observe';self.transfer_observe_since=frame.time_s
        self.transfer_started_s=frame.time_s
        self.target.pending_view_measurement=None
        self.target.view_refresh_allowed_since_s=frame.time_s
        # A new stopped checkpoint is deliberately independent of the old lock.
        self.edge=self._new_edge_reference();self.local_edge.reset()
        self.last_edge_update=-math.inf
        self._transfer_event('facing_target_stopped',frame,pose=np.asarray(pose).tolist(),
            target_distance_m=float(np.linalg.norm(self._transfer_center()[:2]-pose[:2])),
            receiver_applied_vw=self.current_applied.tolist(),
            recovery_attempts=self.recovery.attempts)

    def _front_update_transfer_observation(self,frame,pose,stopped):
        if self.transfer_state=='observe' and stopped:
            a=self.target.association_diagnostics;fix=self.target.fix
            pair=a.get('confirmation_times_s',[])
            if (a.get('reason')=='stopped_complete_pair_committed' and fix is not None and
                len(pair)==2 and min(pair)>=self.transfer_observe_since and
                fix['time_s']>=self.transfer_observe_since):
                old=self.target.center().copy()
                self.target.region=copy.deepcopy(self.target.source)
                self.target.region.update(time_s=fix['time_s'],sequence=fix['sequence'],
                    radius_m=self.op['region_radius_m'])
                self.target.region_updates+=1;self.target.geometry_revision+=1
                self._geometry_seen=self.target.geometry_revision
                self._invalidate_plans('transfer_observation_checkpoint_rebuilt',frame.time_s)
                self.edge=self._new_edge_reference();self.local_edge.reset()
                self.last_edge_update=-math.inf
                self.transfer_state='front'
                self._transfer_event('near_target_geometry_rebuilt',frame,
                    confirmation_sequences=list(a['confirmation_sequences']),
                    confirmation_times_s=list(pair),source_sequence=fix['sequence'],
                    source_time_s=fix['time_s'],old_center=old.tolist(),
                    center=self.target.center().tolist(),
                    center_step_m=float(np.linalg.norm(old[:2]-self.target.center()[:2])),
                    old_front_released=True)
        if self.transfer_state=='front':
            self.local_edge.observe(frame,pose,self.target.latest_center(),stopped)
            if stopped and self.local_edge.ready(frame.time_s):
                reference=self.local_edge.reference;edge=reference.current()
                if edge['time_s']<self.transfer_observe_since:return
                self._commit_surface_reference(reference,frame)
                self.transfer_required=False;self.transfer_state='complete'
                self.staging_orientation=None;self.view_reposition_required=False
                self.transit_path=None;self.transit_role=None;self.transit_brake_pending=False
                self.last_plan_attempt=-math.inf;self.local_wait_since=None
                self._transfer_event('near_front_ready',frame,
                    front_source_sequence=edge['sequence'],front_source_time_s=edge['time_s'],
                    front_yaw_rad=float(edge['yaw']),
                    confirmation_sequences=list(self.local_edge.last['sequences']),
                    recovery_attempts=self.recovery.attempts)

    def _transfer_travel(self,frame,pose,stopped):
        if self.transfer_source is None:
            if not self._target_available(frame.time_s):return None
            self.transfer_source=copy.deepcopy(self.target.source)
            self.transfer_source['sequence']=self.target.fix['sequence']
            self.transfer_source['time_s']=self.target.fix['time_s']
            self._transfer_event('coarse_target_bound',frame,
                source_sequence=self.target.fix['sequence'],source_time_s=self.target.fix['time_s'],
                center=self._transfer_center().tolist())
        center=self._transfer_center();self.grid.request_focus([pose[:2],center[:2]])
        if self.transfer_state in ('locate','transit'):
            if self.transit_brake_pending:
                if not stopped:self.status='v36_brake_before_transfer_replan';return np.zeros(2)
                self.transit_brake_pending=False
            point=self._transfer_point()
            if self.transit_path is None:
                routes=self._planning_circle()
                if point is not None and routes.clear(point):
                    self.transit_path=routes.plan(pose,point)
                    if self.transit_path is not None:self.transit_role='target'
                if self.transit_path is None:
                    if frame.time_s-self.last_plan_attempt<.4:return np.zeros(2)
                    self.last_plan_attempt=frame.time_s
                    if not self._select_transfer_observation(frame,pose):
                        return self._transit_stop_replan('v36_no_reachable_transfer_observation')
            if self.transfer_state=='transit':
                extra=margin(self._refresh_circle(),pose)
                command,done=self._transit_command(pose,self.transit_path,
                    speed_cap(extra,self.v3['transit_speed_m_s'],self.v3['clearance_following']),
                    endpoint_tolerance=self.op['target_endpoint_tolerance_m'],lookahead=.2)
                if done:
                    if not stopped:self.status='v36_brake_at_transfer_observation';return np.zeros(2)
                    # Evaluate the actual stopped pose, rather than a planned endpoint.
                    if np.linalg.norm(center[:2]-pose[:2])>self.op['transfer_observation_radius_m']+(self.op['clipped_view_lateral_limit_m'] if self.category=='sink' else 0.):
                        self.transit_path=None;self.transfer_destination=None
                        self.status='v36_transfer_endpoint_outside_observation_disk';return np.zeros(2)
                    self.transit_path=None;self.transit_role=None;self.route_tracking=None
                    self._signed_path=None;self._reverse_route=False
                    self.transfer_state='face';self.transfer_started_s=frame.time_s
                else:
                    if path_deviation(pose,self.transit_path)>self._route_deviation_limit():
                        self.transit_path=None;self.transit_role=None;self.route_tracking=None
                        self.transit_brake_pending=True
                        self.status='v4_reconnect_route_from_current_pose';return np.zeros(2)
                    if (abs(command[0])>0 and self.odometry.stationary_rotation and
                        not self.odometry.translation_handover_ready(frame)):
                        self.status='v36_transfer_wait_for_translation_reference';return np.zeros(2)
                    if self._waiting_for_pivot_reference(command):return np.zeros(2)
                    if not self._gate(pose,command):
                        return self._transit_stop_replan('v36_transfer_current_motion_rejected')
                    self.status='v36_transfer_to_observation';return command
        if self.transfer_state=='face':
            error=wrap(math.atan2(center[1]-pose[1],center[0]-pose[0])-pose[2])
            if abs(error)>self.op['staging_yaw_rad']:
                if abs(self.current_applied[0])>.005:self.status='v36_transfer_brake_before_facing';return np.zeros(2)
                command=np.array([0.,np.clip(1.5*error,-self.v4['center_angular_speed_rad_s'],self.v4['center_angular_speed_rad_s'])])
                if self._waiting_for_pivot_reference(command):return np.zeros(2)
                if not self._gate(pose,command):
                    return self._transit_stop_replan('v36_transfer_facing_motion_rejected')
                self.status='v36_transfer_face_target';return command
            if not stopped:self.status='v36_transfer_brake_before_observing';return np.zeros(2)
            self._start_transfer_observation(frame,pose)
        if self.transfer_state in ('observe','front'):
            if frame.time_s-self.transfer_started_s>=self.op['next_goal_scan_max_s']:
                self.transfer_state='face';self.transfer_observe_since=None
                self.transfer_started_s=frame.time_s
                return self._transit_stop_replan('v36_transfer_current_observation_unavailable')
            self.status='v36_transfer_wait_for_'+self.transfer_state
            return np.zeros(2)
        return None

    def _transfer_diagnostic(self,frame):
        center=self._transfer_center();point=self._transfer_point()
        return dict(required=self.transfer_required,state=self.transfer_state,
            radius_m=self.op['transfer_observation_radius_m'],
            coarse_center=None if center is None else center.tolist(),
            observation_position=None if point is None else point.tolist(),
            observe_since_s=self.transfer_observe_since,
            events=copy.deepcopy(self.transfer_events),candidates=copy.deepcopy(self.transfer_candidates),
            front_required_for_transfer=False,planned_observation_uses_recovery_budget=False,
            free_space_authority=False)

    def update_semantics(self,frame,pose):
        if self.category!='sink':return self._front_update_semantics(frame,pose)
        stopped=bool(np.max(abs(self.current_applied))<=.005)
        self._stationary_since=(frame.time_s if self._stationary_since is None else self._stationary_since) if stopped else None
        since=self.transfer_observe_since if self.transfer_required and self.transfer_state=='observe' else self._stationary_since
        self.target.view_refresh_allowed_since_s=since if stopped and (self.target.fix is None or self.transfer_state=='observe') else None
        TargetCenteredPolicy.update_semantics(self,frame,pose)
        if self.transfer_required:self._update_transfer_observation(frame,pose,stopped)
        self.edge_diagnostic=self.edge.diagnostics(pose,frame.time_s)

    def _near_side_offsets(self):
        step=min(abs(x) for x in self.v4['staging_bearing_offsets_rad'] if x)
        return [0.,*[sign*a for a in np.arange(step,math.pi/2+1e-9,step) for sign in (-1,1)]]

    def _select_transfer_observation(self,frame,pose):
        if self.category!='sink':return self._front_select_transfer_observation(frame,pose)
        center=self._transfer_center();routes=self._planning_circle();radius=self.op['transfer_observation_radius_m']
        self.transfer_candidates=[];point=None;path=None
        if np.linalg.norm(center[:2]-pose[:2])<=radius and routes.clear(pose):point=pose[:2].copy()
        else:
            angle=math.atan2(pose[1]-center[1],pose[0]-center[0])
            for r in (radius,radius+self.op['clipped_view_lateral_limit_m']):
                for offset in self._near_side_offsets():
                    q=center[:2]+r*np.array([math.cos(angle+offset),math.sin(angle+offset)])
                    clear=bool(routes.clear(q));route=routes.plan(pose,q) if clear else None
                    self.transfer_candidates.append(dict(point=q.tolist(),radius_m=r,offset_rad=float(offset),circle_clear=clear,clear_path=route is not None))
                    if route is not None:point=q;path=route;break
                if point is not None:break
        if point is None:return False
        self.transfer_destination=dict(anchor=int(self.odometry.anchor_id),pose=pose.copy(),point=base_points(np.array([[*point,0.]]),pose)[0])
        self.transit_path=path;self.transit_role='target' if path is not None else None
        self.route_tracking=None;self._signed_path=None;self._reverse_route=False
        self.transfer_state='transit' if path is not None else 'face';self.transfer_started_s=frame.time_s;self.handover_scan=None
        self._transfer_event('observation_position_selected',frame,point=point.tolist(),center=center.tolist(),
            target_source_sequence=self.transfer_source['sequence'],already_in_range=path is None,front_required=False)
        return True

    def _update_transfer_observation(self,frame,pose,stopped):
        if self.category!='sink':return self._front_update_transfer_observation(frame,pose,stopped)
        if self.transfer_state!='observe' or not stopped:return
        a=self.target.association_diagnostics;fix=self.target.fix;pair=a.get('confirmation_times_s',[])
        if a.get('reason')!='stopped_complete_pair_committed' or fix is None or len(pair)!=2 or min(pair)<self.transfer_observe_since:return
        self.target.region=copy.deepcopy(self.target.source)
        self.target.region.update(time_s=fix['time_s'],sequence=fix['sequence'],radius_m=self.op['region_radius_m'])
        self.target.region_updates+=1;self.target.geometry_revision+=1
        self._invalidate_plans('basin_observation_checkpoint_rebuilt',frame.time_s)
        self.transfer_required=False;self.transfer_state='complete';self.staging_orientation=None
        self.basin_staging_source=None;self.transit_brake_pending=False;self.local_wait_since=None;self.last_plan_attempt=-math.inf
        self._observe_basin_orientation(frame,pose)
        self._transfer_event('near_basin_ready',frame,confirmation_sequences=list(a['confirmation_sequences']),
            source_sequence=fix['sequence'],source_time_s=fix['time_s'],center=self.target.center().tolist(),
            front_required=False,recovery_attempts=self.recovery.attempts)

    def _observe_basin_orientation(self,frame,pose):
        source=self.target.surface_source
        self.basin_orientation_source=None;self.basin_staging_reached=False
        if source is None:return
        model=fit_basin_orientation(source['points'],self.op['edge_max_residual_m'],
            self.target.p['minimum_depth_points'])
        if model is None:return
        reference=self.target.install_front_reference(model,source)
        if reference is not None:
            self._transfer_event('basin_front_center_observed',frame,**reference)
        self.basin_orientation_source=dict(anchor=source['anchor'],pose=source['pose'].copy(),
            yaw=model['yaw'],sequence=source['sequence'],time_s=source['time_s'])
        self._transfer_event('basin_parking_orientation_observed',frame,
            source_sequence=source['sequence'],source_time_s=source['time_s'],
            points=model['points'],residual_m=model['residual_m'],normal_base=model['normal'].tolist(),
            guides_parking_pose_only=True,free_space_authority=False)

    def _basin_parking_heading(self):
        source=self.basin_orientation_source
        if source is None:return None
        pose=self.odometry.source_pose(source['anchor'],source['pose'])
        return wrap(pose[2]+source['yaw'])

    def _select_dock(self,frame,pose):
        if self.category!='sink':return super()._select_dock(frame,pose)
        center=self.target.center();routes=self._planning_circle();self.staging_candidates_diagnostic=[]
        old=getattr(self,'basin_staging_source',None)
        if old is not None:
            q=world_points(old['point'][None,:],self.odometry.source_pose(old['anchor'],old['pose']))[0,:2]
            path=routes.plan(pose,q) if routes.clear(q) else None
            if path is not None:
                self.transit_path=path;self.transit_role='target';self.route_tracking=None;return True
            self.basin_staging_source=None
        heading=self._basin_parking_heading()
        angle=(math.atan2(pose[1]-center[1],pose[0]-center[0]) if heading is None else wrap(heading+math.pi))
        distance=np.linalg.norm(center[:2]-pose[:2])
        for offset in self._near_side_offsets():
            for radius in sorted(self.v4['staging_target_distances_m']):
                if heading is None and radius>=distance-self.op['target_endpoint_tolerance_m']:continue
                q=center[:2]+radius*np.array([math.cos(angle+offset),math.sin(angle+offset)])
                clear=bool(routes.clear(q));path=routes.plan(pose,q) if clear else None
                self.staging_candidates_diagnostic.append(dict(point=q.tolist(),radius_m=radius,offset_rad=float(offset),circle_clear=clear,clear_path=path is not None,front_used=False))
                if path is not None:
                    self.transit_path=path;self.transit_role='target';self.route_tracking=None;self._signed_path=None
                    self.basin_staging_source=dict(anchor=int(self.odometry.anchor_id),pose=pose.copy(),point=base_points(np.array([[*q,0.]]),pose)[0])
                    self.staging_region=dict(center=q.tolist(),yaw=math.atan2(center[1]-q[1],center[0]-q[0]),edge_referenced=False)
                    self._transfer_event('basin_approach_position_selected',frame,point=q.tolist(),front_required=False,
                        parking_heading_rad=heading,orientation_source_sequence=(None if self.basin_orientation_source is None else self.basin_orientation_source['sequence']),
                        orientation_source_time_s=(None if self.basin_orientation_source is None else self.basin_orientation_source['time_s']))
                    return True
        return False

    def _travel(self,frame,pose,stopped):
        if self.category!='sink':return self._front_travel(frame,pose,stopped)
        from .approach import measured_gap
        self.travel_history.record(self.odometry,pose,frame.time_s,frame.sequence)
        if self.recovery.active is not None:return self._execute_action(frame,pose,stopped)
        if not self._refresh_circle().clear(pose):
            if stopped and self._select_body_recovery(frame,pose):return self._execute_action(frame,pose,stopped)
            self.status='v36_observe_current_body_clearance';return np.zeros(2)
        if self.target.fix is None:
            live=self.target.live_with_depth(frame,pose)
            if (live.get('valid') and live.get('current_complete') and
                0<=live.get('source_age_s',math.inf)<=self.target.p['local_source_age_s']):
                # Keep the existing stopped-pair requirement; give it time to run.
                # An obsolete bearing-exploration route must not bypass observation selection.
                self.transit_path=None;self.transit_role=None;self.route_tracking=None
                self._signed_path=None;self._reverse_route=False;self.transit_brake_pending=True
                self.status='v36_stop_for_first_metric_basin_pair';return np.zeros(2)
        if self.transfer_required:
            command=self._transfer_travel(frame,pose,stopped)
            if command is not None:return command
        if not self._target_available(frame.time_s):return TargetCenteredPolicy._travel(self,frame,pose,stopped)
        live=self.target.live_with_depth(frame,pose);gap=measured_gap(frame,self.adapter,self.config,live)
        self.live_target=live;self.range_result=gap
        if self.basin_orientation_source is not None and self.basin_staging_reached:
            center=self.target.center()
            error=wrap(math.atan2(center[1]-pose[1],center[0]-pose[0])-pose[2])
            if abs(error)>self.op['staging_yaw_rad']:
                if abs(self.current_applied[0])>.005:
                    self.status='v36_brake_before_parked_basin_facing';return np.zeros(2)
                command=np.array([0.,np.clip(1.5*error,-self.v4['center_angular_speed_rad_s'],self.v4['center_angular_speed_rad_s'])])
                if self._waiting_for_pivot_reference(command):return np.zeros(2)
                if not self._gate(pose,command):
                    self.status='v36_parked_basin_facing_brake';return np.zeros(2)
                self.status='v36_face_basin_at_parking_pose';return command
        if (live.get('valid') and gap.get('valid') and gap.get('associated_with_target') and
            (self.basin_orientation_source is None or self.basin_staging_reached)):
            if not stopped:self.status='v36_stop_before_basin_approach';return np.zeros(2)
            self.transit_path=None;self.transit_role=None;self.route_tracking=None
            self.stage=3;self.phase='entry';self.entry_history.clear()
            self.entry_history.record(self.odometry,pose,frame.time_s,frame.sequence,True)
            self.status='v36_basin_visual_handover';return np.zeros(2)
        if self.transit_brake_pending:
            if not stopped:return np.zeros(2)
            self.transit_brake_pending=False
        if self.transit_path is None and not self._select_dock(frame,pose):
            self.status='v36_wait_reachable_basin_view';return np.zeros(2)
        extra=margin(self._refresh_circle(),pose)
        command,done=self._transit_command(pose,self.transit_path,
            speed_cap(extra,self.v3['transit_speed_m_s'],self.v3['clearance_following']),
            endpoint_tolerance=self.op['target_endpoint_tolerance_m'],lookahead=.2)
        if done:
            if stopped:
                self.transit_path=None;self.transit_role=None;self.route_tracking=None;self.basin_staging_source=None
                self.basin_staging_reached=True
            self.status='v36_basin_view_position_reached';return np.zeros(2)
        if path_deviation(pose,self.transit_path)>self._route_deviation_limit():
            self.transit_path=None;self.route_tracking=None;self.transit_brake_pending=True
            self.status='v4_reconnect_route_from_current_pose';return np.zeros(2)
        if abs(command[0])>0 and self.odometry.stationary_rotation and not self.odometry.translation_handover_ready(frame):
            self.status='v36_wait_current_translation_reference';return np.zeros(2)
        if self._waiting_for_pivot_reference(command):return np.zeros(2)
        if not self._gate(pose,command):
            self.transit_path=None;self.route_tracking=None;self.transit_brake_pending=True
            self.status='v36_basin_transit_brake';return np.zeros(2)
        self.status='v36_basin_radial_transit';return command

    def _align(self,frame,pose,stopped):
        if self.category!='sink' or self.phase in ('exit','recovery_brake'):return self._front_align(frame,pose,stopped)
        from .approach import measured_gap,arrival
        from .visual_control import ObservedTracePlan
        live=self.target.live_with_depth(frame,pose);gap=measured_gap(frame,self.adapter,self.config,live)
        self.live_target=live;self.range_result=gap
        self.entry_history.record(self.odometry,pose,frame.time_s,frame.sequence)
        self.arrival_result=basin_arrival(live,gap,self.v4,self.v4['transit_memory_s'])
        self.arrival_result.update(surface_normal_checked=False,arrival_protocol='complete_reference_with_current_semantic_or_registered_depth_continuity_v2')
        stop_goal=bool(self.arrival_result['eligible'] and (self.accept_closest_clear or
            gap.get('front_gap_m',math.inf)<=self.v4['desired_gap_m']+self.v4['endpoint_target_tolerance_m']))
        if not stop_goal:
            self.confirmation.reset()
        elif self.confirmation.update(frame.time_s,stopped,self.arrival_result,live):
            if not self._gate(pose,np.zeros(2)):self.status='v36_arrival_body_not_certified';return np.zeros(2)
            self.entry_history.record(self.odometry,pose,frame.time_s,frame.sequence,True)
            self.dock_plan=ObservedTracePlan.make(self.entry_history.records,live['source_sequence'],live['source_time_s'])
            self.terminal=True;self.phase='docked';self.status='arrived_rgbd_confirmed';return np.zeros(2)
        if stop_goal:
            self.status='v36_stopped_basin_confirmation';return np.zeros(2)
        if not live.get('valid') or not gap.get('valid') or not gap.get('associated_with_target'):
            self.confirmation.reset();self.status='v36_wait_current_basin_identity_and_depth'
            if self.local_wait_since is None:self.local_wait_since=frame.time_s
            if frame.time_s-self.local_wait_since>=self.v4['local_wait_s']:
                self.stage=2;self.phase='transit';self.transit_path=None;self.route_tracking=None
                self.basin_staging_source=None;self.basin_staging_reached=False;self.local_wait_since=None
            return np.zeros(2)
        self.local_wait_since=None
        if gap['front_gap_m']<self.v4['minimum_gap_m']:
            self.stage=2;self.phase='transit';self.transit_path=None;self.route_tracking=None;self.basin_staging_source=None;self.basin_staging_reached=False
            self.status='v36_basin_back_to_stage2_clearance';return np.zeros(2)
        error=live['center_error'];yaw=live['centering_yaw_error_rad']
        w=0. if abs(error)<=self.v4['local_center_deadband'] else float(np.clip(1.5*yaw,-self.v4['local_angular_limit_rad_s'],self.v4['local_angular_limit_rad_s']))
        v=min(self.v4['local_speed_m_s'],max(0.,.6*(gap['front_gap_m']-self.v4['desired_gap_m'])))
        if abs(error)>self.v4['approach_center_tolerance']:v=0.
        command=np.array([v,w])
        if self._waiting_for_pivot_reference(command):return np.zeros(2)
        if v>0 and self.odometry.stationary_rotation and not self.odometry.translation_handover_ready(frame):
            self.status='v36_wait_local_translation_reference';return np.zeros(2)
        if not self._gate(pose,command):
            self.accept_closest_clear=True;self.status='v36_basin_local_motion_brake';return np.zeros(2)
        self.visual_control_diagnostic=dict(angular_source='measured_basin_front_reference_reprojected_with_current_pose',normal_used=False,
            current_depth_stop=True,geometry_timestamp_restamped=False)
        self.status='v36_basin_center_and_range_approach';return command
