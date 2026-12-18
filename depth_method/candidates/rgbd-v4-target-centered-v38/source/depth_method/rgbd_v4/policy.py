"""V4 task state machine: circle transit, image centring, one straight entry."""
import math
import time
import numpy as np
from rgbdnav.planning import wrap
from rgbd_v2.semantic_async import AsyncSemantics, SemanticSource
from rgbd_v3.policy import CircularNavigationPolicy
from rgbd_v3.checker import RetraceChecker
from rgbd_v3.geometry import rotation_radius
from rgbd_v3.semantic_map import SemanticAtlas
from rgbd_v3.bearing_guidance import BearingGuidance
from rgbd_v3.trajectory import DockPlan, PathFollower, transit_command, path_clear
from rgbd_v3.transit_clearance import margin, path_deviation
from rgbd_v3.transit_following import ClearanceConnector, speed_cap
from rgbd_v3.return_trace import TravelHistory, departure_prefix
from .observation import ObservationLoop
from .configuration import validate
from .target import TargetTrack
from .approach import measured_gap, arrival, straight_entry, Confirmation
from .visual_control import command as visual_command, ObservedTracePlan
from . import REVISION


class TargetCenteredPolicy(ObservationLoop, CircularNavigationPolicy):
    def _make_checker(self,grid,settings):
        return RetraceChecker(grid,settings)

    def _make_confirmation(self):
        return Confirmation(self.v4)

    def __init__(self,config,category,detector=None,peek_side=0):
        self.v4=validate(config);self.v3=config['development']['stage2_navigation']['v3']
        self.initialize_observation(config,category)
        self.checker=self._make_checker(self.grid,self.settings['depth_v2'])
        self.radius=rotation_radius(self.grid.settings['body_bounds_m'],config['robot']['obstacle_margin_m'])
        self.atlas=SemanticAtlas(config['camera'])
        self.semantic_worker=AsyncSemantics(detector) if detector is not None else None
        self.semantic_last_submission=-math.inf;self.semantic_records=[];self.semantic_coverage=np.zeros(24,bool)
        self.phase='panorama';self.followup_goal_category=None
        self.circle=None;self.circle_version=None;self.transit_path=None;self.transit_role=None
        self.dock_plan=None;self.follower=None;self.pending_category=None;self.entry_committed=False
        self.entry_replans=0;self.last_plan_attempt=-math.inf;self.last_failure=None
        self.confirm_started=None;self.confirm_sequences=set();self.executed_entry=[]
        self.staging_observe_since=None;self.scan_after_panorama=False
        self.last_moved_pose=None;self.last_moved_s=None;self.recovery_exit=False;self.recovery_reason=None
        self.selected_standoff=self.v4['desired_gap_m'];self.local_staging_reposition=False
        self.bearing_guide=BearingGuidance(config,self.adapter,self.v3)
        self.bearing_considered_sequence=-1;self.bearing_route_source=None;self.bearing_selection_diagnostic=None
        self.reserved_routes=None;self.transit_brake_pending=False
        self.transit_clearance_diagnostic={};self._reserve_cache=None;self.transit_connector=None
        self.travel_history=TravelHistory();self.return_selection=None;self.return_completed=None
        self.confirmation=self._make_confirmation();self.live_target={};self.range_result={};self.arrival_result={}
        self.center_started=None;self.observation_moves=0;self.center_recoveries=0
        self.staging_candidates_diagnostic=[];self.local_wait_since=None;self.view_reposition_required=False
        self.accept_closest_clear=False
        self.entry_history=TravelHistory();self.entry_reference_plan=None
        # No FrontalHandover, ApproachReference, PracticalDock, support-plane
        # tracker or legacy observation planner is constructed in this mode.

    def reset_goal_observation(self,category):
        import uuid
        self.grid.focus_tiles.clear();self.category=category;self.epoch=uuid.uuid4().hex;self.leg+=1
        self.target=self._make_target(self.config,category,self.adapter,self.odometry)
        self.goal_assessment=dict(status='unobserved',source_sequence=None)
        self.zero_since=None;self.blocker=None;self._lease_cache=None
        self.bearing_considered_sequence=-1;self.bearing_route_source=None
        self.confirmation.reset();self.live_target={};self.range_result={};self.arrival_result={}
        self.local_wait_since=None;self.center_started=None;self.observation_moves=0;self.center_recoveries=0
        self.view_reposition_required=False
        self.accept_closest_clear=False
        self.entry_history.clear();self.entry_reference_plan=None

    def set_goal(self,category):
        if self.terminal and self.status=='arrived_rgbd_confirmed' and self.dock_plan is not None:
            current=self.grid.current_pose
            circle=self._refresh_circle()
            if circle.clear(current) and departure_prefix(circle,current,self.v3['earlier_return']) is not None:
                self.reset_goal_observation(category)
                self.stage=2;self.phase='transit';self.terminal=False;self.pending_category=None
                self.dock_plan=None;self.follower=None;self.transit_path=None;self.transit_role=None
                self.entry_committed=False;self.travel_history.clear();self.last_moved_pose=None;self.last_moved_s=None
                self.staging_observe_since=None;self.semantic_last_submission=-math.inf
                self.loop_windows.open('next_target_from_clear_circle')
                self.status='v4_next_target_from_clear_circle';return
        return CircularNavigationPolicy.set_goal(self,category)

    def update_semantics(self,frame,pose):
        if self.semantic_worker is None:return
        for result in self.semantic_worker.poll():
            source=result['source'];age=frame.time_s-source.frame.time_s
            accepted=result.get('error') is None and 0<=age<=self.v3['semantic_max_source_age_s']
            record=dict(sequence=source.frame.sequence,source_time_s=source.frame.time_s,age_s=age,
                        accepted=accepted,error=result.get('error'))
            if accepted:
                self.atlas.observe(source,result.get('relevance_scores',{}))
                if source.task_epoch==self.epoch and source.category==self.category:
                    self.bearing_guide.observe(source,result['detections'])
                    corrected=self.odometry.source_pose(source.anchor,np.asarray(source.odom_pose))
                    if hasattr(self.target,'faucet_calibration'):
                        self.target.identity_landmarks=(source.frame.sequence,source.frame.time_s,result.get('identity_landmarks',[]))
                    self.target.update_native(source.frame,corrected,result['detections'],
                        anchor=source.anchor,source_pose=source.odom_pose)
                else:record['target_rejected_reason']='different_task_epoch_or_category'
            self.semantic_records.append(record)
        self.semantic_records=self.semantic_records[-24:]
        self.semantic_coverage=self.atlas.coverage(self.odometry,self.category)
        if frame.time_s-self.semantic_last_submission>=self.v3['semantic_period_s']-1e-8:
            self.semantic_worker.submit(SemanticSource(frame,self.odometry.anchor_id,tuple(pose),self.category,self.epoch))
            self.semantic_last_submission=frame.time_s

    def _target_available(self,stamp):
        return bool(self.target.fix is not None and 0<=stamp-self.target.fix['time_s']<=self.v4['transit_memory_s'])

    def _select_dock(self,frame,pose):
        target=self.target.center()
        if target is None:return False
        routes=self._planning_circle();delta=pose[:2]-target[:2]
        angle=math.atan2(delta[1],delta[0]);candidates=[]
        for radius in self.v4['staging_target_distances_m']:
            for offset in self.v4['staging_bearing_offsets_rad']:
                point=target[:2]+radius*np.array([math.cos(angle+offset),math.sin(angle+offset)])
                if not routes.clear(point):continue
                distance=float(np.linalg.norm(point-pose[:2]))
                if self.view_reposition_required and distance<.15:continue
                candidates.append((3.*radius+.3*distance+.05*abs(offset),point))
        self.staging_candidates_diagnostic=[]
        for _,point in sorted(candidates,key=lambda x:x[0])[:12]:
            path=routes.plan(pose,point)
            self.staging_candidates_diagnostic.append(dict(point=point.tolist(),clear_path=path is not None))
            if path is not None:
                self.transit_path=path;self.transit_role='target';return True
        self.last_failure='no_reachable_target_view_circle';return False

    def _travel(self,frame,pose,stopped):
        self.travel_history.record(self.odometry,pose,frame.time_s,frame.sequence)
        circle=self._refresh_circle()
        if not circle.clear(pose):
            self.status='v4_current_circle_needs_observation';return np.zeros(2)
        if self.transit_brake_pending:
            if not stopped:self.status='v4_brake_before_replan';return np.zeros(2)
            self.transit_brake_pending=False
        target=self._target_available(frame.time_s)
        if target:
            center=self.target.center();self.grid.request_focus([pose[:2],center[:2]])
            live=self.target.live(pose,frame.time_s)
            self.live_target=live
            # At a clear circle a live target within one metre is sufficient
            # to aim and measure approach; a fitted facade is never required.
            if not self.view_reposition_required and live.get('valid') and np.linalg.norm(center[:2]-pose[:2])<=1.0:
                if not stopped:self.status='v4_stop_before_visual_approach';return np.zeros(2)
                self.transit_path=None;self.transit_role=None
                self.stage=3;self.phase='entry_turn';self.center_started=frame.time_s
                self.loop_windows.open('stopped_target_handover')
                self.status='v4_target_view_handover';return np.zeros(2)
        else:self.grid.focus_tiles.clear()
        if target and self.transit_role!='target':self.transit_path=None
        bearings=self.bearing_guide.recent(frame.time_s,self.category,self.epoch,self.odometry)
        if (not target and self.transit_role=='exploration' and len(bearings)>=self.v3['bearing_minimum_observations']
                and bearings[-1]['sequence']>self.bearing_considered_sequence):self.transit_path=None
        if self.transit_role=='target' and not target:self.transit_path=None;self.transit_role=None
        if self.transit_path is None:
            self.transit_connector=None
            if frame.time_s-self.last_plan_attempt<.5:return np.zeros(2)
            self.last_plan_attempt=frame.time_s
            planned=self._select_dock(frame,pose) if target else (
                self._select_bearing_observation(frame,pose) or self._select_exploration(frame,pose))
            if not planned:
                self.status='v4_observe_for_circular_route';command=np.array([0.,.2])
                if self._waiting_for_pivot_reference(command):return np.zeros(2)
                return command if self._gate(pose,command) else np.zeros(2)
        maximum=self.v3['transit_speed_m_s'] if self.transit_role=='target' else self.v3['exploration_speed_m_s']
        routes=self._planning_circle();extra=margin(circle,pose)
        command,done=transit_command(pose,self.transit_path,speed_cap(extra,maximum,self.v3['clearance_following']),
            endpoint_tolerance=.04,lookahead=.15 if extra<.05 else .30)
        if done:
            if not stopped:return np.zeros(2)
            role=self.transit_role;self.transit_path=None;self.transit_role=None
            self.atlas.visited(pose)
            if role=='target':
                self.stage=3;self.phase='entry_turn';self.center_started=frame.time_s
                self.view_reposition_required=False
                self.loop_windows.open('stopped_target_handover')
            else:self.loop_windows.open('reached_observation_position')
            self.status='v4_circle_subgoal_reached';return np.zeros(2)
        if self.transit_connector is None and extra<routes.reserve and len(self.transit_path)>1:
            if np.linalg.norm(self.transit_path[0]-pose[:2])>.012:return self._transit_stop_replan('v4_prepare_clearance_connector')
            self.transit_connector=ClearanceConnector(self.transit_path[1],self.v3['clearance_following'])
        if self.transit_connector is not None:
            command,complete=self.transit_connector.command(pose,stopped,extra,routes.reserve)
            if complete:return self._transit_stop_replan('v4_clearance_connector_complete')
        if self._waiting_for_pivot_reference(command):return np.zeros(2)
        if not command.any() or path_deviation(pose,self.transit_path)>self.v3['transit_replan_deviation_m']:
            return self._transit_stop_replan('v4_transit_tracking_brake')
        original=command.copy()
        if command[0]>0:
            selected=None
            for cap in (float(command[0]),.08,.04):
                if cap>original[0]+1e-9:continue
                candidate=original.copy();candidate[0]=min(candidate[0],cap)
                if self._reserved_lease(pose,self.current_applied,candidate):selected=candidate;break
            if selected is None:return self._transit_stop_replan('v4_tracking_reserve_brake')
            command=selected
        if not self._gate(pose,command):return self._transit_stop_replan('v4_live_sweep_brake')
        self.status='v4_fast_target_transit' if target else 'v4_semantic_exploration_transit'
        return command

    def _confirm(self,frame,pose,stopped,live,gap):
        self.arrival_result=arrival(live,gap,self.v4)
        if (not self.accept_closest_clear and gap.get('front_gap_m',math.inf)>
                self.v4['desired_gap_m']+self.v4['endpoint_target_tolerance_m']):
            self.confirmation.reset();return False
        success=self.confirmation.update(frame.time_s,stopped,self.arrival_result,live)
        if success:
            if self.dock_plan is None:
                # A zero-length executed entry supports uniform, bounded
                # departure handling when the circle itself is already near.
                self.travel_history.freeze(self.odometry,pose,frame.time_s,frame.sequence)
                self.dock_plan=DockPlan.make(self.odometry.anchor_id,pose,pose,np.array([pose,pose]),
                    live['source_sequence'],live['source_time_s'])
            else:
                # Arrival may occur before the original endpoint. Authorize
                # only the already traversed prefix for the subsequent exit.
                poses,staging=self.dock_plan.current(self.odometry)
                if self.entry_history.records:
                    actual=np.array([self.odometry.source_pose(r['anchor'],r['pose']) for r in self.entry_history.records])
                    prefix=np.vstack((actual,pose));staging=actual[0]
                else:
                    nearest=int(np.argmin(np.linalg.norm(poses[:,:2]-pose[:2],axis=1)))
                    prefix=np.vstack((poses[:nearest+1],pose))
                if not path_clear(self.checker,prefix,self.v3['entry_tracking_margin_m']):
                    self.status='v4_actual_arrival_prefix_not_clear';return True
                if self.entry_history.records:
                    self.entry_history.record(self.odometry,pose,frame.time_s,frame.sequence,True)
                    self.dock_plan=ObservedTracePlan.make(self.entry_history.records,live['source_sequence'],live['source_time_s'])
                else:
                    self.dock_plan=DockPlan.make(self.odometry.anchor_id,pose,staging,prefix,
                        live['source_sequence'],live['source_time_s'])
            self.terminal=True;self.phase='docked';self.status='arrived_rgbd_confirmed'
        return bool(self.arrival_result['eligible'])

    def _local_hold(self,frame,pose,reason):
        self.status=reason
        if self.local_wait_since is None:self.local_wait_since=frame.time_s
        if frame.time_s-self.local_wait_since<self.v4['local_wait_s']:return np.zeros(2)
        self.local_wait_since=None
        if self.phase=='entry' and self.dock_plan is not None:
            self._request_entry_recovery(reason)
        elif self.observation_moves<self.v4['maximum_observation_moves']:
            self.observation_moves+=1;self.stage=2;self.phase='transit'
            self.transit_path=None;self.transit_role=None;self.view_reposition_required=True
            self.staging_observe_since=None;self.status='v4_reposition_for_target_view'
        else:
            self.terminal=True;self.status='v4_target_view_unavailable'
        return np.zeros(2)

    def _align(self,frame,pose,stopped):
        if self.phase in ('exit','recovery_brake'):
            return CircularNavigationPolicy._align(self,frame,pose,stopped)
        if self.phase=='entry':self.entry_history.record(self.odometry,pose,frame.time_s,frame.sequence)
        live=self.target.live(pose,frame.time_s);self.live_target=live
        gap=measured_gap(frame,self.adapter,self.config,live);self.range_result=gap
        if not live.get('valid') or not live.get('horizontal_complete') or live.get('source_age_s',math.inf)>self.v4['local_source_age_s']:
            self.confirmation.reset();return self._local_hold(frame,pose,'v4_wait_current_target_identity')
        if self._confirm(frame,pose,stopped,live,gap):
            self.status='arrived_rgbd_confirmed' if self.terminal else 'v4_stopped_centered_confirmation'
            return np.zeros(2)
        if self.phase=='entry_turn':
            self.travel_history.record(self.odometry,pose,frame.time_s,frame.sequence)
            if not self._refresh_circle().clear(pose):self.status='v4_aim_circle_not_clear';return np.zeros(2)
            if abs(live['center_error'])>self.v4['horizontal_center_tolerance']*.6:
                self.staging_observe_since=None
                # Image coordinates include camera mounting offset; use the
                # calibrated ray, not a support-plane normal, to turn.
                error=live['centering_yaw_error_rad']
                command=np.array([0.,np.clip(1.5*error,-self.v4['center_angular_speed_rad_s'],self.v4['center_angular_speed_rad_s'])])
                if self._waiting_for_pivot_reference(command):return np.zeros(2)
                self.status='v4_center_target_in_image'
                return command if self._gate(pose,command) else np.zeros(2)
            if not stopped:return np.zeros(2)
            if self.staging_observe_since is None:self.staging_observe_since=frame.time_s
            if live['source_time_s']<self.staging_observe_since:
                self.status='v4_wait_stopped_fresh_target';return np.zeros(2)
            if not gap.get('valid') or not gap.get('associated_with_target'):
                return self._local_hold(frame,pose,'v4_wait_target_workarea_depth')
            length=max(0.,gap['front_gap_m']-self.v4['desired_gap_m'])
            if length>self.v4['maximum_local_entry_m']+1e-9:
                # Stay in circle transit until one short entry can reach the
                # desired range. Do not commit a truncated line that ends far.
                self.stage=2;self.phase='transit';self.transit_path=None;self.transit_role=None
                self.view_reposition_required=True;self.staging_observe_since=None
                self.local_wait_since=None;self.last_plan_attempt=-math.inf
                self.status='v4_continue_circle_transit_until_entry_range'
                return np.zeros(2)
            if length<.02:
                return self._local_hold(frame,pose,'v4_close_but_not_confirmed')
            poses=straight_entry(self.checker,pose,length,self.v4['maximum_local_entry_m'],self.v3['entry_tracking_margin_m'])
            if poses is None:
                # A farther circle view can still yield a shorter certified
                # approach. No curved precision-pose search is introduced.
                self.accept_closest_clear=True
                if self._confirm(frame,pose,stopped,live,gap):
                    self.status='arrived_rgbd_confirmed' if self.terminal else 'v4_closest_clear_confirmation'
                    return np.zeros(2)
                return self._local_hold(frame,pose,'v4_short_entry_collision_or_unknown')
            self.travel_history.freeze(self.odometry,pose,frame.time_s,frame.sequence)
            self.dock_plan=DockPlan.make(self.odometry.anchor_id,pose,pose,poses,live['source_sequence'],live['source_time_s'])
            self.follower=PathFollower(poses,max_deviation=.025)
            self.entry_committed=True;self.phase='entry';self.executed_entry=[]
            self.entry_history.clear();self.entry_history.record(self.odometry,pose,frame.time_s,frame.sequence,True)
            self.entry_reference_plan=self.dock_plan
            self.local_wait_since=None
            self.status='v4_straight_entry_committed';return np.zeros(2)
        if self.phase=='entry':
            reference,_=self.entry_reference_plan.current(self.odometry)
            actual=np.array([self.odometry.source_pose(r['anchor'],r['pose']) for r in self.entry_history.records])
            travelled=float(np.linalg.norm(np.diff(actual[:,:2],axis=0),axis=1).sum()) if len(actual)>1 else 0.
            deviation=path_deviation(pose,reference[:,:2])
            self.visual_control_diagnostic=dict(travelled_m=travelled,reference_deviation_m=deviation,
                angular_source='current_image_center_only',normal_used=False)
            if deviation>self.v4['local_corridor_deviation_m']:
                self.accept_closest_clear=True
                return self._local_hold(frame,pose,'v4_local_reference_corridor_deviation')
            if travelled>=self.v4['maximum_local_entry_m']-self.v3['entry_position_tolerance_m']:
                self.accept_closest_clear=True
                return self._local_hold(frame,pose,'v4_local_entry_distance_limit')
            if not gap.get('valid') or not gap.get('associated_with_target'):
                return self._local_hold(frame,pose,'v4_wait_current_workarea_range')
            command=visual_command(live,gap,self.v4)
            self.executed_entry.append(pose.tolist())
            if not command.any():
                return self._local_hold(frame,pose,'v4_visual_center_or_range_hold')
            if not self._gate(pose,command):
                self.accept_closest_clear=True
                return self._local_hold(frame,pose,'v4_visual_motion_not_certified')
            self.local_wait_since=None
            self.status='v4_visual_centered_approach'
            return command
        return np.zeros(2)

    def _request_entry_recovery(self,reason):
        if self.phase=='entry' and self.entry_history.records:
            self.dock_plan=ObservedTracePlan.make(self.entry_history.records,
                self.dock_plan.target_sequence,self.dock_plan.target_time_s)
        return CircularNavigationPolicy._request_entry_recovery(self,reason)

    def _start_recovery_exit(self,pose,poses,staging):
        if not self.entry_history.records:
            return CircularNavigationPolicy._start_recovery_exit(self,pose,poses,staging)
        self.entry_history.record(self.odometry,pose,self.grid.time,self.native_frame.sequence,True)
        self.dock_plan=ObservedTracePlan.make(self.entry_history.records,
            self.dock_plan.target_sequence,self.dock_plan.target_time_s)
        actual,_=self.dock_plan.current(self.odometry)
        self.pending_category=self.category;self.recovery_exit=True;self.entry_replans+=1
        self.follower=PathFollower(actual[::-1],reverse=True)
        self.phase='exit';self.zero_since=None

    def _complete_exit(self):
        self.entry_history.clear();self.entry_reference_plan=None
        self.loop_windows.open('completed_retrace_handover')
        self.return_completed=dict(time_s=self.grid.time,pose=self.grid.current_pose.tolist(),
            trajectory_id=getattr(self.dock_plan,'identifier',None),selection=self.return_selection,
            actual_circle_extra_m=margin(self._refresh_circle(),self.grid.current_pose),
            actual_departure_prefix=departure_prefix(self._refresh_circle(),self.grid.current_pose,self.v3['earlier_return']))
        self.stage=2;self.phase='transit';self.pending_category=None;self.dock_plan=None;self.follower=None
        self.transit_path=None;self.transit_role=None;self.entry_committed=False;self.followup_goal_category=None
        self.confirmation.reset();self.executed_entry=[]
        if not self.recovery_exit:self.entry_replans=0
        self.last_moved_pose=None;self.last_moved_s=None;self.recovery_exit=False
        self.travel_history.clear();self.transit_connector=None;self.transit_brake_pending=False
        self.status='v4_exit_complete_next_target';self.semantic_last_submission=-math.inf
        self.staging_observe_since=None
        self.accept_closest_clear=False

    def _packet_goal_assessment(self,tracked):
        return dict(status=self.status,selected_by='v4_image_center_and_measured_workarea_gap',
            source_sequence=None if self.target.fix is None else self.target.fix['sequence'],
            arrival_protocol=self.v4['arrival_protocol'],assessment=self.arrival_result)

    def step_native(self,frame,applied_vw=(0.,0.)):
        packet=self.observe_and_decide(frame,applied_vw)
        poses,staging=self.dock_plan.current(self.odometry) if self.dock_plan is not None else (None,None)
        trace=dict(phase=self.phase,circle_radius_m=self.radius,semantic_panorama_bins=self.semantic_coverage.astype(int).tolist(),
            semantic_sources=self.semantic_records,semantic_views=len(self.atlas.views),transit_role=self.transit_role,
            transit_path=None if self.transit_path is None else self.transit_path.tolist(),
            staging_pose=None if staging is None else staging.tolist(),entry_committed=self.entry_committed,
            entry_path=None if poses is None or not self.entry_committed else poses.tolist(),
            entry_proposal=None,trajectory_id=None if self.dock_plan is None else self.dock_plan.identifier,
            exit_authorized=self.phase=='exit' and self.pending_category is not None,
            exit_remaining_m=0. if poses is None else float(np.linalg.norm(np.diff(poses[:,:2],axis=0),axis=1).sum()),
            pending_category=self.pending_category,return_selection=self.return_selection,return_completed=self.return_completed,
            pivot_reference=self.odometry.navigation_pivot_diagnostic.copy(),loop_scheduling=self.loop_windows.diagnostics())
        reference=None if self.entry_reference_plan is None else self.entry_reference_plan.current(self.odometry)[0].tolist()
        actual=[self.odometry.source_pose(r['anchor'],r['pose']).tolist() for r in self.entry_history.records]
        trace.update(entry_reference_path=reference,actual_entry_trace=actual,
            entry_reference_id=None if self.entry_reference_plan is None else self.entry_reference_plan.identifier)
        packet['v3']=trace # Historical recorder schema; no v3 docking execution.
        packet['v4']=dict(trace,revision=self.v4['revision'],arrival_protocol=self.v4['arrival_protocol'],
            live_target=self.live_target,range=self.range_result,arrival=self.arrival_result,
            target_track=self.target.diagnostics(),staging_candidates=self.staging_candidates_diagnostic,
            confirmation_since_s=self.confirmation.since,confirmation_sources=sorted(self.confirmation.sources),
            precise_docking_components_constructed=False,visual_control=getattr(self,'visual_control_diagnostic',None))
        packet['semantic_detector_enabled']=self.semantic_worker is not None
        self.checker.sync();packet['depth_v2']=self.checker.stats()
        return packet
