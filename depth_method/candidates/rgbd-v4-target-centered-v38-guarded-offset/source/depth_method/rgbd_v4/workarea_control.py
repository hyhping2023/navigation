"""Current work-area routing and entry control, without legacy view bridges.

Historical OperablePolicy remains available for the original version tests.
The v21 policy inherits this core directly; its observation/recovery lifecycle
is owned by UnifiedWorkareaPolicy, rather than the v18/v19/v20 override chain.
"""
import math
import numpy as np
from rgbdnav.planning import wrap
from rgbd_v3.trajectory import DockPlan,transit_command,path_clear
from rgbd_v3.transit_clearance import margin,path_deviation
from rgbd_v3.transit_following import speed_cap
from rgbd_v3.return_trace import TravelHistory
from .policy import TargetCenteredPolicy
from .operable_config import validate_operable
from .dual_map import DualRayMap
from .fusion import FusedPivotSLAM
from .approach import measured_gap,straight_entry
from .visual_control import ObservedTracePlan
from .staging_plan import resolve as resolve_staging


class WorkareaControl(TargetCenteredPolicy):
    def set_goal(self,category):
        if (self.op.get('next_goal_local_scan') and self.terminal and
                self.status=='arrived_rgbd_confirmed' and self.dock_plan is not None):
            # An unknown next target first reuses the certified executed return
            # to a wider view. Do not leave a close, partly occluded workarea
            # through the old clear-circle shortcut before looking locally.
            from rgbd_v3.policy import CircularNavigationPolicy
            return CircularNavigationPolicy.set_goal(self,category)
        return super().set_goal(category)

    def _planning_circle(self):
        # Route selection uses the rotation circle. Actual execution retains
        # the padded full-height body and every early-braking trajectory.
        return self._refresh_circle()

    def _route_deviation_limit(self):
        return .04

    def _transit_stop_replan(self,status):
        destination=None if self.transit_path is None else self.transit_path[-1]
        self.recovery.reject(status,self.grid.time,self.grid.current_pose,destination,self.transit_clearance_diagnostic.copy())
        self.rejection_events.append(dict(self.recovery.last));self.rejection_events=self.rejection_events[-16:]
        return super()._transit_stop_replan(status)

    def _select_dock(self,frame,pose):
        if self.op.get('committed_staging_goal') and self.committed_staging is not None:
            from .staging_plan import reconnect,release
            if self.view_reposition_required:
                release(self,'measured_entry_or_view_correction_required',frame.time_s)
            else:
                result=reconnect(self,frame,pose)
                if result:self.observation_waypoint=None
                # A temporarily disconnected route must not shift a valid goal.
                if result or self.committed_staging is not None:return result
        if self.op.get('endpoint_centered_staging') and self.edge.current() is not None:
            return self._select_endpoint_dock(frame,pose)
        center=self.target.center();edge=self.edge.current();circle=self._planning_circle()
        options=[]
        if edge is not None:
            n=edge['normal'];t=edge['tangent'];front=max(b['center'][0]+b['size'][0]/2 for b in self.config['robot']['collision_boxes_base'])
            projected=center[:2]+((edge['point']-center[:2])@n)*n
            for gap in (.24,.30,.40,.50):
                for lateral in self.op['staging_tangent_offsets_m']:
                    point=projected+n*(front+gap)+t*lateral
                    options.append((float(np.linalg.norm(point-pose[:2]))+.8*gap+2*abs(lateral),point,edge['yaw']))
        else:
            angle=math.atan2(pose[1]-center[1],pose[0]-center[0])
            for radius in (.75,.9,1.1):
                for offset in (0.,-.35,.35,-.7,.7):
                    point=center[:2]+radius*np.array([math.cos(angle+offset),math.sin(angle+offset)])
                    options.append((float(np.linalg.norm(point-pose[:2]))+.5*radius,point,math.atan2(center[1]-point[1],center[0]-point[0])))
        self.staging_candidates_diagnostic=[]
        ranked=[]
        for cost,point,yaw in options:
            predicted=self.target.live(np.r_[point,yaw],frame.time_s)
            cost+=4*min(1.,abs(predicted.get('center_error',1.)))
            ranked.append((cost,point,yaw))
        for cost,point,yaw in sorted(ranked,key=lambda o:o[0]):
            if self.recovery.blocked(point,frame.time_s) or not circle.clear(point):continue
            if self.view_reposition_required and np.linalg.norm(point-pose[:2])<.12:continue
            path=circle.plan(pose,point)
            self.staging_candidates_diagnostic.append(dict(point=point.tolist(),yaw=float(yaw),clear_path=path is not None))
            if path is not None:
                self.transit_path=path;self.transit_role='target';self.staging_heading=float(yaw)
                self.staging_region=dict(center=point.tolist(),yaw=float(yaw),edge_referenced=edge is not None)
                return True
        return False

    def _select_endpoint_dock(self,frame,pose):
        from .endpoint_staging import centered_lateral
        target=self.target.latest_center();edge=self.edge.current();circle=self._planning_circle()
        n,t=edge['normal'],edge['tangent'];yaw=edge['yaw']
        front=max(b['center'][0]+b['size'][0]/2 for b in self.config['robot']['collision_boxes_base'])
        projected=target[:2]+((edge['point']-target[:2])@n)*n
        goal0=projected+n*(front+self.v4['desired_gap_m'])
        ideal=centered_lateral(target,goal0,yaw,t,self.target.rgb_from_base)
        candidates=[];self.staging_candidates_diagnostic=[]
        gaps=tuple(gap for gap in (.40,.45,.50) if gap>=self.staging_gap_floor-1e-8)
        from .staging_plan import predicted_extent,commit
        for gap in gaps:
            for offset in (0.,-.02,.02,-.04,.04):
                lateral=ideal+offset
                if abs(lateral)>.3:continue
                end=goal0+t*lateral;point=end+n*(gap-self.v4['desired_gap_m'])
                predicted=self.target.live(np.r_[end,yaw],frame.time_s)
                error=abs(predicted.get('center_error',math.inf))
                if error>self.v4['horizontal_center_tolerance']:continue
                cost=20*error+.3*float(np.linalg.norm(point-pose[:2]))+.8*gap
                view=(predicted_extent(self.target,point,yaw,self.op['staging_view_border_fraction'])
                    if self.op.get('joint_staging_view') else dict(available=False,penalty=0.))
                candidates.append((cost,point,end,error,gap,view))
        def rank(candidate):
            view=candidate[-1]
            return (int(view.get('available',False) and not view.get('fits',False)),view['penalty'],candidate[0])
        geometry_blocked=bool(candidates)
        for cost,point,end,error,gap,view in sorted(candidates,key=rank):
            if self.recovery.blocked(point,frame.time_s):
                geometry_blocked=False
                continue
            if not circle.clear(point):continue
            path=circle.plan(pose,point)
            self.staging_candidates_diagnostic.append(dict(point=point.tolist(),yaw=float(yaw),clear_path=path is not None,
                predicted_entry_endpoint=np.r_[end,yaw].tolist(),predicted_final_center_error=error,view_prediction=view))
            if path is not None:
                self.transit_path=path;self.transit_role='target';self.staging_heading=float(yaw)
                self.staging_region=dict(center=point.tolist(),yaw=float(yaw),edge_referenced=True,
                    predicted_entry_endpoint=np.r_[end,yaw].tolist(),predicted_final_center_error=error)
                if self.op.get('committed_staging_goal'):
                    self.staging_region=commit(self,frame,pose,point,end,yaw,view)
                    self.staging_region['predicted_final_center_error']=error
                    self.staging_gap_floor=max(self.staging_gap_floor,gap)
                    self.observation_waypoint=None
                return True
        if (self.category=='fridge' and self.stage==2 and geometry_blocked and self.grid.motion_ready()
                and self._mapped_edge_ready() and self.local_edge.ready(frame.time_s)):
            return self._select_offset_staging(frame,pose,circle,goal0,ideal,n,t,yaw,gaps,len(candidates))
        return False

    def _select_offset_staging(self,frame,pose,routes,goal,ideal,normal,tangent,yaw,gaps,centered_count):
        from .staging_plan import commit,predicted_extent
        target=self.target.latest_center()
        tolerance=self.op['target_endpoint_tolerance_m']
        sample=self.grid.resolution/10
        for distance in np.arange(sample,.3+sample/2,sample):
            options=[]
            for offset in (-distance,distance):
                lateral=ideal+offset
                if abs(lateral)>.3:continue
                end=goal+tangent*lateral
                for gap in gaps:
                    point=end+normal*(gap-self.v4['desired_gap_m'])
                    options.append((point,end,gap,lateral))
            for point,end,gap,lateral in sorted(options,key=lambda item:np.linalg.norm(item[0]-pose[:2])):
                if not routes.clear(point,tolerance):continue
                path=routes.plan(pose,point)
                if path is None:continue
                view=predicted_extent(self.target,point,yaw,self.op['staging_view_border_fraction'])
                self.staging_region=commit(self,frame,pose,point,end,yaw,view,
                    offset_approach=dict(lateral_offset_m=float(lateral-ideal),
                        unavailable_centered_candidates=centered_count,gap_parameter_m=gap))
                self.transit_path=path;self.transit_role='target';self.staging_heading=float(yaw)
                self.observation_waypoint=None
                return True
        return False

    def _next_goal_observation(self,frame,pose):
        if self.handover_scan is not None:
            if self._target_available(frame.time_s):
                self.handover_scan=None
            else:
                recent=self.bearing_guide.recent(frame.time_s,self.category,self.epoch,self.odometry)
                bearing=(len(recent)>=self.v3['bearing_minimum_observations'] and
                    self._select_bearing_observation(frame,pose))
                if bearing:self.handover_scan=None
                else:
                    command=self.handover_scan.command(pose,frame.time_s,self.category,self.atlas,
                        self.odometry,self.config['development']['travel_angular_speed_rad_s'])
                    if self.handover_scan.completed:
                        self.handover_scan=None;self.status='v4_next_goal_scan_complete';return np.zeros(2)
                    if self._waiting_for_pivot_reference(command):return np.zeros(2)
                    self.status='v4_next_goal_local_scan'
                    return command if self._gate(pose,command) else np.zeros(2)
        return None

    def _travel(self,frame,pose,stopped):
        self.travel_history.record(self.odometry,pose,frame.time_s,frame.sequence)
        circle=self._refresh_circle()
        if not circle.clear(pose):return self._transit_stop_replan('v4_current_circle_observation_required')
        scan=self._next_goal_observation(frame,pose)
        if scan is not None:return scan
        if self.transit_brake_pending:
            if not stopped:self.status='v4_brake_before_replan';return np.zeros(2)
            self.transit_brake_pending=False
        mapped_mode=self.op.get('edge_reference_is_map_anchored',False)
        if mapped_mode and self.staging_orientation is not None:
            return self._orient_staging(frame,pose,stopped)
        available=self._target_available(frame.time_s)
        if available:
            target=self.target.center();self.grid.request_focus([pose[:2],target[:2]])
            live=self.target.live(pose,frame.time_s);self.live_target=live
            edge=self.edge.current();ed=self.edge_diagnostic
            delta=np.linalg.norm(target[:2]-pose[:2])
            near=delta<.95 and live.get('valid')
            facing=bool(ed.get('valid') and ed.get('confirmations',0)>=self.op['edge_confirmation_frames'] and abs(ed['yaw_error_rad'])<=self.op['staging_yaw_rad'])
            if not mapped_mode and near and facing and not self.view_reposition_required:
                if not stopped:self.status='v4_stop_at_facing_staging';return np.zeros(2)
                self.stage=3;self.phase='entry_turn';self.transit_path=None;self.transit_role=None
                self.center_started=frame.time_s;self.status='v4_front_edge_handover';return np.zeros(2)
            if self.transit_role!='target':self.transit_path=None
            if not mapped_mode and near and ed.get('valid') and self.transit_path is None and not self.view_reposition_required:
                command=np.array([0.,np.clip(1.5*ed['yaw_error_rad'],-.2,.2)])
                if not stopped and abs(self.current_applied[0])>.005:return np.zeros(2)
                if self._waiting_for_pivot_reference(command):return np.zeros(2)
                if self._gate(pose,command):self.status='v4_stage2_face_workarea_edge';return command
        elif self.transit_role=='target':self.transit_path=None;self.transit_role=None
        if self.transit_path is None:
            if frame.time_s-self.last_plan_attempt<.4:return np.zeros(2)
            self.last_plan_attempt=frame.time_s
            planned=self._select_dock(frame,pose) if available else (self._select_bearing_observation(frame,pose) or self._select_exploration(frame,pose))
            if not planned:
                return self._transit_stop_replan('v4_no_reachable_facing_region')
        maximum=self.v3['transit_speed_m_s'] if available else self.v3['exploration_speed_m_s']
        extra=margin(circle,pose)
        tolerance=self.op.get('target_endpoint_tolerance_m',.04) if self.transit_role=='target' else .04
        command,done=self._transit_command(pose,self.transit_path,speed_cap(extra,maximum,self.v3['clearance_following']),endpoint_tolerance=tolerance,lookahead=.2)
        if done:
            if not stopped:return np.zeros(2)
            role=self.transit_role;self.transit_path=None;self.transit_role=None
            self.view_reposition_required=False;self.atlas.visited(pose)
            if mapped_mode and role=='target':
                self.staging_orientation=dict(started_s=frame.time_s,observe_since_s=None)
                self.status='v4_facing_region_position_reached';return np.zeros(2)
            if role=='target' and self.edge_diagnostic.get('valid') and abs(self.edge_diagnostic['yaw_error_rad'])<=self.op['staging_yaw_rad']:
                self.stage=3;self.phase='entry_turn';self.center_started=frame.time_s
            self.status='v4_facing_region_reached';return np.zeros(2)
        # Observe before a remembered target remains behind the camera while
        # following another long segment. The region itself is retained.
        if not mapped_mode and available and frame.time_s-self.target.fix['time_s']>3. and abs(self.live_target.get('bearing_rad',0))>.65:
            return self._transit_stop_replan('v4_restore_target_view_before_advance')
        if path_deviation(pose,self.transit_path)>self._route_deviation_limit():
            if self.op.get('soft_route_reconnect'):
                self.transit_path=None;self.transit_role=None;self.transit_brake_pending=True
                self.status='v4_reconnect_route_from_current_pose';return np.zeros(2)
            return self._transit_stop_replan('v4_outside_current_route_corridor')
        if (self.op.get('pivot_translation_handover_guard') and abs(command[0])>0 and
                self.odometry.stationary_rotation and not self.odometry.translation_handover_ready(frame)):
            # Observation quality is not an obstacle: retain the destination,
            # do not blacklist it, and use the existing bounded reobserve path.
            self.recovery.reject('translation_localization_observation_required',frame.time_s,pose,None,
                self.odometry.translation_handover_diagnostic.copy())
            self.status='v4_observe_before_translation';return np.zeros(2)
        if self._waiting_for_pivot_reference(command):return np.zeros(2)
        if not self._gate(pose,command):return self._transit_stop_replan('v4_current_motion_rejected')
        self.status='v4_facing_target_transit' if available else 'v4_semantic_exploration_transit'
        return command

    def _align(self,frame,pose,stopped):
        if self.phase in ('exit','recovery_brake'):return super()._align(frame,pose,stopped)
        if self.phase=='entry':self.entry_history.record(self.odometry,pose,frame.time_s,frame.sequence)
        live=self.target.live(pose,frame.time_s);self.live_target=live
        local=getattr(self.target,'local_reference',None)
        mapped_local=bool(self.op.get('mapped_local_entry_reference') and local is not None and
            0<=frame.time_s-local['started_s']<=self.op['local_entry_reference_max_s'] and
            live.get('pixel') is not None and
            0<=live['pixel'][0]<self.config['development']['rgb']['width'] and
            0<=live['pixel'][1]<self.config['development']['rgb']['height'])
        if mapped_local:
            live=dict(live,valid=True,control_source='map_bound_local_reference_with_current_pose',
                semantic_time_restamped=False,local_reference=local.copy())
            self.live_target=live
        edge=self.edge_diagnostic;gap=measured_gap(frame,self.adapter,self.config,live);self.range_result=gap
        identity=bool(self.target.region is not None and live.get('valid'))
        if mapped_local:identity=bool(identity and gap.get('valid') and gap.get('associated_with_target'))
        fresh=bool((edge.get('valid') or self._mapped_edge_ready()) and gap.get('valid') and gap.get('associated_with_target'))
        yaw=abs(edge.get('yaw_error_rad',math.inf))
        centered=bool(identity and abs(live.get('center_error',math.inf))<=self.v4['horizontal_center_tolerance'])
        offset_approach=bool(self.committed_staging and self.committed_staging.get('offset_approach'))
        centering_ok=centered or offset_approach
        near=fresh and self.v4['minimum_gap_m']<=gap['front_gap_m']<=self.v4['maximum_gap_m']
        aligned=fresh and yaw<=self.op['arrival_yaw_rad']
        self.arrival_result=dict(eligible=bool(identity and centering_ok and near and aligned),identity_current=identity,
            centered=centered,near=near,surface_normal_checked=True,edge_aligned=aligned,
            yaw_error_rad=None if not math.isfinite(yaw) else yaw,exact_lateral_pose_checked=False,
            arm_workspace_verified=False)
        if offset_approach:self.arrival_result['offset_approach']=True
        close_enough=gap.get('front_gap_m',math.inf)<=self.v4['desired_gap_m']+.025 or self.accept_closest_clear
        if self.op.get('explicit_arrival_brake') and self.arrival_result['eligible'] and close_enough and not stopped:
            self.local_confirmation_since=None;self.local_confirmation_sources.clear()
            self.status='v4_brake_at_operation_window';return np.zeros(2)
        if stopped and self.arrival_result['eligible'] and close_enough:
            if self.local_confirmation_since is None:self.local_confirmation_since=frame.time_s
            self.local_confirmation_sources.add(frame.sequence)
            if frame.time_s-self.local_confirmation_since>=self.v4['confirmation_s']-1e-8 and len(self.local_confirmation_sources)>=2:
                if not self.entry_history.records:self.entry_history.record(self.odometry,pose,frame.time_s,frame.sequence,True)
                self.dock_plan=ObservedTracePlan.make(self.entry_history.records,self.target.fix['sequence'],self.target.fix['time_s'])
                self.terminal=True;self.phase='docked'
                self.status='fridge_offset_approach_stopped' if offset_approach else 'arrived_rgbd_confirmed'
                self.confirmation.since=self.local_confirmation_since;self.confirmation.sources=self.local_confirmation_sources.copy()
            else:self.status='v4_front_aligned_stopped_confirmation'
            return np.zeros(2)
        self.local_confirmation_since=None;self.local_confirmation_sources.clear()
        if not identity or not fresh:
            return self._local_hold(frame,pose,'v4_wait_local_edge_and_range')
        if self.phase=='entry_turn':
            self.travel_history.record(self.odometry,pose,frame.time_s,frame.sequence)
            if yaw>self.op['entry_yaw_rad']:
                command=np.array([0.,np.clip(1.5*edge['yaw_error_rad'],-.15,.15)])
                if self._waiting_for_pivot_reference(command):return np.zeros(2)
                self.status='v4_small_front_edge_alignment'
                return command if self._gate(pose,command) else self._local_hold(frame,pose,'v4_edge_turn_rejected')
            if not centering_ok:
                self.view_reposition_required=True;self.stage=2;self.phase='transit';self.transit_path=None;self.transit_role=None
                self.status='v4_reselect_lateral_staging_without_relocking';return np.zeros(2)
            if not stopped:return np.zeros(2)
            length=max(0.,gap['front_gap_m']-self.v4['desired_gap_m'])
            if length>self.v4['maximum_local_entry_m']:
                self.view_reposition_required=True;self.stage=2;self.phase='transit';self.transit_path=None;self.transit_role=None
                self.status='v4_continue_facing_transit';return np.zeros(2)
            if self.op.get('endpoint_centered_staging') and not offset_approach:
                endpoint=pose+np.array([length*math.cos(pose[2]),length*math.sin(pose[2]),0.])
                projected=self.target.live(endpoint,frame.time_s)
                if abs(projected.get('center_error',math.inf))>self.v4['horizontal_center_tolerance']:
                    if self.op.get('pre_entry_joint_heading'):
                        from .entry_heading import shared_entry_heading
                        proposal=shared_entry_heading(self.target,pose,length,frame.time_s,
                            self.edge.current()['yaw'],self.op['entry_yaw_rad'],
                            self.v4['horizontal_center_tolerance'])
                        if proposal is not None and abs(proposal['rotation_rad'])>1e-5:
                            command=np.array([0.,np.clip(1.5*proposal['rotation_rad'],-.15,.15)])
                            if self._waiting_for_pivot_reference(command):return np.zeros(2)
                            self.visual_control_diagnostic=dict(angular_source='joint_front_and_final_view',
                                normal_used=True,proposal=proposal)
                            self.status='v4_pre_entry_joint_heading'
                            return command if self._gate(pose,command) else self._local_hold(frame,pose,'v4_pre_entry_heading_rejected')
                    self.view_reposition_required=True;self.stage=2;self.phase='transit';self.transit_path=None;self.transit_role=None
                    self.status='v4_correct_final_view_before_entry';return np.zeros(2)
            path=straight_entry(self.checker,pose,length,self.v4['maximum_local_entry_m'],self.v3['entry_tracking_margin_m'])
            if path is None:
                self.accept_closest_clear=True
                return self._local_hold(frame,pose,'v4_local_entry_not_clear')
            self.travel_history.freeze(self.odometry,pose,frame.time_s,frame.sequence)
            self.dock_plan=DockPlan.make(self.odometry.anchor_id,pose,pose,path,self.target.fix['sequence'],self.target.fix['time_s'])
            self.entry_reference_plan=self.dock_plan;self.entry_history.clear();self.entry_history.record(self.odometry,pose,frame.time_s,frame.sequence,True)
            self.entry_committed=True;self.phase='entry';self.local_wait_since=None
            self.status='v4_front_aligned_entry_committed';return np.zeros(2)
        if self.phase=='entry':
            if yaw>self.op['arrival_yaw_rad']:
                return self._local_hold(frame,pose,'v4_front_heading_outside_entry_window')
            if (not offset_approach and self.op.get('explicit_arrival_brake')
                    and abs(live.get('center_error',0))>self.v4['horizontal_center_tolerance']):
                # A tiny translation cannot repair a lateral image error.
                # Stop first; rotate only if BOTH original task windows can be
                # satisfied, under the unchanged actual rectangle/brake gate.
                delta=float(np.clip(live.get('centering_yaw_error_rad',0.),
                    edge['yaw_error_rad']-self.op['arrival_yaw_rad']+.01,
                    edge['yaw_error_rad']+self.op['arrival_yaw_rad']-.01))
                predicted=self.target.live(pose+np.array([0.,0.,delta]),frame.time_s)
                if abs(predicted.get('center_error',math.inf))<=self.v4['horizontal_center_tolerance']:
                    if abs(self.current_applied[0])>.005:self.status='v4_stop_before_window_adjustment';return np.zeros(2)
                    correction=np.array([0.,np.clip(1.5*delta,-.08,.08)])
                    if self._waiting_for_pivot_reference(correction):return np.zeros(2)
                    if self._gate(pose,correction):
                        self.visual_control_diagnostic=dict(angular_source='shared_image_and_front_window',
                            predicted_center_error=predicted['center_error'],yaw_increment_rad=delta,
                            predicted_front_error_rad=float(edge['yaw_error_rad']-delta),normal_used=True)
                        self.status='v4_local_window_pose_adjustment';return correction
                return self._local_hold(frame,pose,'v4_no_shared_center_and_front_window')
            distance=gap['front_gap_m'];v=min(.03,max(0.,.6*(distance-self.v4['desired_gap_m'])))
            w=0. if yaw<math.radians(1) else np.clip(1.5*edge['yaw_error_rad'],-.08,.08)
            if self.op.get('entry_heading_is_committed'):w=0.
            command=np.array([v,w]);self.visual_control_diagnostic=dict(angular_source='associated_front_edge',normal_used=True)
            if self.op.get('explicit_arrival_brake'):
                self.visual_control_diagnostic['angular_source']='committed_straight_heading'
            if not offset_approach and abs(live.get('center_error',0))>.08:
                return self._local_hold(frame,pose,'v4_target_left_operation_window')
            travelled=sum(np.linalg.norm(np.asarray(b['pose'])[:2]-a['pose'][:2]) for a,b in zip(self.entry_history.records,self.entry_history.records[1:]))
            if travelled>=self.v4['maximum_local_entry_m']:
                self.accept_closest_clear=True;return self._local_hold(frame,pose,'v4_actual_entry_length_limit')
            if command.any() and self._gate(pose,command):
                self.local_wait_since=None;self.status='v4_front_edge_approach';return command
            self.accept_closest_clear=True;return self._local_hold(frame,pose,'v4_front_edge_motion_rejected')
        return np.zeros(2)
