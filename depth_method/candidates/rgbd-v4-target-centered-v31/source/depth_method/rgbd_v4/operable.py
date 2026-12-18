"""Stable task regions, front-edge staging, live maps and bounded recovery."""
import math
import numpy as np
from rgbdnav.planning import wrap
from rgbd_v3.checker import RetraceChecker
from rgbd_v3.geometry import CircleMap
from rgbd_v3.motion import circle_lease_safe
from rgbd_v3.trajectory import DockPlan,transit_command,path_clear
from rgbd_v3.transit_clearance import margin,path_deviation
from rgbd_v3.transit_following import speed_cap
from rgbd_v3.return_trace import TravelHistory
from .policy import TargetCenteredPolicy
from .operable_config import REVISION,validate_operable
from .task_region import RegionTrack
from .edge_reference import EdgeReference
from .dual_map import DualRayMap
from .fusion import FusedPivotSLAM
from .recovery import Recovery
from .approach import measured_gap,straight_entry
from .visual_control import ObservedTracePlan
from .staging_plan import resolve as resolve_staging

class OperablePolicy(TargetCenteredPolicy):
    def __init__(self,config,category,detector=None,peek_side=0):
        self.op=validate_operable(config)
        config['sensors'].update(imu=True,wheel_odometry_for_localization=True)
        config['development']['wheel_localization']=True
        super().__init__(config,category,detector,peek_side)
        self.odometry=FusedPivotSLAM(config,self.adapter)
        self.grid=DualRayMap(config,self.odometry);self.checker=RetraceChecker(self.grid,self.settings['depth_v2'])
        self.target=RegionTrack(config,category,self.adapter,self.odometry)
        self.edge=EdgeReference(config,self.adapter,self.odometry)
        self.recovery=Recovery(self.op);self.reobserve=None;self.staging_heading=None
        self.edge_diagnostic={};self.rejection_events=[];self.staging_region=None
        self.last_edge_update=-math.inf;self.local_confirmation_since=None;self.local_confirmation_sources=set()
        self.staging_orientation=None
        self.staging_gap_floor=self.op.get('staging_gap_floor_m',.24)
        self.clipped_view_observation=None;self.view_correction=None;self.view_correction_origin=None
        self.handover_scan=None
        self.completed_view_bridge=None;self.completed_view_bridge_receipt=None
        self.committed_staging=None;self.observation_waypoint=None
        self.staging_plan_events=[];self.staging_plan_generation=0

    def reset_goal_observation(self,category):
        super().reset_goal_observation(category)
        self.target=RegionTrack(self.config,category,self.adapter,self.odometry)
        self.edge=EdgeReference(self.config,self.adapter,self.odometry)
        self.recovery.reset();self.reobserve=None;self.staging_heading=None;self.staging_region=None
        self.local_confirmation_since=None;self.local_confirmation_sources=set();self.last_edge_update=-math.inf
        self.staging_orientation=None
        self.staging_gap_floor=self.op.get('staging_gap_floor_m',.24)
        self.clipped_view_observation=None;self.view_correction=None;self.view_correction_origin=None
        self.handover_scan=None
        self.completed_view_bridge=None;self.completed_view_bridge_receipt=None
        self.committed_staging=None;self.observation_waypoint=None
        self.staging_plan_events=[];self.staging_plan_generation=0
        if self.op.get('next_goal_local_scan'):
            from .goal_scan import NextGoalScan
            self.handover_scan=NextGoalScan(self.op['next_goal_scan_max_s'])

    def set_goal(self,category):
        if (self.op.get('next_goal_local_scan') and self.terminal and
                self.status=='arrived_rgbd_confirmed' and self.dock_plan is not None):
            # An unknown next target first reuses the certified executed return
            # to a wider view. Do not leave a close, partly occluded workarea
            # through the old clear-circle shortcut before looking locally.
            from rgbd_v3.policy import CircularNavigationPolicy
            return CircularNavigationPolicy.set_goal(self,category)
        return super().set_goal(category)

    def update_semantics(self,frame,pose):
        if self.op.get('stable_view_measurement_updates'):
            state=self.staging_orientation
            self.target.view_refresh_allowed_since_s=(None if state is None or
                np.max(abs(self.current_applied))>.005 else state.get('observe_since_s'))
        super().update_semantics(frame,pose)
        association=self.target.association_diagnostics
        if self.op.get('clipped_staging_view_reposition') and association.get('reason')=='horizontal_crop_preserves_identity_center':
            self.clipped_view_observation=dict(association,time_s=self.target.identity_seen_s)
        if self.target.fix is not None and frame.time_s-self.last_edge_update>=.3-1e-8:
            self.last_edge_update=frame.time_s
            self.edge.update(frame,pose,self.target.center())
        self.edge_diagnostic=self.edge.diagnostics(pose,frame.time_s)
        self.edge_diagnostic['map_reference_valid']=self._mapped_edge_ready()

    def _mapped_edge_ready(self):
        edge=self.edge.current()
        return bool(self.op.get('edge_reference_is_map_anchored') and edge is not None and
            edge.get('confirmations',0)>=self.op['edge_confirmation_frames'])

    def _orient_staging(self,frame,pose,stopped):
        state=self.staging_orientation;edge=self.edge.current()
        if edge is None:
            target=self.target.center();yaw=math.atan2(target[1]-pose[1],target[0]-pose[0])
        else:yaw=edge['yaw']
        state.update(target_yaw_rad=float(yaw),time_s=frame.time_s)
        error=wrap(yaw-pose[2])
        if abs(error)>self.op['staging_yaw_rad']:
            state['observe_since_s']=None
            if abs(self.current_applied[0])>.005:self.status='v4_staging_brake_before_orientation';return np.zeros(2)
            command=np.array([0.,np.clip(1.5*error,-.2,.2)])
            if self._waiting_for_pivot_reference(command):return np.zeros(2)
            self.status='v4_orient_at_reached_staging'
            if self._gate(pose,command):return command
            self.staging_orientation=None
            return self._transit_stop_replan('v4_staging_orientation_motion_rejected')
        if not stopped:self.status='v4_staging_orientation_settle';return np.zeros(2)
        if state['observe_since_s'] is None:state['observe_since_s']=frame.time_s
        live=self.target.live(pose,frame.time_s);self.live_target=live
        if self.completed_view_bridge is not None:
            command=self._completed_view_handover(frame,pose,stopped,live,state)
            if command is not None:return command
        identity_s=self.target.identity_seen_s
        fresh_center=(not self.op.get('require_fresh_horizontal_center') or bool(self.target.fix and
            self.target.fix.get('horizontal_complete') and self.target.fix['time_s']>=state['observe_since_s']))
        if (live.get('valid') and identity_s is not None and identity_s>=state['observe_since_s'] and self._mapped_edge_ready() and fresh_center):
            if self.view_correction is not None:
                # A new complete aim measurement is available; recompute the
                # analytic endpoint before entering, with the region untouched.
                if self.op.get('completed_view_depth_bridge'):
                    from .completed_view_bridge import CompletedViewBridge
                    self.completed_view_bridge=CompletedViewBridge(self.op,self.v4,pose,
                        frame.time_s,frame.rgb.shape,self.target.fix,stopped,state['observe_since_s'])
                    self.completed_view_bridge_receipt=None
                    self.target.begin_local_reference(frame.time_s)
                if self.op.get('committed_staging_goal') and self.committed_staging is not None:
                    from .staging_plan import resolve,release
                    committed=resolve(self)
                    projected=self.target.live(np.asarray(committed['predicted_entry_endpoint']),frame.time_s)
                    if abs(projected.get('center_error',math.inf))>self.v4['horizontal_center_tolerance']:
                        release(self,'complete_observation_changes_entry_window',frame.time_s)
                self.observation_waypoint=None
                self.view_correction=None;self.clipped_view_observation=None;self.view_correction_origin=None
                self.staging_orientation=None;self.transit_path=None;self.transit_role=None
                self.view_reposition_required=False;self.status='v4_reselect_staging_from_complete_view'
                return np.zeros(2)
            if self.op.get('mapped_local_entry_reference'):self.target.begin_local_reference(frame.time_s)
            self.staging_orientation=None;self.stage=3;self.phase='entry_turn'
            self.center_started=frame.time_s;self.status='v4_staging_fresh_identity_handover';return np.zeros(2)
        if frame.time_s-state['observe_since_s']>=self.op['staging_observe_s']:
            if self.op.get('clipped_staging_view_reposition') and self._select_clipped_view(frame,pose,live,state):
                return np.zeros(2)
            if self.op.get('require_fresh_horizontal_center') and self.staging_gap_floor<.5-1e-8:
                if self.op.get('preserve_pending_view_goal') and self.view_correction is not None:
                    if self._widen_pending_view(frame,pose):
                        self.status='v4_widen_pending_view';return np.zeros(2)
                    self.staging_orientation=None
                    return self._transit_stop_replan('v4_pending_view_widening_unavailable')
                self.staging_gap_floor=min(.5,self.staging_gap_floor+.05)
                self.staging_orientation=None;self.transit_path=None;self.transit_role=None
                self.view_reposition_required=True;self.status='v4_widen_staging_view';return np.zeros(2)
            self.staging_orientation=None;self.view_reposition_required=True
            return self._transit_stop_replan('v4_staging_observation_unavailable')
        self.status='v4_observe_at_aligned_staging';return np.zeros(2)

    def _release_completed_view_bridge(self,reason,stamp):
        if self.completed_view_bridge is not None:
            self.completed_view_bridge_receipt=self.completed_view_bridge.diagnostics()
            self.completed_view_bridge_receipt.update(released_reason=reason,released_s=float(stamp))
        self.completed_view_bridge=None;self.target.end_local_reference()

    def _completed_view_handover(self,frame,pose,stopped,live,state):
        bridge=self.completed_view_bridge
        if not bridge.in_scope(frame.time_s,pose,self.target.fix):
            self._release_completed_view_bridge('bounded_reference_expired',frame.time_s);return None
        gap=measured_gap(frame,self.adapter,self.config,live)
        self.range_result=gap
        if bridge.observe(frame,pose,self.target.fix,live,gap,stopped,self._mapped_edge_ready()):
            self.completed_view_bridge_receipt=bridge.diagnostics()
            self.completed_view_bridge_receipt['handover_s']=float(frame.time_s)
            self.completed_view_bridge=None
            # Start the original entry budget at the actual geometric handover;
            # the original complete semantic source time remains unchanged.
            self.target.end_local_reference();self.target.begin_local_reference(frame.time_s)
            self.live_target=dict(live,valid=True,control_source='bounded_complete_view_and_current_depth',
                semantic_time_restamped=False)
            self.staging_orientation=None;self.stage=3;self.phase='entry_turn'
            self.center_started=frame.time_s;self.status='v4_completed_view_depth_handover';return np.zeros(2)
        if frame.time_s-state['observe_since_s']<self.op['staging_observe_s']:
            self.status='v4_completed_view_depth_wait';return np.zeros(2)
        self._release_completed_view_bridge('current_depth_support_unavailable',frame.time_s)
        return None

    def _select_clipped_view(self,frame,pose,live,state):
        observation=self.clipped_view_observation;edge=self.edge.current()
        if (observation is None or edge is None or observation['time_s'] is None or
                observation['time_s']<state['observe_since_s'] or
                not 0<=frame.time_s-observation['time_s']<=self.v4['identity_source_age_s'] or
                self.recovery.attempts>=self.op['maximum_recoveries']):return False
        from .clipped_view import lateral_view_shift
        proposed=lateral_view_shift(observation,live,pose,edge['tangent'],
            self.target.rgb_from_base,self.adapter.kr,self.config['development']['rgb']['width'],
            self.op['clipped_view_lateral_limit_m'])
        if proposed is None:return False
        point=np.asarray(pose)[:2]+edge['tangent']*proposed['tangent_shift_m']
        origin=np.asarray(pose)[:2] if self.view_correction_origin is None else self.view_correction_origin
        new_floor=self.staging_gap_floor
        if self.op.get('combined_clipped_view_move') and 'normal' in edge:
            normal=np.asarray(edge['normal'],float)
            if normal.shape!=(2,) or not np.isfinite(normal).all() or abs(np.linalg.norm(normal)-1.)>1e-5:return False
            new_floor=.5
            outward=normal*(new_floor-self.staging_gap_floor)
            point=point+outward;origin=origin+outward
            proposed=dict(proposed,outward_expansion_m=float(np.linalg.norm(outward)),combined_view_move=True)
        if np.linalg.norm(point-origin)>self.op['clipped_view_lateral_limit_m']+1e-8:return False
        circle=self._planning_circle()
        if not circle.clear(point):return False
        path=circle.plan(pose,point)
        if path is None:return False
        self.staging_gap_floor=new_floor
        self.view_correction_origin=origin.copy();self.view_correction=dict(proposed,
            source_sequence=observation['sequence'],source_time_s=observation['time_s'],
            started_s=frame.time_s,point=point.tolist())
        self.recovery.attempts+=1
        self.recovery.last=dict(action='bounded_lateral_view_observation',attempt=self.recovery.attempts,
            started_s=frame.time_s,diagnostic=self.view_correction.copy())
        self.staging_orientation=None;self.transit_path=path;self.transit_role='target'
        self.staging_region=dict(center=point.tolist(),yaw=float(edge['yaw']),edge_referenced=True,
            purpose='complete_same_instance_view',view_correction=self.view_correction.copy())
        self.observation_waypoint=dict(self.staging_region)
        self.view_reposition_required=False;self.status='v4_lateral_staging_observation_selected'
        return True

    def _plan_pending_view(self,frame,pose,point=None):
        """Reconnect to the observation goal, without deriving a new target centre."""
        if self.view_correction is None:return False
        edge=self.edge.current()
        if edge is None:return False
        destination=np.asarray(self.view_correction['point'] if point is None else point,dtype=float)
        if destination.shape!=(2,) or not np.all(np.isfinite(destination)):return False
        circle=self._planning_circle()
        if not circle.clear(destination):return False
        path=circle.plan(pose,destination)
        if path is None:return False
        self.transit_path=path;self.transit_role='target'
        self.staging_region=dict(center=destination.tolist(),yaw=float(edge['yaw']),
            edge_referenced=True,purpose='complete_same_instance_view',
            view_correction=self.view_correction.copy())
        self.observation_waypoint=dict(self.staging_region)
        return True

    def _widen_pending_view(self,frame,pose):
        """Add outward stand-off while preserving the observed lateral displacement."""
        if self.view_correction is None or self.staging_gap_floor>=.5-1e-8:return False
        edge=self.edge.current()
        if edge is None:return False
        normal=np.asarray(edge['normal'],dtype=float)
        if normal.shape!=(2,) or not np.all(np.isfinite(normal)) or abs(np.linalg.norm(normal)-1.)>1e-5:return False
        floor=min(.5,self.staging_gap_floor+.05)
        outward=normal*(floor-self.staging_gap_floor)
        point=np.asarray(self.view_correction['point'])+outward
        if not self._plan_pending_view(frame,pose,point):return False
        # This is an observation waypoint update, not a fresh semantic source.
        self.view_correction=dict(self.view_correction,point=point.tolist(),
            outward_expansion_m=self.view_correction.get('outward_expansion_m',0.)+float(np.linalg.norm(outward)))
        self.view_correction_origin=np.asarray(self.view_correction_origin)+outward
        self.staging_gap_floor=floor
        self.staging_region['view_correction']=self.view_correction.copy()
        self.observation_waypoint=dict(self.staging_region)
        self.staging_orientation=None;self.view_reposition_required=False
        return True

    def _planning_circle(self):
        # Actual body margin and inter-sample coverage stay in circle_lease_safe.
        # The extra 15 mm tracking preference no longer forms a second hard gate.
        return self._refresh_circle()

    def _reserved_lease(self,pose,applied,command):
        circle=self._refresh_circle()
        passed=bool(circle_lease_safe(self.checker,circle,pose,applied,command))
        self.transit_clearance_diagnostic=dict(passed=passed,reason='physical_circle_lease_and_all_brakes' if passed else 'physical_circle_lease_rejected',
            additional_tracking_reserve_is_preference=True,margin_m=margin(circle,pose),
            native_body_reason=self.checker.last_reason,blocking_volume=self.checker.diagnostic())
        return passed

    def _transit_stop_replan(self,status):
        destination=None if self.transit_path is None else self.transit_path[-1]
        self.recovery.reject(status,self.grid.time,self.grid.current_pose,destination,self.transit_clearance_diagnostic.copy())
        self.rejection_events.append(dict(self.recovery.last));self.rejection_events=self.rejection_events[-16:]
        return super()._transit_stop_replan(status)

    def _select_dock(self,frame,pose):
        if self.op.get('preserve_pending_view_goal') and self.view_correction is not None:
            return self._plan_pending_view(frame,pose)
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
        from .staging_plan import predicted_extent,commit
        for gap in (.40,.45,.50):
            if gap<self.staging_gap_floor-1e-8:continue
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
        for cost,point,end,error,gap,view in sorted(candidates,key=rank):
            if self.recovery.blocked(point,frame.time_s) or not circle.clear(point):continue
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
        return False

    def _reobserve(self,frame,pose,stopped):
        if self.reobserve is None:
            live=self.target.live(pose,frame.time_s)
            bearing=live.get('bearing_rad') if self.target.fix is not None else None
            goal=self.recovery.begin(pose,frame.time_s,bearing)
            if goal is None:return None
            if goal=='exhausted':self.terminal=True;self.status='v4_recovery_budget_exhausted';return np.zeros(2)
            self.reobserve=dict(yaw=goal,started_s=frame.time_s)
        if not stopped and self.current_applied[0]!=0:self.status='v4_recovery_brake';return np.zeros(2)
        error=wrap(self.reobserve['yaw']-pose[2])
        if abs(error)<.025 or frame.time_s-self.reobserve['started_s']>=self.op['reobserve_s']:
            self.reobserve=None;self.transit_path=None;self.transit_role=None;self.transit_brake_pending=False
            self.status='v4_reobservation_complete';return np.zeros(2)
        command=np.array([0.,np.clip(1.5*error,-.2,.2)])
        if self._waiting_for_pivot_reference(command):return np.zeros(2)
        self.status='v4_bounded_reobserve'
        return command if self._gate(pose,command) else np.zeros(2)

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

    def _transit_command(self,pose,path,speed,**kwargs):
        return transit_command(pose,path,speed,**kwargs)

    def _travel(self,frame,pose,stopped):
        self.travel_history.record(self.odometry,pose,frame.time_s,frame.sequence)
        if self.completed_view_bridge is not None and not self.completed_view_bridge.in_scope(frame.time_s,pose,self.target.fix):
            self._release_completed_view_bridge('bounded_reference_expired',frame.time_s)
        recovery=self._reobserve(frame,pose,stopped) if self.reobserve is not None or self.recovery.pending is not None else None
        if recovery is not None:return recovery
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
        if path_deviation(pose,self.transit_path)>.04:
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
        near=fresh and self.v4['minimum_gap_m']<=gap['front_gap_m']<=self.v4['maximum_gap_m']
        aligned=fresh and yaw<=self.op['arrival_yaw_rad']
        self.arrival_result=dict(eligible=bool(identity and centered and near and aligned),identity_current=identity,
            centered=centered,near=near,surface_normal_checked=True,edge_aligned=aligned,
            yaw_error_rad=None if not math.isfinite(yaw) else yaw,exact_lateral_pose_checked=False,
            arm_workspace_verified=False)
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
                self.terminal=True;self.phase='docked';self.status='arrived_rgbd_confirmed'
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
            if not centered:
                self.view_reposition_required=True;self.stage=2;self.phase='transit';self.transit_path=None;self.transit_role=None
                self.status='v4_reselect_lateral_staging_without_relocking';return np.zeros(2)
            if not stopped:return np.zeros(2)
            length=max(0.,gap['front_gap_m']-self.v4['desired_gap_m'])
            if length>self.v4['maximum_local_entry_m']:
                self.view_reposition_required=True;self.stage=2;self.phase='transit';self.transit_path=None;self.transit_role=None
                self.status='v4_continue_facing_transit';return np.zeros(2)
            if self.op.get('endpoint_centered_staging'):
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
            if self.op.get('explicit_arrival_brake') and abs(live.get('center_error',0))>self.v4['horizontal_center_tolerance']:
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
            if abs(live.get('center_error',0))>.08:return self._local_hold(frame,pose,'v4_target_left_operation_window')
            travelled=sum(np.linalg.norm(np.asarray(b['pose'])[:2]-a['pose'][:2]) for a,b in zip(self.entry_history.records,self.entry_history.records[1:]))
            if travelled>=self.v4['maximum_local_entry_m']:
                self.accept_closest_clear=True;return self._local_hold(frame,pose,'v4_actual_entry_length_limit')
            if command.any() and self._gate(pose,command):
                self.local_wait_since=None;self.status='v4_front_edge_approach';return command
            self.accept_closest_clear=True;return self._local_hold(frame,pose,'v4_front_edge_motion_rejected')
        return np.zeros(2)

    def _update_zero_progress_timeout(self,frame,command,tracked):
        # A recovery has one explicit bounded budget; status changes cannot
        # indefinitely reset translation progress or the original zero timer.
        if self.reobserve is not None and frame.time_s-self.reobserve['started_s']<=self.op['reobserve_s']:
            self.zero_since=None
        return super()._update_zero_progress_timeout(frame,command,tracked)

    def step_native(self,frame,applied_vw=(0.,0.)):
        if self.stage==2 and self.completed_view_bridge is not None and frame.time_s-self.completed_view_bridge.source_time>self.completed_view_bridge.max_s:
            self._release_completed_view_bridge('bounded_reference_expired',frame.time_s)
        if self.stage==2 and self.completed_view_bridge is None and getattr(self.target,'local_reference',None) is not None:self.target.end_local_reference()
        self.odometry.prepare_motion(frame)
        packet=super().step_native(frame,applied_vw)
        bridge_data=(self.completed_view_bridge.diagnostics() if self.completed_view_bridge is not None else
            None if self.completed_view_bridge_receipt is None else self.completed_view_bridge_receipt.copy())
        if bridge_data is not None:
            bridge_data.update(active=self.completed_view_bridge is not None,
                source_age_at_last_check_s=bridge_data['source_age_s'],
                source_age_s=float(frame.time_s-bridge_data['source_time_s']))
        packet['v4'].update(revision=self.v4['revision'],arrival_protocol=self.v4['arrival_protocol'],
            task_region=self.target.diagnostics(),workarea_edge=self.edge_diagnostic,
            staging_region=self.staging_region,recovery=self.recovery.diagnostics(),
            formal_staging_region=(resolve_staging(self)
                if self.op.get('committed_staging_goal') else None),
            observation_waypoint=self.observation_waypoint,staging_plan_events=self.staging_plan_events.copy(),
            transit_clearance=self.transit_clearance_diagnostic,rejection_events=self.rejection_events,
            map_layers=self.grid.map_layer_diagnostic,sensor_fusion=self.odometry.fusion_diagnostic,
            seeded_depth=self.odometry.seeded_depth_diagnostic,
            translation_handover=self.odometry.translation_handover_diagnostic,
            bearing_observations=self.bearing_guide.diagnostics(frame.time_s,self.category,self.epoch,self.odometry),
            bearing_selection=getattr(self,'bearing_selection_diagnostic',{}),
            stage2_orientation=self.staging_orientation,
            clipped_view_observation=self.clipped_view_observation,view_correction=self.view_correction,
            completed_view_bridge=bridge_data,
            next_goal_scan=None if self.handover_scan is None else self.handover_scan.diagnostics(),
            arm_workspace_verified=False)
        packet['v3']['transit_clearance']=self.transit_clearance_diagnostic
        packet['heading_tolerance_rad']=self.op['arrival_yaw_rad']
        return packet
