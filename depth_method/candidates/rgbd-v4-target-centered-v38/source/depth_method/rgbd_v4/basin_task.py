"""Basin behavior uses the common goal, observation and motion lifecycle."""
import copy
import math
import numpy as np
from rgbdnav.planning import wrap
from rgbd_v3.transit_clearance import path_deviation,margin
from rgbd_v3.transit_following import speed_cap
from .policy import TargetCenteredPolicy
from .basin_plane import fit_basin_orientation
from .basin_arrival import basin_arrival
from .staging_plan import commit,resolve,release
from .target import base_points

def update_semantics(self,frame,pose):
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
    center=self._transfer_center();routes=self._planning_circle();radius=self.op['transfer_observation_radius_m']
    self.transfer_candidates=[];point=None;path=None
    if np.linalg.norm(center[:2]-pose[:2])<=radius and routes.clear(pose):point=pose[:2].copy()
    else:
        angle=math.atan2(pose[1]-center[1],pose[0]-center[0])
        for r in (radius,radius+self.op['clipped_view_lateral_limit_m']):
            for offset in _near_side_offsets(self):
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
    if self.transfer_state!='observe' or not stopped:return
    a=self.target.association_diagnostics;fix=self.target.fix;pair=a.get('confirmation_times_s',[])
    if (a.get('reason')!='stopped_complete_pair_committed' or fix is None or len(pair)!=2 or
        min(pair)<self.transfer_observe_since or fix['time_s']<self.transfer_observe_since):return
    source=self.target.surface_source
    model=(None if source is None else fit_basin_orientation(source['points'],
        self.op['edge_max_residual_m'],self.target.p['minimum_depth_points']))
    reference=self.target.commit_checkpoint_reference(model,source)
    if reference is None:
        self.status='v37_observation_reference_unavailable'
        return
    # Commit the target, parking invalidation and task transition only after a
    # complete reference exists. The fallback has an explicit, immutable mode.
    self.target.region=copy.deepcopy(self.target.source)
    self.target.region.update(time_s=fix['time_s'],sequence=fix['sequence'],radius_m=self.op['region_radius_m'])
    self.target.region_updates+=1;self.target.geometry_revision+=1
    self._invalidate_plans('basin_observation_checkpoint_rebuilt',frame.time_s)
    self.basin_orientation_source=None;self.basin_staging_reached=False
    if model is not None:
        self.basin_orientation_source=dict(anchor=source['anchor'],pose=source['pose'].copy(),
            yaw=model['yaw'],sequence=source['sequence'],time_s=source['time_s'])
        self._transfer_event('basin_parking_orientation_observed',frame,
            source_sequence=source['sequence'],source_time_s=source['time_s'],points=model['points'],
            residual_m=model['residual_m'],normal_base=model['normal'].tolist(),
            guides_parking_pose_only=True,free_space_authority=False)
    self._transfer_event('basin_reference_committed',frame,**reference)
    self.transfer_required=False;self.transfer_state='complete';self.staging_orientation=None
    self.transit_brake_pending=False;self.local_wait_since=None;self.last_plan_attempt=-math.inf
    self._transfer_event('near_basin_ready',frame,confirmation_sequences=list(a['confirmation_sequences']),
        source_sequence=fix['sequence'],source_time_s=fix['time_s'],center=self.target.center().tolist(),
        reference_mode=self.target.reference_mode,front_required=False,recovery_attempts=self.recovery.attempts)


def _basin_parking_heading(self):
    source=self.basin_orientation_source
    if source is None:return None
    pose=self.odometry.source_pose(source['anchor'],source['pose'])
    return wrap(pose[2]+source['yaw'])


def _select_dock(self,frame,pose):
    center=self.target.center();routes=self._planning_circle();self.staging_candidates_diagnostic=[]
    old=resolve(self)
    if old is not None:
        q=np.asarray(old['center'])
        path=routes.plan(pose,q) if routes.clear(q) else None
        if path is not None:
            self.transit_path=path;self.transit_role='target';self.route_tracking=None
            self.staging_region=old
            return True
        release(self,'current_map_blocks_basin_parking_route',frame.time_s)
    heading=_basin_parking_heading(self)
    angle=(math.atan2(pose[1]-center[1],pose[0]-center[0]) if heading is None else wrap(heading+math.pi))
    distance=np.linalg.norm(center[:2]-pose[:2])
    for offset in _near_side_offsets(self):
        for radius in sorted(self.v4['staging_target_distances_m']):
            if heading is None and radius>=distance-self.op['target_endpoint_tolerance_m']:continue
            q=center[:2]+radius*np.array([math.cos(angle+offset),math.sin(angle+offset)])
            clear=bool(routes.clear(q));path=routes.plan(pose,q) if clear else None
            self.staging_candidates_diagnostic.append(dict(point=q.tolist(),radius_m=radius,offset_rad=float(offset),circle_clear=clear,clear_path=path is not None,front_used=False))
            if path is not None:
                self.transit_path=path;self.transit_role='target';self.route_tracking=None;self._signed_path=None
                self.staging_region=commit(self,frame,pose,q,q,math.atan2(center[1]-q[1],center[0]-q[0]),
                    dict(available=False,reason='basin_parking_reference'),edge_referenced=False)
                self._transfer_event('basin_approach_position_selected',frame,point=q.tolist(),front_required=False,
                    parking_heading_rad=heading,orientation_source_sequence=(None if self.basin_orientation_source is None else self.basin_orientation_source['sequence']),
                    orientation_source_time_s=(None if self.basin_orientation_source is None else self.basin_orientation_source['time_s']))
                return True
    return False


def _travel(self,frame,pose,stopped):
    from .approach import measured_gap
    self.travel_history.record(self.odometry,pose,frame.time_s,frame.sequence)
    if self.recovery.active is not None:return self._execute_action(frame,pose,stopped)
    if self.recovery.pending is not None:
        if not stopped:self.status='v37_brake_before_reobserve';return np.zeros(2)
        if self._begin_reobserve(frame,pose):return self._execute_action(frame,pose,stopped)
        self.status=self.status if self.terminal else 'v37_wait_for_reobserve'
        return np.zeros(2)
    if not self._refresh_circle().clear(pose):
        if stopped and self._select_body_recovery(frame,pose):return self._execute_action(frame,pose,stopped)
        self.status='v37_observe_current_body_clearance';return np.zeros(2)
    if self.target.fix is None:
        live=self.target.live_with_depth(frame,pose)
        if (live.get('valid') and live.get('current_complete') and
            0<=live.get('source_age_s',math.inf)<=self.target.p['local_source_age_s']):
            # Keep the existing stopped-pair requirement; give it time to run.
            # An obsolete bearing-exploration route must not bypass observation selection.
            self.transit_path=None;self.transit_role=None;self.route_tracking=None
            self._signed_path=None;self._reverse_route=False;self.transit_brake_pending=True
            self.status='v37_stop_for_first_metric_basin_pair';return np.zeros(2)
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
                self.status='v37_brake_before_parked_basin_facing';return np.zeros(2)
            command=np.array([0.,np.clip(1.5*error,-self.v4['center_angular_speed_rad_s'],self.v4['center_angular_speed_rad_s'])])
            if self._waiting_for_pivot_reference(command):return np.zeros(2)
            if not self._gate(pose,command):
                self.status='v37_parked_basin_facing_brake';return np.zeros(2)
            self.status='v37_face_basin_at_parking_pose';return command
    if (live.get('valid') and gap.get('valid') and gap.get('associated_with_target') and
        (self.basin_orientation_source is None or self.basin_staging_reached)):
        if not stopped:self.status='v37_stop_before_basin_approach';return np.zeros(2)
        self.transit_path=None;self.transit_role=None;self.route_tracking=None
        self.stage=3;self.phase='entry';self.entry_history.clear()
        self.entry_history.record(self.odometry,pose,frame.time_s,frame.sequence,True)
        self.status='v37_basin_visual_handover';return np.zeros(2)
    if self.transit_brake_pending:
        if not stopped:return np.zeros(2)
        self.transit_brake_pending=False
    if self.transit_path is None and not self._select_dock(frame,pose):
        self.status='v37_wait_reachable_basin_view';return np.zeros(2)
    extra=margin(self._refresh_circle(),pose)
    command,done=self._transit_command(pose,self.transit_path,
        speed_cap(extra,self.v3['transit_speed_m_s'],self.v3['clearance_following']),
        endpoint_tolerance=self.op['target_endpoint_tolerance_m'],lookahead=.2)
    if done:
        if stopped:
            self.transit_path=None;self.transit_role=None;self.route_tracking=None
            self.basin_staging_reached=True
        self.status='v37_basin_view_position_reached';return np.zeros(2)
    if path_deviation(pose,self.transit_path)>self._route_deviation_limit():
        self.transit_path=None;self.route_tracking=None;self.transit_brake_pending=True
        self.status='v4_reconnect_route_from_current_pose';return np.zeros(2)
    if abs(command[0])>0 and self.odometry.stationary_rotation and not self.odometry.translation_handover_ready(frame):
        self.status='v37_wait_current_translation_reference';return np.zeros(2)
    if self._waiting_for_pivot_reference(command):return np.zeros(2)
    if not self._gate(pose,command):
        self.transit_path=None;self.route_tracking=None;self.transit_brake_pending=True
        self.status='v37_basin_transit_brake';return np.zeros(2)
    self.status='v37_basin_radial_transit';return command


def _align(self,frame,pose,stopped):
    from .approach import measured_gap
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
        if not self._gate(pose,np.zeros(2)):self.status='v37_arrival_body_not_certified';return np.zeros(2)
        self.entry_history.record(self.odometry,pose,frame.time_s,frame.sequence,True)
        self.dock_plan=ObservedTracePlan.make(self.entry_history.records,live['source_sequence'],live['source_time_s'])
        self.terminal=True;self.phase='docked';self.status='arrived_rgbd_confirmed';return np.zeros(2)
    if stop_goal:
        self.status='v37_stopped_basin_confirmation';return np.zeros(2)
    if not live.get('valid') or not gap.get('valid') or not gap.get('associated_with_target'):
        self.confirmation.reset();self.status='v37_wait_current_basin_identity_and_depth'
        if self.local_wait_since is None:self.local_wait_since=frame.time_s
        if frame.time_s-self.local_wait_since>=self.v4['local_wait_s']:
            self.stage=2;self.phase='transit';self.transit_path=None;self.route_tracking=None
            release(self,'current_basin_identity_unavailable',frame.time_s);self.basin_staging_reached=False;self.local_wait_since=None
        return np.zeros(2)
    self.local_wait_since=None
    if gap['front_gap_m']<self.v4['minimum_gap_m']:
        release(self,'basin_stage2_clearance_reselection',frame.time_s)
        self.stage=2;self.phase='transit';self.transit_path=None;self.route_tracking=None;self.basin_staging_reached=False
        self.status='v37_basin_back_to_stage2_clearance';return np.zeros(2)
    error=live['center_error'];yaw=live['centering_yaw_error_rad']
    w=0. if abs(error)<=self.v4['local_center_deadband'] else float(np.clip(1.5*yaw,-self.v4['local_angular_limit_rad_s'],self.v4['local_angular_limit_rad_s']))
    v=min(self.v4['local_speed_m_s'],max(0.,.6*(gap['front_gap_m']-self.v4['desired_gap_m'])))
    if abs(error)>self.v4['approach_center_tolerance']:v=0.
    command=np.array([v,w])
    if self._waiting_for_pivot_reference(command):return np.zeros(2)
    if v>0 and self.odometry.stationary_rotation and not self.odometry.translation_handover_ready(frame):
        self.status='v37_wait_local_translation_reference';return np.zeros(2)
    if not self._gate(pose,command):
        self.accept_closest_clear=True;self.status='v37_basin_local_motion_brake';return np.zeros(2)
    self.visual_control_diagnostic=dict(angular_source='measured_basin_front_reference_reprojected_with_current_pose',normal_used=False,
        current_depth_stop=True,geometry_timestamp_restamped=False)
    self.status='v37_basin_center_and_range_approach';return command


