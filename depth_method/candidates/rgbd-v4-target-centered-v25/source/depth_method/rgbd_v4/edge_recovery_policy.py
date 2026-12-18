"""Current stopped front geometry and bounded recovery on the measured body map."""
import math
import numpy as np
from rgbdnav.planning import wrap
from rgbd_v3.trajectory import path_clear
from rgbd_v3.transit_clearance import path_deviation
from .range_aware_policy import RangeAwareViewPolicy
from .surface_edge import SurfaceEdgeReference, StoppedEdge


class EdgeRecoveryPolicy(RangeAwareViewPolicy):
    def _initialize_view_refresh(self):
        super()._initialize_view_refresh()
        self.edge=self._new_edge_reference()
        self.local_edge=StoppedEdge(self.config,self.adapter,self.odometry)
        self._local_geometry_revision=self._geometry_seen
        self._using_local_edge=False; self._local_stamp=-math.inf
        self._edge_wait_since=None; self._body_recovery=None
        self.recovery_action_diagnostic={}

    def _new_edge_reference(self):
        return SurfaceEdgeReference(self.config,self.adapter,self.odometry)

    def update_semantics(self,frame,pose):
        super().update_semantics(frame,pose)
        if self._geometry_seen!=self._local_geometry_revision:
            self.local_edge.reset(); self._local_geometry_revision=self._geometry_seen
            self._edge_wait_since=None; self._cancel_body_recovery()
        self._local_stamp=frame.time_s
        if self.target.fix is not None and (self.stage==3 or self.staging_orientation is not None):
            self.local_edge.observe(frame,pose,self.target.latest_center(),
                                    bool(np.max(abs(self.current_applied))<=.005))

    def _mapped_edge_ready(self):
        if getattr(self,'_using_local_edge',False):return self.local_edge.ready(self._local_stamp)
        return super()._mapped_edge_ready()

    def _with_local_edge(self,method,frame,pose,stopped):
        if not self.local_edge.ready(frame.time_s):
            self.local_confirmation_since=None; self.local_confirmation_sources.clear()
            self.arrival_result=dict(eligible=False,edge_aligned=False,reason='current_stopped_edge_required')
            if self._edge_wait_since is None:self._edge_wait_since=frame.time_s
            if frame.time_s-self._edge_wait_since>=self.op['staging_observe_s']:
                self._edge_wait_since=None
                if self.stage==3:return self._local_hold(frame,pose,'v20_local_edge_unavailable')
                self.staging_orientation=None
                return self._transit_stop_replan('v20_local_edge_unavailable')
            self.status='v20_wait_for_stopped_surface_edge'; return np.zeros(2)
        self._edge_wait_since=None
        old_edge,old_diagnostic=self.edge,self.edge_diagnostic
        self.edge=self.local_edge.reference
        self.edge_diagnostic=self.edge.diagnostics(pose,frame.time_s)
        self.edge_diagnostic['map_reference_valid']=True
        self._using_local_edge=True
        try:return method(frame,pose,stopped)
        finally:
            self.edge=old_edge; self._using_local_edge=False
            # Record the direction actually used by the controller this frame.
            # update_semantics replaces this diagnostic on the next observation.

    def _orient_staging(self,frame,pose,stopped):
        observation=self.target.latest_observation
        if observation is not None and not observation['complete_view']:
            return super()._orient_staging(frame,pose,stopped)
        return self._with_local_edge(super()._orient_staging,frame,pose,stopped)

    def _align(self,frame,pose,stopped):
        if self.phase in ('exit','recovery_brake'):return super()._align(frame,pose,stopped)
        return self._with_local_edge(super()._align,frame,pose,stopped)

    def _cancel_body_recovery(self):
        self._body_recovery=None; self._lease_cache=None
        if self.transit_role=='body_recovery':
            self.transit_path=None; self.transit_role=None
            self._signed_path=None; self._reverse_route=False

    def _body_recovery_in_scope(self,pose,command):
        action=self._body_recovery
        if action is None or self.stage!=2 or self.phase!='transit':return False
        path=action['path']; origin=action['origin']
        return bool(self.transit_role=='body_recovery' and self.transit_path is path
            and self._signed_path is path and self._reverse_route==(action['direction']<0)
            and action['geometry_epoch']==self.grid.geometry_epoch
            and action['correction_revision']==self.odometry.correction_revision
            and np.linalg.norm(np.asarray(pose)[:2]-origin[:2])<=self.v4['maximum_local_entry_m']
            and path_deviation(pose,path)<=self.v4['local_corridor_deviation_m']
            and abs(wrap(pose[2]-origin[2]))<=self.op['entry_yaw_rad']
            and 0<command[0]*action['direction']<=self.v4['local_speed_m_s'] and command[1]==0.)

    def _reserved_lease(self,pose,applied,command):
        if self._body_recovery_in_scope(pose,command):
            # The caller has already certified the actual padded full-height
            # body and EVERY early brake. The circle is only the exit goal here.
            self.transit_clearance_diagnostic=dict(passed=True,
                reason='v20_bounded_body_recovery_and_all_early_brakes',
                native_body_reason=self.checker.last_reason,
                blocking_volume=self.checker.diagnostic(),circle_required_at_destination=True)
            return True
        return super()._reserved_lease(pose,applied,command)

    def _select_body_recovery(self,frame,pose):
        if self.recovery.attempts>=self.op['maximum_recoveries']:return False
        length=min(self.op['clipped_view_lateral_limit_m'],self.v4['maximum_local_entry_m'])
        circle=self._refresh_circle()
        for direction in (-1,1):
            endpoint=np.asarray(pose,float).copy()
            endpoint[:2]+=direction*length*np.array([math.cos(pose[2]),math.sin(pose[2])])
            if not circle.clear(endpoint,self.op['target_endpoint_tolerance_m']):continue
            poses=np.array([pose,endpoint],float)
            if path_clear(self.checker,poses):break
        else:return False
        path=poses[:,:2].copy()
        self._body_recovery=dict(path=path,origin=np.asarray(pose,float).copy(),direction=direction,
            started_s=frame.time_s,issued=False,geometry_epoch=self.grid.geometry_epoch,
            correction_revision=self.odometry.correction_revision)
        self.transit_path=path; self.transit_role='body_recovery'
        self._signed_path=path; self._reverse_route=direction<0; self._lease_cache=None
        self.reobserve=None; self.recovery.pending=None
        self.staging_orientation=None; self._view_action=None
        return True

    def _follow_body_recovery(self,frame,pose,stopped):
        action=self._body_recovery
        if self._refresh_circle().clear(pose):
            self.status='v20_brake_after_body_recovery'
            if stopped:
                self._cancel_body_recovery(); self.transit_brake_pending=False
                self.status='v20_body_recovery_complete'
            return np.zeros(2)
        command=np.array([action['direction']*self.v4['local_speed_m_s'],0.])
        remaining=float(np.dot(action['path'][-1]-np.asarray(pose)[:2],
                               action['path'][-1]-action['path'][0]))
        if (not self._body_recovery_in_scope(pose,command) or remaining<=0 or
            frame.time_s-action['started_s']>self.op['local_entry_reference_max_s']):
            self._cancel_body_recovery()
            self.status='v20_body_recovery_reference_invalid'; return np.zeros(2)
        if self.odometry.stationary_rotation and not self.odometry.translation_handover_ready(frame):
            self.status='v20_observe_before_body_recovery'; return np.zeros(2)
        if not self._gate(pose,command):
            self.status='v20_body_recovery_motion_blocked'; return np.zeros(2)
        if not action['issued']:
            action['issued']=True; self.recovery.attempts+=1
            self.recovery.last=dict(action='body_recovery',attempt=self.recovery.attempts,
                started_s=frame.time_s,point=action['path'][-1].tolist(),
                budget_basis='first_certified_nonzero_command')
        self.status='v20_body_recovery'; return command

    def _reobserve(self,frame,pose,stopped):
        # Check feasibility before Recovery.begin consumes an attempt. A denied
        # action keeps its pending reason; the inherited no-progress timers bound
        # the wait. A rejected or timed-out turn is never called completed.
        if self.reobserve is None and self.recovery.pending is not None:
            live=self.target.live(pose,frame.time_s)
            bearing=live.get('bearing_rad') if self.target.fix is not None else None
            sign=1. if bearing is None or bearing>=0 else -1.
            command=np.array([0.,sign*.2])
            if not self._gate(pose,command):
                self.status='v20_reobservation_motion_unavailable'
                self.recovery_action_diagnostic=dict(reason='command_rejected_before_budget',
                    time_s=frame.time_s,attempts=self.recovery.attempts)
                return np.zeros(2)
        active=self.reobserve
        result=super()._reobserve(frame,pose,stopped)
        if self.status=='v4_reobservation_complete' and active is not None:
            if abs(wrap(active['yaw']-pose[2]))>=.025:self.status='v20_reobservation_timed_out'
        return result

    def _travel(self,frame,pose,stopped):
        if self._body_recovery is not None:
            self.travel_history.record(self.odometry,pose,frame.time_s,frame.sequence)
            return self._follow_body_recovery(frame,pose,stopped)
        if not self._refresh_circle().clear(pose):
            if not stopped:
                self.status='v20_brake_before_body_recovery'; return np.zeros(2)
            if self._select_body_recovery(frame,pose):
                return self._follow_body_recovery(frame,pose,stopped)
        return super()._travel(frame,pose,stopped)

    def step_native(self,frame,applied_vw=(0.,0.)):
        packet=super().step_native(frame,applied_vw)
        packet['v4']['local_surface_edge']=dict(self.local_edge.last,
            ready=self.local_edge.ready(frame.time_s))
        action=self._body_recovery
        packet['v4']['body_recovery']=None if action is None else dict(
            path=action['path'].tolist(),origin=action['origin'].tolist(),
            started_s=action['started_s'],issued=action['issued'],direction=action['direction'],
            geometry_epoch=action['geometry_epoch'],correction_revision=action['correction_revision'])
        packet['v4']['recovery_action']=self.recovery_action_diagnostic.copy()
        return packet
