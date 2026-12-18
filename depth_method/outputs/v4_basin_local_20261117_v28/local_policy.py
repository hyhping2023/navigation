"""Experimental local components, deliberately not registered as a release.

Use the frozen v27 localization, maps, target association and native gate.
Only the sink's observation/approach candidate geometry is replaced here.
"""
import copy
import math
import numpy as np
from rgbd_v4.transfer_observation_policy import TransferObservationPolicy
from rgbd_v4.target import base_points
from rgbd_v4.approach import measured_gap
from rgbd_v3.transit_clearance import margin
from rgbd_v3.transit_following import speed_cap


def near_side_offsets(settings):
    step=min(abs(x) for x in settings['staging_bearing_offsets_rad'] if x)
    return [0., *[sign*a for a in np.arange(step, math.pi/2+1e-9, step) for sign in (-1,1)]]


def observation_choice(routes, center, pose, radius, settings, retreat):
    """Radial first, near-side arc next; same clearance/path API as v27."""
    if np.linalg.norm(np.asarray(center)[:2]-pose[:2])<=radius and routes.clear(pose):
        return pose[:2].copy(), None, [dict(already_in_range=True,point=pose[:2].tolist())]
    angle=math.atan2(pose[1]-center[1],pose[0]-center[0]);attempts=[]
    for r in (radius, radius+retreat):
        for offset in near_side_offsets(settings):
            q=np.asarray(center)[:2]+r*np.array([math.cos(angle+offset),math.sin(angle+offset)])
            clear=bool(routes.clear(q));path=routes.plan(pose,q) if clear else None
            attempts.append(dict(point=q.tolist(),radius_m=r,offset_rad=float(offset),
                circle_clear=clear,clear_path=path is not None))
            if path is not None:return q,path,attempts
    return None,None,attempts


def local_servo(live, gap, settings):
    """Keep reference geometry time intact; require actual recent identity."""
    identity_age=live.get('identity_age_s',live.get('source_age_s',math.inf))
    if not live.get('valid') or not 0<=identity_age<=settings['local_source_age_s']:
        return np.zeros(2), 'identity_unavailable'
    if not gap.get('valid') or not gap.get('associated_with_target'):
        return np.zeros(2), 'current_target_range_unavailable'
    distance=gap['front_gap_m'];error=live['center_error']
    if not math.isfinite(distance) or distance<settings['minimum_gap_m']:
        return np.zeros(2), 'minimum_gap_hold'
    w=0. if abs(error)<=settings['local_center_deadband'] else float(np.clip(
        1.5*live['centering_yaw_error_rad'],-settings['local_angular_limit_rad_s'],settings['local_angular_limit_rad_s']))
    v=min(settings['local_speed_m_s'],max(0.,.6*(distance-settings['desired_gap_m'])))
    if abs(error)>settings['approach_center_tolerance']:v=0.
    return np.array([v,w]), 'basin_bearing_and_current_depth'


class BasinLocalPolicy(TransferObservationPolicy):
    """Methods exercised only by independent archived-state probes."""
    def _select_transfer_observation(self,frame,pose):
        q,path,attempts=observation_choice(self._planning_circle(),self._transfer_center(),pose,
            self.op['transfer_observation_radius_m'],self.v4,self.op['clipped_view_lateral_limit_m'])
        self.transfer_candidates=attempts
        if q is None:return False
        self.transfer_destination=dict(anchor=int(self.odometry.anchor_id),pose=pose.copy(),
            point=base_points(np.array([[*q,0.]]),pose)[0])
        self.transit_path=path;self.transit_role='target' if path is not None else None
        self.transfer_state='transit' if path is not None else 'face'
        self.transfer_started_s=frame.time_s
        return True

    def _update_transfer_observation(self,frame,pose,stopped):
        if self.transfer_state!='observe' or not stopped:return
        a=self.target.association_diagnostics;fix=self.target.fix
        pair=a.get('confirmation_times_s',[])
        if (a.get('reason')!='stopped_complete_pair_committed' or fix is None or
            len(pair)!=2 or min(pair)<self.transfer_observe_since or fix['time_s']<self.transfer_observe_since):return
        self.target.region=copy.deepcopy(self.target.source)
        self.target.region.update(time_s=fix['time_s'],sequence=fix['sequence'],radius_m=self.op['region_radius_m'])
        self.target.region_updates+=1;self.target.geometry_revision+=1
        self._invalidate_plans('basin_observation_checkpoint_rebuilt',frame.time_s)
        self.transfer_required=False;self.transfer_state='complete'
        self.staging_orientation=None;self.view_reposition_required=False
        self.last_plan_attempt=-math.inf;self.local_wait_since=None

    def _select_dock(self,frame,pose):
        if self.category!='sink':return super()._select_dock(frame,pose)
        target=self.target.center();routes=self._planning_circle()
        angle=math.atan2(pose[1]-target[1],pose[0]-target[0])
        distance=float(np.linalg.norm(target[:2]-pose[:2]));self.staging_candidates_diagnostic=[]
        for offset in near_side_offsets(self.v4):
            for r in sorted(self.v4['staging_target_distances_m']):
                if r>=distance-self.op['target_endpoint_tolerance_m']:continue
                q=target[:2]+r*np.array([math.cos(angle+offset),math.sin(angle+offset)])
                clear=bool(routes.clear(q));path=routes.plan(pose,q) if clear else None
                record=dict(point=q.tolist(),radius_m=r,offset_rad=float(offset),
                    circle_clear=clear,clear_path=path is not None,front_used=False)
                self.staging_candidates_diagnostic.append(record)
                if path is not None:
                    self.transit_path=path;self.transit_role='target';self.route_tracking=None
                    self._signed_path=None;self._reverse_route=False
                    self.staging_region=dict(center=q.tolist(),yaw=math.atan2(target[1]-q[1],target[0]-q[0]),edge_referenced=False)
                    return True
        return False

    def probe_travel(self,frame,pose,stopped):
        """One requested action, never execute/invent a new observation."""
        if not self._select_dock(frame,pose):return np.zeros(2),'no_reachable_radial_region'
        circle=self._refresh_circle()
        cap=speed_cap(margin(circle,pose),self.v3['transit_speed_m_s'],self.v3['clearance_following'])
        command,done=self._transit_command(pose,self.transit_path,cap,
            endpoint_tolerance=self.op['target_endpoint_tolerance_m'],lookahead=.2)
        if done:return np.zeros(2),'staging_already_reached'
        if self._waiting_for_pivot_reference(command):return np.zeros(2),'localization_pivot_wait'
        if abs(command[0])>0 and self.odometry.stationary_rotation and not self.odometry.translation_handover_ready(frame):
            return np.zeros(2),'translation_localization_wait'
        safe=self._gate(pose,command)
        return (command if safe else np.zeros(2)), ('native_certified' if safe else 'native_rejected')

    def probe_visual(self,frame,pose):
        live=self.target.live(pose,frame.time_s)
        gap=measured_gap(frame,self.adapter,self.config,live)
        command,reason=local_servo(live,gap,self.v4)
        safe=bool(command.any() and self._gate(pose,command))
        return dict(live=live,gap=gap,proposed=command,reason=reason,
            native_certified=safe,accepted=command if safe else np.zeros(2))
