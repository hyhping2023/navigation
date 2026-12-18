"""Keep a measured next-target bearing through the return/observe handoff."""
import numpy as np
from rgbdnav.planning import wrap


class TargetHandoff:
    def __init__(self,settings):
        self.settings=settings;self.epoch=None;self.started=None
        self.phase='idle';self.hold_since=None;self.holds=0;self.reason=None
        self.source_sequences=[];self.route_attempts=[];self.exit_identity=None

    def command(self,policy,frame,pose,stopped):
        if self.epoch!=policy.epoch:
            self.__init__(self.settings);self.epoch=policy.epoch
        if self.phase=='finished':return None
        views=policy.bearing_guide.recent(frame.time_s,policy.category,policy.epoch,policy.odometry)
        if len(views)<policy.v3['bearing_minimum_observations']:return None
        self.source_sequences=[v['sequence'] for v in views]
        if self.started is None:
            self.started=frame.time_s;self.phase='face'
            policy.transit_path=None;policy.transit_role=None
        if frame.time_s-self.started>=self.settings['maximum_s']:
            self.phase='finished';self.reason='bounded_handoff_budget_exhausted';return None
        if policy.transit_role=='bearing_observation' and policy.transit_path is not None:return None
        # Reconstruct the bearing with the current graph, never a stale world
        # heading. No range, surface, obstacle clearance or identity is invented.
        error=wrap(views[-1]['yaw']-pose[2])
        if abs(error)>self.settings['heading_tolerance_rad']:
            self.phase='face';self.hold_since=None
            if not stopped and abs(policy.current_applied[0])>.005:
                policy.status='v3_handoff_stop_before_target_face';return np.zeros(2)
            command=np.array([0.,np.clip(1.5*error,-.3,.3)])
            if policy._waiting_for_pivot_reference(command):return np.zeros(2)
            policy.status='v3_handoff_face_detected_target'
            return command if policy._gate(pose,command) else np.zeros(2)
        if not stopped:
            policy.status='v3_handoff_stop_for_fresh_target_view';return np.zeros(2)
        if self.hold_since is None:self.hold_since=frame.time_s;self.phase='hold'
        if frame.time_s-self.hold_since<self.settings['hold_s']:
            policy.status='v3_handoff_fresh_target_hold';return np.zeros(2)
        self.holds+=1;self.hold_since=None
        if policy._select_bearing_observation(frame,pose):
            self.phase='approach';return np.zeros(2)
        self.route_attempts.append(dict(time_s=frame.time_s,diagnostic=policy.bearing_selection_diagnostic))
        if self.holds>=self.settings['maximum_holds']:
            self.phase='finished';self.reason='no_certified_bearing_prefix_after_bounded_views'
            return None
        policy.status='v3_handoff_retry_target_view';return np.zeros(2)

    def diagnostics(self):
        return dict(phase=self.phase,started_s=self.started,hold_since_s=self.hold_since,
            holds=self.holds,source_sequences=self.source_sequences,reason=self.reason,
            route_attempts=self.route_attempts,free_space_authority=False)
