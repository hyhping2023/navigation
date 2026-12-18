"""One observed docking reference per approach; live range never moves its centre.

This reference supplies a destination, never free-space or motion authority.
Its original RGB-D sources and keyframe binding survive identity confirmations.
"""
import math
import numpy as np
from rgbdnav.planning import wrap
from .arrival import assess
from .trajectory import DockPlan


class ApproachReference:
    def __init__(self, settings):
        self.p = settings
        self.reset()

    def reset(self):
        self.plan = None
        self.sources = []
        self.pending = []
        self.last = {}

    def capture(self, policy, plan, sources):
        if not sources or len({s['sequence'] for s in sources}) != len(sources):
            raise ValueError('Independent original geometry sources required')
        self.plan = plan
        self.sources = [dict(s) for s in sources]
        self.category, self.epoch = policy.category, policy.epoch
        self.pending = []
        self.last = dict(state='locked', reference_id=plan.identifier,
                         geometry_time_s=plan.target_time_s, original_sources=self.sources,
                         category=self.category, epoch=self.epoch,
                         writes_free_map=False, observation_moves_destination=False)

    @property
    def active(self):
        return self.plan is not None

    def goal(self, policy, standoff):
        poses, _ = self.plan.current(policy.odometry)
        goal = poses[0].copy()
        heading = np.array([math.cos(goal[2]), math.sin(goal[2])])
        goal[:2] -= (standoff-policy.v3['entry_standoff_m'])*heading
        return goal

    def _measurement(self, policy, frame):
        target = policy.target
        fix = target.fix
        if fix is None or not target.confirmed(frame.time_s):
            return None
        stamp = fix.get('geometry_source_time_s', fix['time_s'])
        seq = fix.get('geometry_source_sequence', fix['sequence'])
        kind = 'fresh_complete_semantic_surface'
        if (fix.get('geometry_reused', False) or
                not fix.get('finite_surface_validated', False) or
                not 0 <= frame.time_s-stamp <= self.p['measurement_age_s']):
            support = target.current_support.planning_geometry(fix, include_extent=False)
            if support is None or not 0 <= frame.time_s-support['time_s'] <= self.p['measurement_age_s']:
                return None
            stamp, seq = support['time_s'], support['sequence']
            # Construct only the current measured plane; the visible target
            # extent and its changing tangent midpoint have no authority here.
            normal, surface = np.asarray(support['normal']), np.asarray(support['surface'])
            front = max(b['center'][0]+b['size'][0]/2 for b in policy.config['robot']['collision_boxes_base'])
            xy = surface[:2]+normal*(front+policy.selected_standoff)
            measured = np.array([*xy, math.atan2(-normal[1], -normal[0])])
            kind = 'fresh_associated_support_plane'
        else:
            # candidate_pose may prefer an older retained support patch even
            # when this semantic fix has fresh geometry. Construct this plane
            # from the same fix whose original time/sequence we certify.
            if 'surface' not in fix or 'normal' not in fix:
                return None
            normal, surface = np.asarray(fix['normal']), np.asarray(fix['surface'])
            if normal.shape != (2,) or surface.shape != (3,) or not np.isfinite([*normal,*surface]).all():
                return None
            front = max(b['center'][0]+b['size'][0]/2 for b in policy.config['robot']['collision_boxes_base'])
            xy = surface[:2]+normal*(front+policy.selected_standoff)
            measured = np.array([*xy, math.atan2(-normal[1], -normal[0])])
        if measured.shape != (3,) or not np.isfinite(measured).all():
            return None
        return dict(goal=measured, stamp=float(stamp), sequence=int(seq), kind=kind)

    def check(self, policy, frame, endpoint, reserve=True):
        """Hold on missing/contradictory range; unlock only repeated contradictions.

        A moving mask midpoint alone is never a contradiction. Actual path,
        current occupancy and native lease/braking are still checked by policy.
        """
        gap = policy.selected_standoff
        position = policy.v3['entry_position_tolerance_m'] if reserve else 0.
        yaw = policy.v3['entry_yaw_tolerance_rad'] if reserve else 0.
        goal = self.goal(policy, gap)
        age = frame.time_s-self.plan.target_time_s
        self.last.update(age_s=float(age), current_goal=goal.tolist())
        if self.category != policy.category or self.epoch != policy.epoch:
            return self._result(False, True, 'target_identity_epoch_changed')
        if not 0 <= age <= self.p['maximum_age_s']:
            return self._result(False, True, 'locked_geometry_expired')
        frozen = assess(endpoint, goal, gap, position, yaw)
        self.last['locked_endpoint_assessment'] = frozen
        if not frozen['valid']:
            return self._result(False, True, 'locked_endpoint_outside_arrival_window')
        measured = self._measurement(policy, frame)
        if measured is None:
            return self._result(False, False, 'await_fresh_identity_and_range')
        heading = np.array([math.cos(goal[2]), math.sin(goal[2])])
        tangent = np.array([-heading[1], heading[0]])
        delta = measured['goal'][:2]-goal[:2]
        plane_goal = goal.copy()
        plane_goal[:2] += float(delta@heading)*heading
        plane_goal[2] = measured['goal'][2]
        live = assess(endpoint, plane_goal, gap, position, yaw)
        profile=policy.v3.get('practical_docking',{})
        consistent_plane=True
        if profile.get('reference_uses_practical_window',False):
            # Arrival precision is not evidence that a static target moved.
            # The current plane must independently agree with the locked one;
            # all physical path/native-braking gates remain outside this test.
            live['original_strict_window_valid']=live['valid']
            normal_change=abs(float(delta@heading))
            yaw_change=abs(wrap(measured['goal'][2]-goal[2]))
            consistent_plane=(normal_change<=self.p['plane_consistency_m'] and
                              yaw_change<=self.p['yaw_consistency_rad'])
            margin=profile['position_buffer_m']
            usable=(profile['front_gap_min_m']+margin<=live['front_gap_m']<=profile['front_gap_max_m']-margin and
                    live['lateral_m']<=profile['lateral_max_m']-margin and
                    live['yaw_error_rad']<=profile['yaw_max_rad']-profile['yaw_buffer_rad'])
            live['valid']=bool(consistent_plane and usable)
            self.last.update(live_plane_consistent=bool(consistent_plane),
                live_plane_yaw_change_rad=float(yaw_change),live_endpoint_practically_usable=bool(usable),
                reference_validation_profile='practical_window_with_independent_plane_consistency')
        self.last.update(measurement_time_s=measured['stamp'], measurement_sequence=measured['sequence'],
                         measurement_kind=measured['kind'], live_plane_assessment=live,
                         ignored_tangent_update_m=float(delta@tangent),
                         live_normal_update_m=float(delta@heading))
        if live['valid']:
            self.pending = []
            self.last['contradiction_sources'] = []
            return self._result(True, False, 'locked_target_live_plane_compatible')
        if profile.get('reference_uses_practical_window',False) and consistent_plane:
            self.pending=[];self.last['contradiction_sources']=[]
            return self._result(False,False,'stable_reference_endpoint_outside_practical_window')
        # Compare independent observations in one current SLAM frame, so graph
        # correction cannot manufacture repeated physical target displacement.
        pending = []
        for sample in self.pending:
            if not 0 <= frame.time_s-sample['stamp'] <= self.p['measurement_age_s']:
                continue
            previous = sample['plan'].current(policy.odometry)[0][0]
            if (abs(float((previous[:2]-plane_goal[:2])@heading)) <= self.p['plane_consistency_m'] and
                    abs(wrap(previous[2]-plane_goal[2])) <= self.p['yaw_consistency_rad']):
                pending.append(sample)
        if not any(s['sequence'] == measured['sequence'] for s in pending):
            pending.append(dict(sequence=measured['sequence'], stamp=measured['stamp'],
                plan=DockPlan.make(policy.odometry.anchor_id, policy.grid.current_pose,
                                   plane_goal, plane_goal[None], measured['sequence'], measured['stamp'])))
        self.pending = sorted(pending, key=lambda s:s['stamp'])[-self.p['contradiction_observations']:]
        self.last['contradiction_sources'] = [dict(sequence=s['sequence'], time_s=s['stamp']) for s in self.pending]
        conflict = (len(self.pending) >= self.p['contradiction_observations'] and
                    self.pending[-1]['stamp']-self.pending[0]['stamp'] >= self.p['contradiction_span_s']-1e-8)
        return self._result(False, conflict, 'confirmed_plane_contradiction' if conflict else 'await_consistent_plane_contradiction')

    def _result(self, allowed, conflict, reason):
        self.last.update(allowed=allowed, confirmed_contradiction=conflict, reason=reason)
        return allowed, conflict

    def diagnostics(self):
        return dict(self.last, active=self.active)
