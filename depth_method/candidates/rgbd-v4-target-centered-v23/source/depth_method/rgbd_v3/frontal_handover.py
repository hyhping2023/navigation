"""Measured frontal pose handover in stage two; stage three follows one line.

This module selects poses and orders checks. It never changes ray evidence,
target identity, physical margins, localization acceptance or brake checks.
"""
import hashlib
import math
import numpy as np
from rgbdnav.planning import wrap
from .arrival import assess
from .trajectory import DockPlan, PathFollower, transit_command
from .transit_clearance import margin, path_deviation
from .transit_following import ClearanceConnector, speed_cap


def straight_path(start, goal):
    start, goal = np.asarray(start, float), np.asarray(goal, float)
    if start.shape != (3,) or goal.shape != (3,) or not np.isfinite([start, goal]).all():
        return None
    distance = float(np.linalg.norm(goal[:2]-start[:2]))
    if distance < .02 or abs(wrap(goal[2]-start[2])) > .04:
        return None
    heading = np.array([math.cos(start[2]), math.sin(start[2])])
    delta = goal[:2]-start[:2]
    if delta@heading <= .01 or abs(heading[0]*delta[1]-heading[1]*delta[0]) > 1e-8:
        return None
    xy = np.linspace(start[:2], goal[:2], max(2, math.ceil(distance/.003)+1))
    return np.column_stack((xy, np.full(len(xy), start[2])))


def straight_clear(checker, poses, tracking_margin=.015):
    """Endpoint-first short circuit of the SAME continuous covering envelope."""
    if poses is None:
        return False
    poses = np.asarray(poses)
    extra = tracking_margin + .0015  # every segment is at most 3 mm, yaw fixed
    active = checker._with_extra(extra)
    if not active.assess(poses[-1])['valid']:
        return False
    return all(active.assess(q)['valid'] for q in poses[:-1])


def projected_entry(pose, nominal_goal, standoff, settings):
    """Keep the actual aligned heading; endpoint remains in the original window."""
    pose, goal = np.asarray(pose), np.asarray(nominal_goal)
    heading = np.array([math.cos(pose[2]), math.sin(pose[2])])
    distance = float((goal[:2]-pose[:2])@heading)
    endpoint = np.array([*(pose[:2]+distance*heading), pose[2]])
    if not assess(endpoint, goal, standoff, settings['entry_position_tolerance_m'],
                  settings['entry_yaw_tolerance_rad'])['valid']:
        return None
    return straight_path(pose, endpoint)


class StraightFollower(PathFollower):
    def command(self, pose, speed, **kwargs):
        if abs(wrap(float(pose[2])-self.poses[0, 2])) > .04:
            self.last = dict(reason='straight_entry_heading_deviation')
            return np.zeros(2), False
        return super().command(pose, speed, angular_limit=.08, **kwargs)


class FrontalHandover:
    def __init__(self, settings):
        self.p = settings
        self.reset()

    def reset(self):
        self.prefer_current_view = False
        self.active = False
        self.state = 'cruise'
        self.samples = []
        self.reference = None
        self.reference_time = None
        self.reference_sources = []
        self.early_seen_sources = set()
        self.early_epoch = None
        self.observe_since = None
        self.view_attempts = 0
        self.view_positions = []
        self.candidate = None
        self.failed = None
        self.failed_time = -math.inf
        self.failures = set()
        self.route_failure = None
        self.route_recoveries = 0
        self.route_recovery_from = None
        self.route_recovery_events = []
        self.last = dict(state='cruise', full_pose_required=True, writes_free_map=False)

    def _route_key(self, policy, pose, destination):
        circle=policy._refresh_circle()
        a=np.minimum(pose[:2],destination[:2])-circle.radius-.1
        b=np.maximum(pose[:2],destination[:2])+circle.radius+.1
        lo=np.maximum(0,circle.cell(a));hi=np.minimum(np.asarray(circle.shape),circle.cell(b)+1)
        cells=circle.blocked[lo[0]:hi[0],lo[1]:hi[1]]
        return (policy.grid.geometry_epoch,getattr(policy.odometry,'pose_recovery_revision',0),
                tuple(np.round(pose[:2],2)),tuple(np.round(destination,3)),
                hashlib.blake2b(cells.tobytes(),digest_size=16).digest())

    def _route_rejected(self, policy, frame, pose, destination, reason):
        key=self._route_key(policy,pose,destination)
        old=self.route_failure
        if old is None or old['key']!=key:
            old=dict(key=key,since=frame.time_s,count=0,last_sequence=None)
        if old['last_sequence']!=frame.sequence:
            old['count']+=1;old['last_sequence']=frame.sequence
        old['reason']=reason;self.route_failure=old
        detail=dict(reason=reason,time_s=frame.time_s,consecutive_rejections=old['count'],
                    elapsed_s=frame.time_s-old['since'],destination=np.asarray(destination).tolist(),
                    recoveries=self.route_recoveries)
        self.last['route_failure']=detail
        policy.transit_path=None;policy.transit_connector=None
        policy.status='v3_frontal_brake_and_replan'
        p=self.p['route_recovery']
        if old['count']>=p['consecutive_rejections'] or detail['elapsed_s']>=p['rejection_seconds']:
            self.route_recovery_from=self.state
            self._state(policy,'route_recovery')
            policy.status='v3_frontal_stop_for_route_recovery'
        return np.zeros(2),False

    def _recover_route(self, policy, frame, pose, stopped):
        if not stopped:
            policy.status='v3_frontal_stop_for_route_recovery';return np.zeros(2)
        if not policy.grid.motion_ready():
            policy.status='v3_frontal_wait_consistent_map';return np.zeros(2)
        if self.route_recoveries>=self.p['route_recovery']['maximum_recoveries']:
            policy.status='v3_frontal_route_recovery_exhausted';return np.zeros(2)
        if self.route_recovery_from=='view_route' and self.view_attempts>=self.p['maximum_views']:
            policy.status='v3_frontal_observation_routes_exhausted';return np.zeros(2)
        self.route_recoveries+=1
        self.route_recovery_events.append(dict(time_s=frame.time_s,reason=self.route_failure['reason'],
            previous_state=self.route_recovery_from,attempt=self.route_recoveries,
            goal_reference_preserved=self.reference is not None,pose=np.asarray(pose).tolist()))
        self.last['route_recovery_events']=self.route_recovery_events
        if self.route_recovery_from=='pose_route' and self.reference is not None:
            _,destination=self.candidate.current(policy.odometry)
            self.failures.add(tuple(np.round(destination,5)))
            self.failed=None
            self._state(policy,'select')
        else:
            self.prefer_current_view=True
            self._state(policy,'view_select')
        self.route_failure=None
        policy.status='v3_frontal_alternate_route_requested'
        return np.zeros(2)

    def _state(self, policy, state):
        self.state = state
        policy.phase = 'frontal_'+state
        policy.stage = 2
        self.last['state'] = state

    def _reference_goal(self, policy, gap):
        poses, _ = self.reference.current(policy.odometry)
        goal = poses[0].copy()
        goal[:2] -= (gap-policy.v3['entry_standoff_m'])*np.array([math.cos(goal[2]), math.sin(goal[2])])
        return goal

    def discard_reference(self, policy, reason):
        """Discard only target intent; measured map evidence and budgets survive."""
        policy.approach_reference.reset()
        self.reference = None;self.reference_time = None;self.reference_sources = []
        self.samples = [];self.early_seen_sources.clear()
        self.candidate = None;self.failed = None;self.observe_since = None
        policy.transit_path = None;policy.transit_connector = None
        self.last['reference_discarded'] = reason
        self._state(policy, 'view_select')

    def capture_early(self, policy, frame, pose):
        """Collect independent current geometry while ordinary stage two runs."""
        if not self.p.get('early_reference_collection', False) or policy.stage != 2:
            return False
        identity = (policy.category, policy.epoch)
        if self.early_epoch != identity:
            self.samples = [];self.early_seen_sources.clear();self.early_epoch = identity
        locked = policy.approach_reference
        if locked.active:
            if (locked.category != policy.category or locked.epoch != policy.epoch or
                    not 0 <= frame.time_s-locked.plan.target_time_s <= locked.p['maximum_age_s']):
                self.discard_reference(policy, 'locked_identity_changed_or_original_geometry_expired')
            return False
        if self.reference is not None:
            return False
        sample = self._sample(policy, frame, pose, minimum_stamp=-math.inf)
        if sample is None:
            return False
        key = tuple((c['kind'],c['sequence'],c['time_s']) for c in sample.get('components', [])) or (sample['sequence'],sample['stamp'])
        if key in self.early_seen_sources:
            return False
        self.early_seen_sources.add(key)
        captured = self._collect(policy, frame, pose, minimum_stamp=-math.inf, sample=sample)
        self.last.update(early_geometry_samples=len(self.samples), early_geometry_last_time_s=sample['stamp'])
        if captured:
            self.last.update(reference_capture_mode='stage2_first_consistent_geometry',
                             reference_capture_time_s=frame.time_s,
                             reference_capture_stopped_required=False)
            locked.last.update(capture_mode='stage2_first_consistent_geometry',capture_time_s=frame.time_s)
            if self.active and self.state != 'view_route':
                policy.transit_path = None;policy.transit_connector = None;self.candidate = None
                self._state(policy, 'select')
        return captured

    def _sample(self, policy, frame, pose, minimum_stamp=None):
        minimum_stamp = self.observe_since if minimum_stamp is None else minimum_stamp
        if minimum_stamp is None:
            return None
        fix = policy.target.fix
        if fix is None or not policy.target.complete_anchor or not fix.get('finite_surface_validated', False):
            return None
        bound=getattr(policy.target,'candidate_pose_evidence',None)
        if callable(bound):
            observed=bound(policy.v3['entry_standoff_m'],0.)
            if (observed is None or not 0<=frame.time_s-observed['time_s']<=self.p['geometry_age_s'] or
                    observed['time_s']<minimum_stamp-1e-8 or not policy.target.confirmed(frame.time_s)):
                return None
            goal=np.asarray(observed['goal'])
            if goal.shape!=(3,) or not np.isfinite(goal).all():return None
            return dict(goal=goal,stamp=float(observed['time_s']),sequence=int(observed['sequence']),
                kind='selected_geometry_original_components',components=observed['components'],
                anchor=policy.odometry.anchor_id,source_pose=np.asarray(pose).copy())
        support = policy.target.current_support
        raw_time = fix.get('geometry_source_time_s', fix['time_s'])
        raw_seq = fix.get('geometry_source_sequence', fix['sequence'])
        kind = 'complete_target_geometry'
        stamp, sequence = raw_time, raw_seq
        if fix.get('geometry_reused', False) or not 0 <= frame.time_s-raw_time <= self.p['geometry_age_s']:
            extent = None if support.extent is None else support.extent.source
            measured = support.planning_geometry(fix)
            if (extent is None or measured is None or not
                    0 <= frame.time_s-extent['time_s'] <= self.p['geometry_age_s'] or not
                    0 <= frame.time_s-measured['time_s'] <= self.p['geometry_age_s']):
                return None
            stamp, sequence = min(extent['time_s'], measured['time_s']), extent['sequence']
            kind = 'current_extent_and_support'
        if stamp < minimum_stamp-1e-8 or not policy.target.confirmed(frame.time_s):
            return None
        goal = np.asarray(policy.target.candidate_pose(policy.v3['entry_standoff_m'], 0.))
        if goal.shape != (3,) or not np.isfinite(goal).all():
            return None
        return dict(goal=goal, stamp=float(stamp), sequence=int(sequence), kind=kind,
                    anchor=policy.odometry.anchor_id, source_pose=np.asarray(pose).copy())

    def _collect(self, policy, frame, pose, minimum_stamp=None, sample=None):
        sample = self._sample(policy, frame, pose, minimum_stamp=minimum_stamp) if sample is None else sample
        if sample is None:
            self.last['geometry_rejection'] = 'no_fresh_complete_geometry_or_measured_extent'
            return False
        self.samples = [s for s in self.samples if frame.time_s-s['stamp'] <= self.p['geometry_age_s']
                        and s['sequence'] != sample['sequence']]
        aligned = []
        for s in self.samples:
            plan = DockPlan.make(s['anchor'], s['source_pose'], s['goal'], s['goal'][None], s['sequence'], s['stamp'])
            previous = plan.current(policy.odometry)[0][0]
            if (np.linalg.norm(previous[:2]-sample['goal'][:2]) <= self.p['geometry_position_spread_m'] and
                    abs(wrap(previous[2]-sample['goal'][2])) <= self.p['geometry_yaw_spread_rad']):
                aligned.append(s)
        self.samples = (aligned+[sample])[-self.p['geometry_observations']:]
        self.last.update(geometry_samples=len(self.samples), geometry_source_s=sample['stamp'],
                         geometry_kind=sample['kind'])
        if (len(self.samples) < self.p['geometry_observations'] or
                self.samples[-1]['stamp']-self.samples[0]['stamp'] < self.p['geometry_span_s']-1e-8):
            return False
        # Fuse the three source-anchored samples once, rather than choosing
        # whichever visible midpoint happened to arrive last.
        goals = [DockPlan.make(s['anchor'], s['source_pose'], s['goal'], s['goal'][None],
                 s['sequence'], s['stamp']).current(policy.odometry)[0][0] for s in self.samples]
        goal = np.median(np.asarray(goals), axis=0)
        goal[2] = wrap(sample['goal'][2]+float(np.median([wrap(g[2]-sample['goal'][2]) for g in goals])))
        self.reference = DockPlan.make(sample['anchor'], sample['source_pose'], goal,
                                       goal[None], sample['sequence'], sample['stamp'])
        self.last.pop('geometry_rejection',None)
        self.reference_time = sample['stamp']
        self.reference_sources = [dict(sequence=s['sequence'], time_s=s['stamp'], kind=s['kind']) for s in self.samples]
        for source,sample in zip(self.reference_sources,self.samples):
            if 'components' in sample:source['components']=[dict(c) for c in sample['components']]
        policy.approach_reference.capture(policy, self.reference, self.reference_sources)
        self.failed = None
        self.failures.clear()
        self.last['reference_sources'] = self.reference_sources
        return True

    def _pivot(self, policy, pose, yaw, stopped, tolerance):
        error = wrap(yaw-pose[2])
        if abs(error) <= tolerance:
            return np.zeros(2), bool(stopped)
        command = np.array([0., np.clip(1.5*error, -self.p['pivot_angular_limit_rad_s'], self.p['pivot_angular_limit_rad_s'])])
        if policy._waiting_for_pivot_reference(command):
            return np.zeros(2), False
        return (command if policy._gate(pose, command) else np.zeros(2)), False

    def _view(self, policy, frame, pose):
        if self.view_attempts >= self.p['maximum_views']:
            policy.status = 'v3_frontal_current_geometry_unavailable'
            return False
        goal = np.asarray(policy.target.candidate_pose(policy.v3['entry_standoff_m'], 0.))
        h = np.array([math.cos(goal[2]), math.sin(goal[2])]);t = np.array([-h[1], h[0]])
        routes = policy._planning_circle();options = []
        for gap in self.p['observation_gaps_m']:
            for lateral in (0., -.10, .10):
                view = goal.copy();view[:2] += lateral*t-(gap-policy.v3['entry_standoff_m'])*h
                if any(np.linalg.norm(view[:2]-old[:2])<.08 for old in self.view_positions):
                    continue
                if not routes.clear(view):
                    continue
                route = routes.plan(pose, view)
                if route is not None:
                    distance = float(np.linalg.norm(np.diff(route, axis=0), axis=1).sum())
                    direction = math.atan2(view[1]-pose[1], view[0]-pose[0]) if distance>.01 else float(pose[2])
                    turns = abs(wrap(direction-pose[2]))+abs(wrap(view[2]-direction))
                    cost = distance/policy.v3['transit_speed_m_s']+turns/self.p['pivot_angular_limit_rad_s']+abs(lateral)
                    options.append((cost, view, route))
        if (self.p['current_pose_reobservation'] and (self.prefer_current_view or self.reference is not None) and policy._refresh_circle().clear(pose) and
                not any(np.linalg.norm(pose[:2]-old[:2])<.08 for old in self.view_positions)):
            view=np.asarray(pose).copy();view[2]=goal[2]
            options.append((0.,view,np.asarray([pose[:2],pose[:2]])))
        if not options:
            policy.status = 'v3_frontal_no_measured_observation_route'
            return False
        cost, view, route = min(options, key=lambda s:s[0])
        self.last['observation_route_estimated_time_s'] = float(cost)
        self.last['missing_evidence'] = 'initial_complete_geometry' if self.reference is None else 'current_identity_and_range'
        self.candidate = DockPlan.make(policy.odometry.anchor_id, pose, view, goal[None],
                                      policy.target.fix['sequence'], policy.target.fix['time_s'])
        policy.dock_plan = self.candidate
        policy.transit_path = route;policy.transit_role = 'target';policy.transit_connector = None
        policy.entry_committed = False
        self.observe_since = None;self.samples = [];self.view_attempts += 1
        self.prefer_current_view = False
        self.view_positions.append(view.copy())
        self._state(policy, 'view_route')
        policy.status = 'v3_frontal_observation_route_selected'
        return True

    def _follow(self, policy, frame, pose, stopped, destination, tolerance):
        circle = policy._refresh_circle();routes = policy._planning_circle()
        if not circle.clear(pose):
            return self._route_rejected(policy,frame,pose,destination,'current_circle_not_clear')
        if policy.transit_path is None:
            policy.transit_connector = None
            policy.transit_path = routes.plan(pose, destination)
            if policy.transit_path is None:
                return self._route_rejected(policy,frame,pose,destination,'no_reserved_route')
        command, done = transit_command(pose, policy.transit_path,
            speed_cap(margin(circle, pose), policy.v3['transit_speed_m_s'], policy.v3['clearance_following']),
            endpoint_tolerance=tolerance, lookahead=.15 if margin(circle, pose)<.05 else .30)
        if done:
            return np.zeros(2), bool(stopped)
        if policy.transit_connector is None and margin(circle, pose)<routes.reserve and len(policy.transit_path)>1:
            if np.linalg.norm(policy.transit_path[0]-pose[:2]) > .012:
                return self._route_rejected(policy,frame,pose,destination,'connector_start_deviation')
            policy.transit_connector = ClearanceConnector(policy.transit_path[1], policy.v3['clearance_following'])
        if policy.transit_connector is not None:
            command, connector_done = policy.transit_connector.command(pose, stopped, margin(circle, pose), routes.reserve)
            if connector_done:
                policy.transit_path = None;policy.transit_connector = None
                return np.zeros(2), False
        if policy._waiting_for_pivot_reference(command):
            return np.zeros(2), False
        if not command.any() and not stopped:
            policy.status='v3_frontal_wait_stopped';return np.zeros(2),False
        if not command.any():
            return self._route_rejected(policy,frame,pose,destination,'follower_no_action')
        if path_deviation(pose, policy.transit_path)>.012:
            return self._route_rejected(policy,frame,pose,destination,'tracking_path_deviation')
        if not policy._gate(pose, command):
            reason=policy.transit_clearance_diagnostic.get('reason','native_lease_rejected')
            return self._route_rejected(policy,frame,pose,destination,reason)
        self.route_failure=None
        policy.status = 'v3_frontal_transit'
        return command, False

    def _key(self, policy):
        free, hit = policy.grid.layers()
        return (policy.grid.geometry_epoch, self.reference.identifier,
                hashlib.blake2b(free.tobytes()+hit.tobytes(), digest_size=16).digest())

    def _select(self, policy, frame, pose):
        key = self._key(policy)
        if self.failed is not None:
            old_key, old_pose = self.failed
            unchanged = (key == old_key and np.linalg.norm(pose[:2]-old_pose[:2])<.01
                         and abs(wrap(pose[2]-old_pose[2]))<.02)
            if unchanged:
                policy.status = 'v3_frontal_wait_changed_evidence'
                self.last['unchanged_failed_search_reused'] = True
                return False
        if frame.time_s-self.failed_time < .5-1e-8:
            policy.status = 'v3_frontal_search_cooldown'
            return False
        self.failed_time = frame.time_s
        routes = policy._planning_circle();best = None
        diag = dict(time_s=frame.time_s, requires_complete_entry=True, route_checks=0,
                    route_rejected=0, entry_rejected=0, endpoint_checks=0, blocked_endpoints=0,
                    clear_endpoints=0, fragile_rejected=0, result='no_frontal_entry_corridor',
                    entry_committed=False, same_axis=True)
        for gap in policy.v3['entry_standoff_candidates_m']:
            nominal = self._reference_goal(policy, gap)
            h = np.array([math.cos(nominal[2]), math.sin(nominal[2])]);t = np.array([-h[1], h[0]])
            for lateral in self.p['entry_lateral_offsets_m']:
                goal = nominal.copy();goal[:2] += lateral*t
                if not assess(goal, nominal, gap, policy.v3['entry_position_tolerance_m'], policy.v3['entry_yaw_tolerance_rad'])['valid']:
                    continue
                # An occupied endpoint vetoes this entire axis before any A*.
                diag['endpoint_checks'] += 1
                if not policy.checker._with_extra(policy.v3['entry_tracking_margin_m']+.0015).assess(goal)['valid']:
                    diag['blocked_endpoints'] += 1
                    continue
                for length in self.p['entry_lengths_m']:
                    handover = goal.copy();handover[:2] -= length*h
                    if tuple(np.round(handover, 5)) in self.failures or not routes.clear(handover):
                        continue
                    curve = straight_path(handover, goal)
                    if not straight_clear(policy.checker, curve, policy.v3['entry_tracking_margin_m']):
                        diag['entry_rejected'] += 1
                        continue
                    diag['clear_endpoints'] += 1;diag['route_checks'] += 1
                    path = routes.plan(pose, handover)
                    if path is None:
                        diag['route_rejected'] += 1
                        continue
                    cost = (np.linalg.norm(np.diff(path, axis=0), axis=1).sum()/policy.v3['transit_speed_m_s']+
                            length/policy.v3['precision_speed_m_s']+abs(lateral))
                    if best is None or cost < best[0]:
                        best = (cost, gap, handover, curve, path)
        policy.staging_selection_diagnostic = diag
        if best is None:
            self.failed = (key, np.asarray(pose).copy())
            policy.status = 'v3_frontal_no_complete_straight_corridor'
            return False
        _, gap, handover, curve, path = best
        self.candidate = DockPlan.make(policy.odometry.anchor_id, pose, handover, curve,
                                      self.reference.target_sequence, self.reference_time)
        policy.dock_plan = self.candidate;policy.selected_standoff = gap
        policy.transit_path = path;policy.transit_role = 'target';policy.transit_connector = None
        policy.entry_committed = False;self.observe_since = None
        diag.update(result='frontal_pose_and_corridor_selected', selected_length_m=float(np.linalg.norm(curve[-1,:2]-curve[0,:2])),
                    selected_standoff_m=gap, selected_staging=handover.tolist())
        self._state(policy, 'pose_route')
        return True

    def command(self, policy, frame, pose, stopped):
        if self.state=='route_recovery':
            return self._recover_route(policy,frame,pose,stopped)
        if not self.active:
            if not policy._target_available(frame.time_s):
                return policy._travel(frame, pose, stopped)
            goal = (self._reference_goal(policy,policy.v3['entry_standoff_m']) if self.reference is not None
                    else policy.target.candidate_pose(policy.v3['entry_standoff_m'], 0.))
            activation=self.p['activation_goal_distance_m']
            if self.reference is not None:
                activation=min(activation,max(self.p['observation_gaps_m'])-policy.v3['entry_standoff_m'])
            if np.linalg.norm(np.asarray(goal)[:2]-pose[:2])>activation:
                command = policy._travel(frame, pose, stopped)
                if policy.stage != 3:
                    return command
                policy.stage = 2
            self.active = True;policy.entry_committed = False
            policy.transit_path = None
            self._state(policy, 'select' if self.reference is not None else 'view_select')
        policy.travel_history.record(policy.odometry, pose, frame.time_s, getattr(frame, 'sequence', -1))
        if self.state == 'view_select':
            if not stopped:
                policy.status = 'v3_frontal_stop_before_observation'
                return np.zeros(2)
            self._view(policy, frame, pose)
            return np.zeros(2)
        if (self.state in ('pose_route', 'pose_face', 'select', 'verify') and
                (self.reference is None or frame.time_s-self.reference_time >
                 (policy.approach_reference.p['maximum_age_s'] if policy.approach_reference.active and
                  self.reference is policy.approach_reference.plan else self.p['reference_age_s']))):
            policy.transit_path = None
            self._state(policy, 'view_select')
            return np.zeros(2)
        if self.state in ('view_route', 'pose_route'):
            _, destination = self.candidate.current(policy.odometry)
            command, done = self._follow(policy, frame, pose, stopped, destination,
                                         .04 if self.state=='view_route' else self.p['position_tolerance_m'])
            if done:
                next_state=('select' if self.reference is not None else 'view_face') if self.state=='view_route' else 'pose_face'
                self._state(policy, next_state)
                self.observe_since = None
            return command
        if self.state in ('view_face', 'pose_face'):
            _, destination = self.candidate.current(policy.odometry)
            if not policy._refresh_circle().clear(pose):
                policy.status = 'v3_frontal_alignment_circle_changed'
                return np.zeros(2)
            command, done = self._pivot(policy, pose, destination[2], stopped, self.p['yaw_tolerance_rad'])
            policy.status = 'v3_frontal_align_in_stage2'
            if done:
                self.observe_since = frame.time_s
                self._state(policy, 'observe' if self.state=='view_face' else 'verify')
            return command
        if self.state == 'observe':
            policy.status = 'v3_frontal_observe_current_geometry'
            if not stopped:
                self.observe_since = frame.time_s;self.samples = []
                return np.zeros(2)
            if self._collect(policy, frame, pose):
                self._state(policy, 'select')
            elif frame.time_s-self.observe_since >= self.p['maximum_observation_s']:
                self._state(policy, 'view_select')
            return np.zeros(2)
        reference_age=(policy.approach_reference.p['maximum_age_s'] if policy.approach_reference.active and
                       self.reference is policy.approach_reference.plan else self.p['reference_age_s'])
        if self.reference is None or frame.time_s-self.reference_time > reference_age:
            self._state(policy, 'view_select')
            return np.zeros(2)
        if self.state == 'select':
            if not stopped:
                policy.status = 'v3_frontal_stop_before_locked_pose_selection'
                return np.zeros(2)
            self._select(policy, frame, pose)
            return np.zeros(2)
        if self.state == 'verify':
            _, handover = self.candidate.current(policy.odometry)
            nominal = self._reference_goal(policy, policy.selected_standoff)
            current = np.asarray(policy.target.candidate_pose(policy.selected_standoff, 0.))
            if policy.approach_reference.active:
                allowed, conflict = policy.approach_reference.check(policy, frame, nominal)
                if not allowed:
                    policy.status = 'v3_frontal_locked_reference_range_hold'
                    if conflict:
                        self.discard_reference(policy, 'confirmed_target_plane_contradiction')
                        self.prefer_current_view = True
                    return np.zeros(2)
                # Fresh range/normal and identity were checked above. The
                # changing visible extent must not move this approach's goal.
                current = nominal.copy()
            if (np.linalg.norm(current[:2]-nominal[:2])>self.p['reference_position_change_m'] or
                    abs(wrap(current[2]-nominal[2]))>self.p['reference_yaw_change_rad']):
                projected = projected_entry(pose, current, policy.selected_standoff, policy.v3)
                compatible = (self.p['endpoint_compatible_reference_refresh'] and projected is not None and np.linalg.norm(projected[-1,:2]-projected[0,:2])<=policy.v3['maximum_exit_distance_m'] and
                    assess(projected[-1], nominal, policy.selected_standoff, policy.v3['entry_position_tolerance_m'],
                           policy.v3['entry_yaw_tolerance_rad'])['valid'])
                if not compatible:
                    self.prefer_current_view = True
                    self._state(policy, 'view_select');return np.zeros(2)
                self.last['changed_reference_endpoint_still_compatible'] = True
            h = np.array([math.cos(nominal[2]), math.sin(nominal[2])]);t = np.array([-h[1], h[0]])
            delta = pose[:2]-handover[:2]
            lateral, along, yaw = abs(float(delta@t)), abs(float(delta@h)), abs(wrap(pose[2]-current[2]))
            self.last['pose_error'] = dict(lateral_m=lateral, along_m=along, yaw_rad=yaw)
            if lateral>self.p['lateral_tolerance_m'] or along>self.p['along_tolerance_m']:
                policy.transit_path = None;self._state(policy, 'pose_route')
                return np.zeros(2)
            if yaw>self.p['yaw_tolerance_rad']:
                self.observe_since = None
                policy.status = 'v3_frontal_align_updated_target_in_stage2'
                return self._pivot(policy, pose, current[2], stopped, self.p['yaw_tolerance_rad'])[0]
            if self.observe_since is None:
                self.observe_since = frame.time_s
            fix = policy.target.fix
            support = policy.target.current_support.source
            geometry_stamp = -math.inf if fix is None else fix.get('geometry_source_time_s', fix['time_s'])
            support_stamp = -math.inf if support is None else support['time_s']
            range_stamp = (policy.approach_reference.last.get('measurement_time_s',-math.inf)
                           if policy.approach_reference.active else max(geometry_stamp,support_stamp))
            fresh = (fix is not None and policy.target.confirmed(frame.time_s) and fix['time_s']>=self.observe_since
                     and range_stamp>=self.observe_since)
            policy.status = 'v3_frontal_verify_before_stage3'
            if not stopped or frame.time_s-self.observe_since<.3 or not fresh:
                return np.zeros(2)
            curve = projected_entry(pose, current, policy.selected_standoff, policy.v3)
            if (curve is None or np.linalg.norm(curve[-1,:2]-curve[0,:2])>policy.v3['maximum_exit_distance_m'] or not straight_clear(policy.checker, curve, policy.v3['entry_tracking_margin_m'])):
                self.failures.add(tuple(np.round(handover, 5)))
                policy.entry_replans += 1
                if policy.entry_replans>=policy.v3['maximum_entry_replans']:
                    policy.terminal = True;policy.status = 'v3_entry_replan_budget_exhausted'
                else:
                    self.failed = None;self._state(policy, 'select')
                return np.zeros(2)
            policy.dock_plan = DockPlan.make(policy.odometry.anchor_id, pose, pose, curve,
                                            fix['sequence'], fix['time_s'])
            policy.travel_history.freeze(policy.odometry, pose, frame.time_s, getattr(frame, 'sequence', -1))
            policy.follower = StraightFollower(curve);policy.entry_committed = True
            policy.executed_entry = [pose.tolist()];policy.entry_target_checked_sequence = None
            policy.entry_selection_diagnostic = dict(result='stage2_full_pose_straight_entry_committed',
                source_sequence=fix['sequence'], standoff_m=policy.selected_standoff, endpoint=curve[-1].tolist(),
                reference_sources=self.reference_sources, stage2_pose_error=self.last['pose_error'])
            self.last.update(commit_time_s=frame.time_s, stop_time_s=self.observe_since,
                             fresh_semantic_s=fix['time_s'], fresh_range_s=range_stamp,
                             straight_entry_length_m=float(np.linalg.norm(curve[-1,:2]-curve[0,:2])))
            policy.stage = 3;policy.phase = 'entry';self.state = 'committed'
            policy.status = 'v3_frontal_handover_complete'
            return np.zeros(2)
        return np.zeros(2)

    def diagnostics(self):
        return dict(self.last, state=self.state, active=self.active, view_attempts=self.view_attempts,
                    geometry_reference_time_s=self.reference_time, full_pose_required=True,
                    entry_heading_owned_by_stage2=True, writes_free_map=False)
