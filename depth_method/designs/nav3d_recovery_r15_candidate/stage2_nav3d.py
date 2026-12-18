"""Integrated stage-2 graph mapping, body-aware search and active observation."""
from copy import deepcopy
import json
import math
import hashlib
import time
from pathlib import Path
import numpy as np

from .full36 import Full36Policy, load_full36
from .navigation import FemtoReceiver
from .stage2_slam import KeyframeSLAM
from .stage2_evidence import PersistentEvidenceMap
from .stage2_evidence import DepthSource
from .stage2_body import LayeredBodyChecker
from .stage2_lattice import BodyLatticePlanner, route_waypoint
from .stage2_views3d import ObservationPlanner
from .stage2_observability import LocalizationViewModel
from .stage2_docking3d import AnchoredSurfaceTracker, DockingCandidates
from rgbdnav.planning import advance, wrap
from rgbnav.motion_lease import leased_motion_safe


def load_nav3d(path=None):
    config = deepcopy(load_full36())
    path = Path(path) if path else Path(__file__).resolve().parents[1]/'config/femto_stage2_nav3d_v4.json'
    settings = json.loads(path.read_text())
    for key in ['unknown_traversable','reverse_allowed','predicted_visibility_writes_map',
                'map_clearing_recovery','lidar_used']:
        if settings[key]:
            raise ValueError('Unregistered sensor, evidence or movement condition: '+key)
    if settings['docking']['standoff_reference'] != 'registered_full_body_front':
        raise ValueError('A new docking-distance definition requires a separate evaluation protocol')
    if settings.get('exact_start_prior_intersections') and settings.get('start_prior_z_bounds_m') != [.05,1.15]:
        raise ValueError('Clipped certificates must retain the original start-prior height bounds')
    if any(settings.get('localization_views',{}).get(name,False) for name in
           ['prediction_writes_free_space','prediction_changes_localization_acceptance']):
        raise ValueError('View predictions cannot authorize free space or localization')
    search = settings['search']
    if (not search['linear_speeds_m_s'] or
            any(not 0 < v <= .12 for v in search['linear_speeds_m_s']) or
            any(not abs(w) <= .4 for w in search['angular_rates_rad_s']) or
            not 0 < search['turn_rate_rad_s'] <= .4):
        raise ValueError('Search primitives exceed the forward stage-2 motion contract')
    for name in ['xy_key_m','yaw_key_rad','primitive_s','soft_wall_budget_s','horizon_m',
                 'sweep_translation_step_m','sweep_yaw_step_rad']:
        if not math.isfinite(search[name]) or search[name] <= 0:
            raise ValueError('Invalid search parameter: '+name)
    if not 0 < settings['views']['translation_speed_m_s'] <= .12:
        raise ValueError('Invalid observation translation speed')
    if any(not .12 <= value <= .18 for value in settings['docking']['standoffs_m']):
        raise ValueError('Docking candidates exceed the registered nearfield distance range')
    config['development']['stage2_navigation'] = settings
    return config


class Nav3DReceiver(FemtoReceiver):
    """Revision-specific adapter; retain the original lease and actuator checks."""
    def offer(self, packet, receiver_time_s):
        revision = self.config['development']['stage2_navigation']['revision']
        if packet.get('method_revision') != revision or packet.get('policy_revision') != revision:
            return False
        try:
            command = np.asarray(packet['command_vw'],float)
            if (command.shape != (2,) or not np.isfinite(command).all() or
                    packet['stage'] in (2,3) and
                    not (0 <= command[0] <= .12 and abs(command[1]) <= .4)):
                return False
        except (KeyError,TypeError,ValueError):
            return False
        return super().offer(dict(packet,method_revision='rgbd-femto-dev-v1'),receiver_time_s)


class Nav3DPolicy(Full36Policy):
    def __init__(self, config, category, detector=None, peek_side=0):
        super().__init__(config,category,detector,peek_side)
        self.settings = config['development']['stage2_navigation']
        self.odometry = KeyframeSLAM(config,self.adapter)
        self.grid = PersistentEvidenceMap(config,self.odometry)
        self.checker = LayeredBodyChecker(self.grid)
        self.body_planner = BodyLatticePlanner(config)
        self.observation_planner = ObservationPlanner(config)
        self.docking_candidates = DockingCandidates(config)
        self.target = AnchoredSurfaceTracker(config,category,self.adapter,self.odometry)
        self.target.endpoint_obstacle_count = lambda q:len(self.checker.assess(q,refine=False)['occupied_xyz'])
        self.current_applied = np.zeros(2)
        self.prior_source = None
        self.restore_metadata = None
        self._reset_navigation()

    def _reset_navigation(self):
        self.route = None
        self.route_time = -math.inf
        self.route_goal = None
        self.view = None
        self.view_count = 0
        self.view_total_s = 0.
        self.visited_views = []
        self.last_view_pose = None
        self.last_progress_pose = None
        self.last_progress_s = None
        self.zero_since = None
        self.stage2_failure = None
        self.goal_assessment = dict(status='unobserved',source_sequence=None)
        self.action_audit = {}
        self.blocker = None
        self.observation_effect = None
        self.diagnostic_view_count = 0
        self.next_optional_observation_s = -math.inf
        self.require_lateral_baseline = False
        self.pending_observation = None
        self.unproductive_probes = None
        self.exploration_departure = None
        self.exploration_corridors = []
        self.exploration_heading_cursor = 0
        self.observation_planner.search_origin = None
        self.observation_planner.search_attempts = {}
        self.localization_view_diagnostics = None
        self.localization_prediction_cache = None
        self.initial_target_view_prepared = False
        self.initial_target_yaw = None
        self.last_geometry_epoch = self.grid.geometry_epoch

    def set_goal(self, category):
        super().set_goal(category)
        self.target = AnchoredSurfaceTracker(self.config,category,self.adapter,self.odometry)
        self.target.endpoint_obstacle_count = lambda q:len(self.checker.assess(q,refine=False)['occupied_xyz'])
        self._reset_navigation()

    def assess_goal(self):
        self.goal_assessment,_ = self.docking_candidates.assess(self.target,self.checker,self.grid.current_pose)
        return self.goal_assessment

    def _gate(self, pose, command, duration=.4):
        command = np.asarray(command,float)
        if (command.shape != (2,) or not np.isfinite(command).all() or command[0] < 0 or
                command[0] > .120001 or abs(command[1]) > .400001 or not command.any()):
            return False
        valid,report = self.checker.motion(pose,command,duration,details=True)
        if not valid:
            self.blocker = self.checker.diagnostic(report)
            return False
        if not leased_motion_safe(self.checker,pose,self.current_applied,command):
            self.blocker = self.checker.diagnostic()
            return False
        return True

    def _toward(self, pose, goal, speed=.12):
        delta = goal[:2]-pose[:2]
        distance = np.linalg.norm(delta)
        bearing = math.atan2(delta[1],delta[0]) if distance > .015 else goal[2]
        error = wrap(bearing-pose[2])
        commands = []
        if distance > .015 and abs(error) < .8:
            for v in [min(speed,max(.015,distance*.8)),min(speed,.06),.025]:
                for w in [float(np.clip(error*1.5,-.4,.4)),0.,.3,-.3]:
                    commands.append(np.array([v,w]))
        if abs(error) > .015:
            commands.append(np.array([0.,float(np.clip(error*1.5,-.3,.3))]))
        commands.sort(key=lambda cmd:np.linalg.norm(advance(pose,cmd,.4)[:2]-goal[:2])+
                      .08*abs(wrap(bearing-advance(pose,cmd,.4)[2])))
        for command in commands:
            if self._gate(pose,command):
                return command
        return None

    def _exploration_goals(self, pose):
        # Geometric hypotheses, without requiring a flattened free column.
        # The lattice is the only route feasibility test.
        options = []
        for turn in [0.,.55,-.55,1.1,-1.1]:
            yaw = wrap(pose[2]+turn)
            goal = np.array([pose[0]+.9*math.cos(yaw),pose[1]+.9*math.sin(yaw),yaw])
            probes = self.observation_planner.probes(self.checker,None,pose,goal)
            options.append((len(probes)-2*abs(turn),goal))
        return [goal for _,goal in sorted(options,key=lambda x:x[0],reverse=True)]

    def _certified_exploration_goal(self, pose):
        """Prefer a measured body corridor over the largest blind region.

        All tested departures turn in place, then move forward. They are
        hypotheses until every body sweep passes; no projected column or
        predicted visibility grants motion. The selected goal persists across
        replanning, instead of rotating with each new camera heading.
        """
        p = self.settings.get('exploration_corridors')
        if not p:
            return None
        state = self.exploration_departure
        if state is not None:
            goal = self.odometry.source_pose(state['anchor_id'],state['goal'])
            if np.linalg.norm(goal[:2]-pose[:2]) > p['goal_reached_m']:
                return goal
        began = time.monotonic()
        localization = self._localization_view_model()
        best = None
        records = []
        angles = p['angles_rad']
        if p.get('fair_heading_search',False) and len(angles)>1:
            cursor = getattr(self,'exploration_heading_cursor',0) % (len(angles)-1)
            tail = angles[1:]
            angles = [angles[0]]+tail[cursor:]+tail[:cursor]
        visited_xy = np.empty((0,2))
        if p.get('visited_position_penalty_m',0) and self.grid.sources:
            selected_sources = self.grid.sources[::5]+self.grid.sources[-1:]
            visited_xy = np.asarray([self.odometry.source_pose(s.anchor_id,s.odom_pose)[:2]
                                     for s in selected_sources])
        considered_alternatives = 0
        for turn in angles:
            if records and time.monotonic()-began >= p['soft_search_budget_s']:
                break
            turn_command = [0.,math.copysign(.25,turn)]
            considered_alternatives += int(bool(turn))
            safe = not turn or self.checker.motion(pose,turn_command,abs(turn)/.25)
            cursor = pose.copy()
            cursor[2] = wrap(cursor[2]+turn)
            extent = 0.
            if safe:
                for _ in range(int(p['maximum_distance_m']/p['distance_step_m'])):
                    if not self.checker.motion(cursor,[.12,0.],p['distance_step_m']/.12):
                        break
                    cursor = advance(cursor,[.12,0.],p['distance_step_m']/.12)
                    extent += p['distance_step_m']
            record = dict(turn_rad=turn,turn_certified=bool(safe),certified_forward_distance_m=extent,
                          localization_model_available=localization is not None and localization.available)
            records.append(record)
            if extent < p['minimum_distance_m']:
                continue
            for fraction in p.get('goal_length_fractions',[1.]):
                length = extent*p['endpoint_fraction']*fraction
                if length < p.get('minimum_goal_distance_m',0.):
                    continue
                commands = ([(turn_command,abs(turn)/.25)] if turn else [])+[
                    ([.12,0.],length/.12)]
                support = (localization.path_support(pose,commands,p.get('localization_yaw_reserve_rad',0.))
                           if localization is not None else 1.)
                record['predicted_localization_support'] = support if record['localization_model_available'] else None
                if localization is not None and localization.available and support<localization.settings['minimum_support']:
                    continue
                score = length-p['turn_cost_m_per_rad']*abs(turn)+p.get('localization_score_weight_m',0.)*support
                candidate_xy = pose[:2]+length*np.array([math.cos(cursor[2]),math.sin(cursor[2])])
                if len(visited_xy):
                    nearest = float(np.linalg.norm(visited_xy-candidate_xy,axis=1).min())
                    revisit = max(0.,1-nearest/p.get('visited_position_radius_m',.25))
                    score -= p.get('visited_position_penalty_m',0)*revisit
                    record.update(nearest_previous_position_m=nearest,revisit_penalty_m=
                                  p.get('visited_position_penalty_m',0)*revisit)
                record.update(selected_goal_distance_m=length,score=score)
                if best is None or score>best[0]:
                    goal = pose.copy()
                    goal[2] = wrap(pose[2]+turn)
                    goal[:2] += length*np.array([math.cos(goal[2]),math.sin(goal[2])])
                    best = score,goal
                break
        self.exploration_corridors = records
        if p.get('fair_heading_search',False) and len(p['angles_rad'])>1:
            self.exploration_heading_cursor = (getattr(self,'exploration_heading_cursor',0)+
                max(1,considered_alternatives)) % (len(p['angles_rad'])-1)
        self.exploration_departure = (None if best is None else
            dict(anchor_id=self.odometry.anchor_id,goal=best[1].tolist()))
        return None if best is None else best[1]

    def _localization_view_model(self):
        settings = self.settings.get('localization_views',{})
        if not settings.get('enabled',False):
            return None
        if self.localization_prediction_cache is not None and self.localization_prediction_cache[0]==self.grid.revision:
            return self.localization_prediction_cache[1]
        model = LocalizationViewModel(self.grid,self.odometry,self.adapter,settings)
        self.localization_prediction_cache = self.grid.revision,model
        self.localization_view_diagnostics = dict(available=model.available,source_keyframes=model.sources,
            normal_samples=len(model.cloud),historical_feature_points=len(model.features),
            last_source_sequence=model.last_source_sequence,map_revision=self.grid.revision,
            prediction_only=True,localization_acceptance_unchanged=True,free_space_authority=False)
        return model

    def _certified_incremental_prefix(self, pose, goal):
        """Bridge lattice quantization with a separately leased small step.

        A rejected 4.5 cm lattice edge says nothing about a 3--10 mm prefix.
        This never certifies the rest of the route or enters an unknown voxel.
        """
        settings = self.settings.get('fine_recovery')
        if not settings or goal is None:
            return None
        pose,goal = np.asarray(pose),np.asarray(goal)
        delta = goal[:2]-pose[:2]
        distance = np.linalg.norm(delta)
        if distance <= .015:
            return None
        bearing = math.atan2(delta[1],delta[0])
        if abs(wrap(bearing-pose[2])) >= .8:
            return None
        def cost(q):
            return np.linalg.norm(q[:2]-goal[:2])+.05*abs(wrap(bearing-q[2]))
        before = cost(pose)
        commands = [np.array([v,w]) for v in settings['linear_speeds_m_s']
                    for w in settings['angular_rates_rad_s']]
        commands.sort(key=lambda c:cost(advance(pose,c,settings['sweep_s'])))
        for command in commands:
            if (cost(advance(pose,command,settings['sweep_s'])) < before-1e-5 and
                    self._gate(pose,command,duration=settings['sweep_s'])):
                return command
        return None

    def _begin_observation(self, frame, pose, stopped, goal, reason, fallback=None):
        p = self.settings['views']
        # A distant evidence boundary is a reason to look for a better view,
        # not a veto on an independently certified short step and its brakes.
        if fallback is not None and frame.time_s < self.next_optional_observation_s:
            self.status = 'nav3d_certified_short_prefix'
            return fallback
        if self.view_count >= p['maximum_views'] or self.view_total_s >= p['total_budget_s']:
            if fallback is not None:
                self.status = 'nav3d_certified_short_prefix'
                return fallback
            self.stage2_failure = 'nav3d_observation_budget_exhausted'
            self.status = self.stage2_failure
            return np.zeros(2)
        root_blocker = self.blocker
        # The approach standoff may be reached while the actual docking body
        # still lacks depth. A complete approach route has no route blocker;
        # it must not erase the endpoint's real unknown volume.
        endpoint = self.goal_assessment.get('missing_volume',{}) if (
            self.goal_assessment.get('status')=='pending_depth_evidence') else {}
        route_missing = [] if root_blocker is None else root_blocker.get('missing_xyz',[])
        endpoint_missing = endpoint.get('missing_xyz',[])
        if endpoint_missing:
            root_blocker = dict(endpoint if not route_missing else root_blocker)
            combined = np.concatenate((np.asarray(route_missing,float).reshape(-1,3),
                                       np.asarray(endpoint_missing,float).reshape(-1,3)))
            combined = np.unique(combined,axis=0)
            root_blocker.update(missing_xyz=combined.tolist(),missing_xyz_count=len(combined),
                observation_volume_source='actual_route_and_docking_endpoint_queries' if route_missing else
                'actual_docking_endpoint_query')
        if root_blocker is not None and root_blocker.get('missing_xyz'):
            probes = self.observation_planner.probes(self.checker,root_blocker,pose,goal)
        elif self.require_lateral_baseline and self.unproductive_probes is not None and len(self.unproductive_probes):
            probes = self.unproductive_probes
        else:
            probes = self.observation_planner.probes(self.checker,root_blocker,pose,goal)
        # Coarse rejected boxes can contain already proved fine samples.
        # Looking at those again is not evidence gain; occupied volume is a
        # path-planning obstacle, not an unknown space to clear by looking.
        probes = np.asarray(probes,float).reshape(-1,3)
        occupied = self.grid.evidence_summary(probes)['occupied']
        probes = probes[~occupied & ~self._measured_probe_free(probes)]
        diagnostic = fallback is None and self.diagnostic_view_count < p.get('maximum_diagnostic_views',2)
        choice = self.observation_planner.select(self.checker,pose,probes,self.visited_views,self._gate,
            allow_diagnostic=diagnostic,minimum_lateral_baseline_m=(
                p.get('minimum_lateral_baseline_after_unproductive_m',0.) if self.require_lateral_baseline else 0.),
            localization_model=self._localization_view_model())
        self.blocker = root_blocker
        if choice is None:
            if fallback is not None:
                self.next_optional_observation_s = frame.time_s+p.get('optional_retry_s',1.)
            self.status = ('nav3d_certified_short_prefix' if fallback is not None else
                           'nav3d_observation_'+self.observation_planner.last_search['reason'])
            if fallback is not None:
                return fallback
            return np.zeros(2)
        if not stopped:
            self.status = 'nav3d_brake_before_observation'
            return np.zeros(2)
        return self._activate_observation(frame,pose,stopped,choice,reason)

    def _activate_observation(self, frame, pose, stopped, choice, reason):
        probes = np.asarray(choice['probes'],float).reshape(-1,3)
        choice.update(started=frame.time_s,reason=reason,edge_start=pose.tolist(),
                      observed_sequences=[],initial_free=self._measured_probe_free(probes).tolist(),
                      initial_occupied=self.grid.evidence_summary(probes)['occupied'].tolist())
        context = np.asarray(choice.get('context_probes',[]),float).reshape(-1,3)
        choice['initial_context_free'] = self._measured_probe_free(context).tolist()
        choice['initial_context_occupied'] = self.grid.evidence_summary(context)['occupied'].tolist()
        if choice['commands']:
            first = choice['commands'][0]
            choice['edge_goal'] = advance(pose,first['vw'],first['duration_s']).tolist()
        else:
            choice.update(mode='observe',until=frame.time_s+self.settings['views']['hold_s'])
        choice['anchor_id'] = self.odometry.anchor_id
        self.view = choice
        self.view_count += 1
        self.diagnostic_view_count += int(choice.get('diagnostic_only',False))
        self.visited_views.append(np.asarray(choice['pose']))
        return self._execute_observation(frame,pose,stopped)

    def _resume_observation(self, frame, pose, stopped):
        """Recheck a pending yaw using NEW depth; never execute its hypothesis."""
        pending = self.pending_observation
        p = self.settings['views']
        if self.view_count >= p['maximum_views'] or self.view_total_s >= p['total_budget_s']:
            self.stage2_failure = 'nav3d_observation_budget_exhausted'
            self.status = self.stage2_failure
            return np.zeros(2)
        if not stopped:
            self.status = 'nav3d_brake_before_observation_continuation'
            return np.zeros(2)
        ultimate = self.odometry.source_pose(pending['anchor_id'],pending['ultimate_hypothesis_pose'])
        error = wrap(ultimate[2]-pose[2])
        if abs(error) <= p['yaw_tolerance_rad']:
            self.pending_observation = None
            self.require_lateral_baseline = False
            return None
        for amount in dict.fromkeys([abs(error),min(abs(error),.8),.4,.2,.1,.06]):
            if amount > abs(error)+1e-9:
                continue
            command = np.array([0.,math.copysign(.25,error)])
            if not self.checker.motion(pose,command,amount/.25) or not self._gate(pose,command):
                continue
            q = advance(pose,command,amount/.25)
            choice = dict(pose=q.tolist(),commands=[dict(vw=command.tolist(),duration_s=amount/.25)],
                mode='move',edge=0,probes=pending['probes'],context_probes=pending.get('context_probes',[]),
                predicted_gain=pending['predicted_gain'],preparatory=amount<abs(error)-1e-9,
                ultimate_hypothesis_pose=ultimate.tolist(),ultimate_view_certified=amount>=abs(error)-1e-9,
                continuation=True,diagnostic_only=False)
            self.pending_observation = None
            return self._activate_observation(frame,pose,stopped,choice,'measured_prefix_continuation')
        self.pending_observation = None
        self.require_lateral_baseline = True
        self.unproductive_probes = np.asarray(pending['probes'],float).reshape(-1,3)
        return self._begin_observation(frame,pose,stopped,None,'continuation_still_unobserved')

    def _measured_probe_free(self, probes):
        probes = np.asarray(probes,float).reshape(-1,3)
        summary = self.grid.evidence_summary(probes)
        result = summary['free'].copy()
        pending = summary['inside'] & ~summary['occupied'] & ~result
        if pending.any():
            g = self.grid
            xy,z = g.resolution/4,g.z_resolution/2
            keys = np.column_stack((np.floor((probes[pending,:2]-g.origin)/xy),
                                    np.floor((probes[pending,2]-g.p['z_min_m'])/z))).astype(int)
            centers = np.column_stack((g.origin+(keys[:,:2]+.5)*xy,
                                       g.p['z_min_m']+(keys[:,2]+.5)*z))
            result[pending] = g.fine_certified(keys,centers)
        return result

    def _finish_view(self, frame, status):
        state = self.view
        self.view_total_s += frame.time_s-state['started']
        probes = np.asarray(state['probes']).reshape(-1,3)
        current = self._measured_probe_free(probes)
        initial = np.asarray(state['initial_free'],bool)
        context = np.asarray(state.get('context_probes',[]),float).reshape(-1,3)
        current_context = self._measured_probe_free(context)
        initial_context = np.asarray(state.get('initial_context_free',[]),bool)
        occupied = self.grid.evidence_summary(probes)['occupied']
        new_occupied = occupied & ~np.asarray(state.get('initial_occupied',occupied),bool)
        context_occupied = self.grid.evidence_summary(context)['occupied']
        new_context_occupied = context_occupied & ~np.asarray(state.get('initial_context_occupied',context_occupied),bool)
        self.observation_effect = dict(status=status,newly_free_blocker_samples=int((current & ~initial).sum()),
            newly_free_context_samples=int((current_context & ~initial_context).sum()),
            newly_occupied_blocker_samples=int(new_occupied.sum()),
            newly_occupied_context_samples=int(new_context_occupied.sum()),
            predicted_gain=state['predicted_gain'],source_sequences=state['observed_sequences'],
            predicted_gain_is_measurement=False,
            geometry_revalidated_hold=state.get('geometry_revalidated_hold',False),
            sample_proof='measured_coarse_or_full_fine_voxel_depth_only')
        gained = ((current & ~initial).any() or (current_context & ~initial_context).any() or
                  new_occupied.any() or new_context_occupied.any())
        if gained or status == 'nav3d_measured_observation_complete_replan':
            self.require_lateral_baseline = not gained
            self.unproductive_probes = probes.copy() if not gained else None
        if state.get('preparatory') and status == 'nav3d_measured_observation_complete_replan':
            self.pending_observation = {k:state[k] for k in
                ['anchor_id','ultimate_hypothesis_pose','probes','predicted_gain','context_probes']}
            self.require_lateral_baseline = False
        self.observation_effect['preparatory_prefix_only'] = bool(state.get('preparatory'))
        self.observation_effect['ultimate_view_executed'] = (not bool(state.get('preparatory')) and
            status == 'nav3d_measured_observation_complete_replan')
        self.view = None
        self.route = None
        self.route_time = -math.inf
        self.status = status
        return np.zeros(2)

    def _execute_observation(self, frame, pose, stopped):
        state = self.view
        p = self.settings['views']
        if self.view_total_s+frame.time_s-state['started'] >= p['total_budget_s']:
            self.stage2_failure = 'nav3d_observation_total_budget_exhausted'
            return self._finish_view(frame,self.stage2_failure)
        if frame.time_s-state['started'] > p['one_view_budget_s']:
            return self._finish_view(frame,'nav3d_observation_timeout')
        if state['mode'] == 'move':
            goal = np.asarray(state['edge_goal'])
            distance = np.linalg.norm(pose[:2]-goal[:2])
            angle = abs(wrap(pose[2]-goal[2]))
            pure_turn = state['commands'][state['edge']]['vw'][0] == 0
            if distance <= p['position_tolerance_m']:
                state['edge_position_reached'] = True
            turning = pure_turn or state.get('edge_position_reached',False)
            if turning:
                # A pure turn has a yaw target, not a bearing back to its XY
                # anchor. Small measured slip must not reverse that target.
                # Re-certify the remaining turn at the actual current XY.
                state['rotation_goal_position_error_m'] = float(distance)
                if pure_turn:
                    state['measured_rotation_drift_m'] = float(distance)
                if distance > p.get('rotation_position_drift_m',.03):
                    if pure_turn and p.get('hold_and_reanchor_turn_after_drift',False):
                        # Keep the yaw and the remaining path. Stop for fresh
                        # depth before reanchoring this turn at measured XY;
                        # neither the time budget nor the safety proof resets.
                        state.update(mode='observe',until=frame.time_s+p['hold_s'],
                                     observed_sequences=[],reanchor_turn_after_hold=True)
                        self.status = 'nav3d_rotation_drift_stopped_depth_recheck'
                        return np.zeros(2)
                    return self._finish_view(frame,'nav3d_observation_rotation_drift_replan')
                if angle > p['yaw_tolerance_rad']:
                    error = wrap(goal[2]-pose[2])
                    command = np.array([0.,math.copysign(min(.25,max(.04,abs(error)*1.5)),error)])
                    model = self._localization_view_model()
                    if (model is not None and model.available and
                            model.path_support(pose,[(command,angle/abs(command[1]))])<model.settings['minimum_support']):
                        return self._finish_view(frame,'nav3d_observation_predicted_localization_gap_replan')
                    if (not self.checker.motion(pose,command,angle/abs(command[1])) or
                            not self._gate(pose,command)):
                        return self._finish_view(frame,'nav3d_observation_path_changed')
                    self.status = 'nav3d_certified_observation_motion'
                    return command
            elif distance > p['position_tolerance_m'] or angle > p['yaw_tolerance_rad']:
                command = self._toward(pose,goal,speed=p['translation_speed_m_s'])
                if command is None:
                    return self._finish_view(frame,'nav3d_observation_path_changed')
                self.status = 'nav3d_certified_observation_motion'
                return command
            if not stopped:
                self.status = 'nav3d_observation_edge_brake'
                return np.zeros(2)
            state['edge'] += 1
            state.pop('edge_position_reached',None)
            state.pop('measured_rotation_drift_m',None)
            state.pop('rotation_goal_position_error_m',None)
            if state['edge'] < len(state['commands']):
                edge = state['commands'][state['edge']]
                state['edge_start'] = pose.tolist()
                state['edge_goal'] = advance(pose,edge['vw'],edge['duration_s']).tolist()
                return np.zeros(2)
            state['mode'] = 'observe'
            state['until'] = frame.time_s+p['hold_s']
        if stopped:
            state['observed_sequences'].append(int(frame.sequence))
        self.status = 'nav3d_stopped_depth_observation'
        if frame.time_s >= state['until'] and len(set(state['observed_sequences'])) >= p['minimum_new_frames']:
            self.last_view_pose = pose.copy()
            if state.pop('reanchor_turn_after_hold',False):
                state['edge_goal'][:2] = pose[:2].tolist()
                state.update(mode='move',edge_start=pose.tolist(),observed_sequences=[])
                state.pop('edge_position_reached',None)
                self.status = 'nav3d_turn_yaw_retained_after_measured_stop'
                return np.zeros(2)
            return self._finish_view(frame,'nav3d_measured_observation_complete_replan')
        return np.zeros(2)

    def _travel(self, frame, pose, stopped):
        if self.last_progress_s is None:
            self.last_progress_s = frame.time_s
            self.last_progress_pose = pose.copy()
            self.last_view_pose = pose.copy()
        if np.linalg.norm(pose[:2]-self.last_progress_pose[:2]) >= .05:
            self.last_progress_pose = pose.copy()
            self.last_progress_s = frame.time_s
        if frame.time_s-self.last_progress_s > self.settings['no_translation_timeout_s']:
            self.stage2_failure = 'nav3d_no_translation_progress'
        if self.stage2_failure:
            self.status = self.stage2_failure
            self.terminal = True
            return np.zeros(2)
        if self.view is not None:
            return self._execute_observation(frame,pose,stopped)
        if self.pending_observation is not None:
            command = self._resume_observation(frame,pose,stopped)
            if command is not None:
                return command
        assessment,goal = self.docking_candidates.assess(self.target,self.checker,pose)
        self.goal_assessment = assessment
        remembered = (self.target.complete_anchor and self.target.fix is not None and
            0 <= frame.time_s-self.target.fix['time_s'] < self.settings['docking']['target_memory_s'])
        role = 'exploration'
        if remembered and assessment['status'] == 'certified_endpoint':
            role = 'target_approach'
            if (np.linalg.norm(goal[:2]-pose[:2]) <= self.close['approach_handover_m'] and
                    self.checker.assess(pose)['valid']):
                # The endpoint and the final connector must both be supported.
                connector = self.body_planner.route(self.checker,pose,goal,max_expansions=100)
                if connector['complete']:
                    self.route = connector
                    self.status = 'nav3d_brake_for_alignment_handover'
                    if stopped:
                        self.stage = 3
                        self.status = 'nav3d_certified_alignment_handover'
                    return np.zeros(2)
        elif remembered and assessment['status'] in ('pending_depth_evidence','rejected_obstacle','rejected_map_boundary'):
            goal = goal.copy()
            goal[:2] += self.target.fix['normal']*self.settings['docking']['observation_standoff_extra_m']
            role = 'target_observation_approach'
        else:
            goal = None
        if self.require_lateral_baseline and not (
                role=='target_approach' and self.settings.get('prefer_certified_target_progress',False)):
            return self._begin_observation(frame,pose,stopped,goal,'measured_view_requires_lateral_baseline')
        if goal is None:
            departure = self._certified_exploration_goal(pose)
            if departure is not None:
                goal = departure
                error = wrap(goal[2]-pose[2])
                if (not self.exploration_departure.get('heading_prepared',False) and
                        abs(error) > self.settings['exploration_corridors']['heading_tolerance_rad']):
                    command = np.array([0.,math.copysign(.25,error)])
                    model = self._localization_view_model()
                    if (model is not None and model.available and
                            model.path_support(pose,[(command,abs(error)/.25)])<model.settings['minimum_support']):
                        self.exploration_departure = None
                        self.route = None
                        self.status = 'nav3d_exploration_localization_support_changed'
                        return np.zeros(2)
                    if (self.checker.motion(pose,command,abs(error)/.25) and self._gate(pose,command)):
                        self.status = 'nav3d_face_certified_exploration_corridor'
                        return command
                    return self._begin_observation(frame,pose,stopped,goal,'exploration_departure_turn_changed')
                self.exploration_departure['heading_prepared'] = True
        if (remembered and goal is not None and not self.initial_target_view_prepared and
                self.settings.get('face_remembered_target_once',False) and 'center' in self.target.fix):
            if self.initial_target_yaw is None:
                delta = np.asarray(self.target.fix['center'])[:2]-pose[:2]
                self.initial_target_yaw = math.atan2(delta[1],delta[0])
            error = wrap(self.initial_target_yaw-pose[2])
            if abs(error) <= self.settings.get('initial_target_view_cone_rad',.45):
                self.initial_target_view_prepared = True
            else:
                command = np.array([0.,math.copysign(.25,error)])
                if (self.checker.motion(pose,command,abs(error)/.25) and self._gate(pose,command)):
                    self.status = 'nav3d_face_remembered_target_for_reobservation'
                    return command
        goals = [goal] if goal is not None else self._exploration_goals(pose)
        if (self.route is None or frame.time_s-self.route_time >= self.settings['replan_period_s'] or
                self.route_goal is None or goal is not None and np.linalg.norm(goal[:2]-self.route_goal[:2]) > .10):
            self.route = None
            for candidate in goals[:3]:
                trial = self.body_planner.route(self.checker,pose,candidate,
                    require_yaw=role in ('target_approach','target_observation_approach'))
                if self.route is None or trial['progress_m'] > self.route['progress_m']:
                    self.route = trial
                    self.route_goal = candidate.copy()
                if trial['complete'] or trial['progress_m'] >= .10:
                    break
            self.route_time = frame.time_s
        self.action_audit = dict(assessment,route_certified=bool(self.route and self.route['complete'] and
                                self.route['map_revision'] == self.grid.revision),
                                route_map_revision=None if self.route is None else self.route['map_revision'])
        waypoint = route_waypoint(self.route,pose)
        if waypoint is None:
            command = self._certified_incremental_prefix(pose,self.route_goal)
            if command is not None:
                self.status = 'nav3d_certified_incremental_prefix'
                return command
            self.blocker = None if self.route is None else self.route['blocker']
            return self._begin_observation(frame,pose,stopped,self.route_goal,'route_evidence_boundary')
        command = self._toward(pose,waypoint)
        if command is None:
            command = self._certified_incremental_prefix(pose,waypoint)
            if command is not None:
                self.status = 'nav3d_certified_incremental_prefix'
                return command
            return self._begin_observation(frame,pose,stopped,self.route_goal,'local_body_sweep_blocked')
        p = self.settings['views']
        if command[0] > 0 and not self.route['complete'] and (
                not self.settings.get('preemptive_views_only_during_exploration',False) or role=='exploration') and self.route['blocker'] is not None:
            # A soft search cutoff is not an evidence boundary. Never ask for
            # depth beyond the selected waypoint: the robot plans to stop or
            # change direction there, not hold this velocity for four seconds.
            remaining = np.linalg.norm(self.route_goal[:2]-pose[:2])
            horizon = min(p['lookahead_s'],remaining/command[0])
            future,report = self.checker.motion(pose,command,horizon,details=True)
            if (not future and report['reason']=='unobserved_new_3d_body_volume' and
                    np.linalg.norm(pose[:2]-self.last_view_pose[:2]) >= p['preemptive_distance_m']):
                self.blocker = self.checker.diagnostic(report)
                return self._begin_observation(frame,pose,stopped,self.route_goal,
                                               'future_sweep_needs_observation',fallback=command)
        self.status = 'nav3d_'+role
        return command

    def _align(self, frame, pose, stopped):
        assessment,_ = self.docking_candidates.assess(self.target,self.checker,pose)
        self.goal_assessment = assessment
        if assessment['status'] != 'certified_endpoint':
            self.stage = 2
            self.arrival_frames = []
            self.route = None
            self.status = 'nav3d_endpoint_changed_replan'
            return np.zeros(2)
        return super()._align(frame,pose,stopped)

    def step_native(self, frame, applied_vw=(0.,0.)):
        """Localize, map, semantic-update, decide, then certify in that order."""
        applied = np.asarray(applied_vw,float)
        if applied.shape != (2,) or not np.isfinite(applied).all():
            raise ValueError('Invalid receiver actuator feedback')
        self.current_applied = applied
        self.native_frame = frame.validate(self.config)
        if self.restore_metadata is not None:
            saved = self.restore_metadata
            elapsed = max(0.,time.time()-saved['saved_wall_unix_s'])
            offset = frame.time_s-saved['saved_observation_time_s']-elapsed
            for source in self.grid.sources:
                source.time_s += offset
            for keyframe in self.odometry.keyframes:
                keyframe.time_s += offset
            self.restore_metadata = None
        self.odometry.native_frame = frame
        self.odometry.suspend_loop_closure = bool(
            self.settings.get('defer_normal_loops_during_observation_motion',False) and
            self.view is not None and self.view.get('mode')=='move')
        self.odometry.stationary_rotation = self.stage == 1 and self.config['development']['startup']['constrain_pose_to_stationary_rgbd_yaw']
        aligned = self.adapter.aligned_depth_grid(frame)
        tracking = self.odometry.step(aligned)
        if self.started is None:
            self.started = frame.time_s
        command = np.zeros(2)
        if not self.terminal and tracking.tracked:
            pose = tracking.pose
            stopped = bool(np.max(abs(applied)) < .005)
            if self.previous_pose is not None and not self.odometry.relocalized:
                dt = frame.time_s-self.previous_time
                moved = np.linalg.norm(pose[:2]-self.previous_pose[:2])
                turned = abs(wrap(pose[2]-self.previous_pose[2]))
                stopped = bool(moved/dt <= self.config['startup']['stopped_linear_m_s'] and
                    turned/dt <= self.config['startup']['stopped_yaw_rad_s'] and
                    abs(applied[0]) <= .005 and abs(applied[1]) <= .02)
                self.total_translation += moved
            self.previous_pose,self.previous_time = pose.copy(),frame.time_s
            self.grid.integrate(aligned,pose)
            self.coverage.update(aligned,pose,stopped)
            if self.start_prior_anchor is not None and self.odometry.keyframes:
                if self.prior_source is None:
                    self.prior_source = (0,self.odometry.keyframes[0].odom_pose.copy())
                self.checker.anchor = self.odometry.source_pose(*self.prior_source)
                self.start_prior_anchor = self.checker.anchor.copy()
            changed = self.grid.geometry_epoch != self.last_geometry_epoch
            if changed or self.odometry.relocalized:
                if changed:
                    self.target.reanchor()
                keep_hold = (changed and not self.odometry.relocalized and self.view is not None and
                             self.view.get('mode')=='observe' and self.checker.assess(pose)['valid'])
                if self.view is not None and not keep_hold:
                    self.view_total_s += frame.time_s-self.view['started']
                self.route = None
                if keep_hold:
                    self.view['observed_sequences'] = []
                    self.view['until'] = frame.time_s+self.settings['views']['hold_s']
                    self.view['geometry_revalidated_hold'] = True
                else:
                    self.view = None
                self.blocker = None
                self.last_geometry_epoch = self.grid.geometry_epoch
                if self.odometry.relocalized and self.last_progress_pose is not None:
                    # A localization correction is not physical translation
                    # progress and cannot renew the task's progress timeout.
                    self.last_progress_pose = pose.copy()
                if self.odometry.relocalized:
                    self.initial_target_view_prepared = False
                    self.initial_target_yaw = None
                    self.pending_observation = None
                    self.unproductive_probes = None
                    self.exploration_departure = None
            if self.native_detector is not None and frame.time_s-self.last_detection_s >= self.config['perception']['period_s']-1e-8:
                self.target.update_native(frame,pose,self.native_detector.detect(frame,self.category))
                self.last_detection_s = frame.time_s
            if changed or self.odometry.relocalized:
                self.arrival_frames = []
                self.status = 'nav3d_geometry_changed_brake_and_revalidate'
            elif self.stage == 1:
                command = self._startup(aligned,pose,applied,stopped)
            elif self.stage == 2:
                command = self._travel(frame,pose,stopped)
            else:
                command = self._align(aligned,pose,stopped)
            if command[0] < 0:
                raise RuntimeError('Stage-2 navigation has no reverse authority')
            if command.any() and not self._lease_safe(pose,applied,command):
                self.blocker = self.checker.diagnostic()
                command[:] = 0
                self.status = 'nav3d_native_lease_not_certified'
        elif not self.terminal:
            self.status = tracking.reason
            if self.odometry.loss_since is not None and frame.time_s-self.odometry.loss_since >= self.settings['slam']['tracking_loss_limit_s']:
                self.terminal = True
                self.status = 'nav3d_relocalization_failed'
        if self.stage == 1 and frame.time_s-self.started >= self.config['development']['startup']['maximum_s']:
            command[:] = 0
            self.status = 'panorama_timeout'
            self.terminal = True
        if self.stage >= 2 and not self.terminal:
            if command.any():
                self.zero_since = None
            elif self.zero_since is None:
                self.zero_since = frame.time_s
            elif self.view is None and frame.time_s-self.zero_since >= self.settings['zero_command_timeout_s']:
                self.terminal = True
                self.status = 'nav3d_no_certified_progress'
        self.goal_assessment,_ = self.docking_candidates.assess(self.target,self.checker,self.grid.current_pose) if tracking.tracked else (
            dict(status='tracking_unavailable',source_sequence=None),None)
        return dict(method_revision=self.settings['revision'],policy_revision=self.settings['revision'],
            goal_profile=self.settings['revision'],epoch=self.epoch,observation_time_s=frame.time_s,
            implementation_revision=self.settings.get('implementation_revision',self.settings['revision']),
            valid_for_s=self.config['execution']['command_lease_s'],command_vw=command.tolist(),
            receiver_applied_vw=applied.tolist(),
            stage=self.stage,status=self.status,terminal=self.terminal,
            tracking=dict(tracked=tracking.tracked,reason=tracking.reason,inliers=tracking.inliers,
                          depth_residual_m=tracking.depth_residual_m),estimated_pose_se2=tracking.pose.tolist(),
            panorama_fraction=self.coverage.fraction,measured_panorama_rotation_rad=self.panorama.progress,
            stationary_views=self.panorama.views,prior_lease_checks=self.prior_lease_checks,leg=self.leg,
            prior_anchor_se2=None if self.checker.anchor is None else self.checker.anchor.tolist(),
            prior_scope='fixed_start_radius_0p50m_turn_and_departure_not_free_map',
            start_prior_written_to_map=False,continuous_leg_retains_original_start_prior=True,
            map=self.grid.stats,slam=self.odometry.diagnostics(),body_sweep_reason=self.checker.last_reason,
            blocking_volume=self.blocker,stage2_route=self.route,stage2_observation=self.view,
            stage2_observation_count=self.view_count,stage2_observation_elapsed_s=self.view_total_s,
            stage2_observation_search=self.observation_planner.last_search,
            stage2_diagnostic_observation_count=self.diagnostic_view_count,
            stage2_requires_lateral_baseline=self.require_lateral_baseline,
            stage2_pending_observation=self.pending_observation,
            stage2_exploration_departure=self.exploration_departure,
            stage2_exploration_corridors=self.exploration_corridors,
            stage2_localization_view_prediction=self.localization_view_diagnostics,
            initial_target_view_prepared=self.initial_target_view_prepared,
            measured_observation_effect=self.observation_effect,docking_candidate_assessment=self.goal_assessment,
            docking_candidates=self.docking_candidates.last,action_goal_assessment=self.action_audit,
            target_confirmed=self.target.confirmed(frame.time_s),target_identity_anchor=self.target.complete_anchor,
            goal_category=self.category,desired_front_standoff_m=.12,heading_tolerance_rad=.012,
            semantic_detector_enabled=self.native_detector is not None,lidar_used=False,oracle_used=False,
            startup_clearance_prior_enabled=True,route_projection_authorizes_motion=False,
            three_stage_experiment=True,cleared_start_departure_prior=True,
            stationary_pose_constraint_during_startup=self.odometry.stationary_rotation,
            startup_xy_drift_directly_measured=not self.odometry.stationary_rotation,
            cleared_start_prior_queries=self.checker.prior_queries,fine_measured_box_queries=self.grid.fine_queries,
            clipped_start_prior_query_samples=self.checker.clipped_prior_queries,
            fine_certified_boxes=len(self.grid.fine_free))

    def _sensor_fingerprint(self):
        contract = dict(camera=self.config['camera'],robot=self.config['robot'],
                        rgb=self.config['development']['rgb'],depth=self.config['development']['depth'])
        return hashlib.sha256(json.dumps(contract,sort_keys=True).encode()).hexdigest()

    def save_session(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True,exist_ok=False)
        self.odometry.save(folder/'graph.npz')
        self.grid.save_sources(folder/'measured_sources.npz')
        metadata = dict(revision=self.settings['revision'],sensor_fingerprint=self._sensor_fingerprint(),
            saved_wall_unix_s=time.time(),saved_observation_time_s=float(self.grid.time),
            prior_source=None if self.prior_source is None else [self.prior_source[0],self.prior_source[1].tolist()],
            localization_required_on_reopen=True,semantic_confirmation_restored=False,
            saved_source_count=len(self.grid.sources))
        (folder/'session.json').write_text(json.dumps(metadata,indent=2)+'\n')

    def restore_session(self, folder):
        if self.started is not None:
            raise ValueError('Restore is only permitted before the first sensor frame')
        folder = Path(folder)
        metadata = json.loads((folder/'session.json').read_text())
        if metadata['sensor_fingerprint'] != self._sensor_fingerprint():
            raise ValueError('Saved map sensor or body calibration does not match')
        self.odometry.load(folder/'graph.npz')
        with np.load(folder/'measured_sources.npz',allow_pickle=False) as saved:
            for index,(stamp,sequence,anchor,pose,depth) in enumerate(zip(saved['times'],saved['sequences'],
                    saved['anchors'],saved['odom_poses'],saved['depths'])):
                self.grid.sources.append(DepthSource(float(stamp),-index-1,int(anchor),pose.copy(),depth.copy()))
        self.restore_metadata = metadata
        prior = metadata['prior_source']
        if prior is not None:
            self.prior_source = (int(prior[0]),np.asarray(prior[1]))
            self.start_prior_anchor = np.zeros(3)  # re-expressed only after measured relocalization
        self.stage = 2
        self.status = 'saved_graph_requires_measured_relocalization'
