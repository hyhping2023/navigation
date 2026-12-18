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
from .stage2_slam import KeyframeSLAM, compose, inverse, move_points
from .stage2_evidence import PersistentEvidenceMap
from .stage2_evidence import DepthSource
from .stage2_body import LayeredBodyChecker
from .stage2_lattice import BodyLatticePlanner, route_waypoint
from .stage2_views3d import ObservationPlanner
from .stage2_observability import LocalizationViewModel
from .stage2_tasks import ObservationTasks
from .stage2_horizon import horizon_leased_motion_safe
from .stage2_semantic_search import SemanticSearchMemory
from .stage2_bearings import TargetBearingMemory
from .stage2_docking3d import AnchoredSurfaceTracker, DockingCandidates
from rgbdnav.planning import advance, wrap
from rgbnav.motion_lease import leased_motion_safe
from .stage2_motion_limits import stage2_linear_limit
from .stage2_receiver import Nav3DReceiver


def load_nav3d(path=None):
    config = deepcopy(load_full36())
    path = Path(path) if path else Path(__file__).resolve().parents[1]/'config/femto_stage2_nav3d_v5.json'
    settings = json.loads(path.read_text())
    support=settings.get('support_surface_experiment',{})
    if support and (support.get('enabled') is not True or support.get('revision')!='measured-support-face-selection-v1' or
            not .03<=support.get('minimum_vertical_span_m',0)<=.08 or
            support.get('defer_occupied_surface_anchor') is not True or support.get('GT_input') is not False):
        raise ValueError('Explicit measured support-face selection experiment required')
    for key in ['unknown_traversable','reverse_allowed','predicted_visibility_writes_map',
                'map_clearing_recovery','lidar_used']:
        if settings[key]:
            if key=='reverse_allowed' and settings.get('revision') in ('rgbd-v4-target-centered-dev-v37','rgbd-v4-target-centered-dev-v38'):
                from rgbd_v4.navigation_profile import PROFILE, SETTINGS
                if settings.get('v4')==dict(PROFILE,revision=settings['revision']) and settings.get('operable')==SETTINGS:
                    continue
            if key=='reverse_allowed' and settings.get('revision')=='rgbd-v4-target-centered-dev-v36':
                from rgbd_v4.basin_depth_config import PROFILE, SETTINGS
                if settings.get('v4')==PROFILE and settings.get('operable')==SETTINGS:
                    continue
            if key=='reverse_allowed' and settings.get('revision')=='rgbd-v4-target-centered-dev-v35':
                from rgbd_v4.basin_sim_config import PROFILE, SETTINGS
                if settings.get('v4')==PROFILE and settings.get('operable')==SETTINGS:
                    continue
            if key=='reverse_allowed' and settings.get('revision')=='rgbd-v4-target-centered-dev-v34':
                from rgbd_v4.basin_front_config import PROFILE, SETTINGS
                if settings.get('v4')==PROFILE and settings.get('operable')==SETTINGS:
                    continue
            if key=='reverse_allowed' and settings.get('revision')=='rgbd-v4-target-centered-dev-v33':
                from rgbd_v4.basin_parked_config import PROFILE, SETTINGS
                if settings.get('v4')==PROFILE and settings.get('operable')==SETTINGS:
                    continue
            if key=='reverse_allowed' and settings.get('revision')=='rgbd-v4-target-centered-dev-v32':
                from rgbd_v4.basin_arrival_config import PROFILE, SETTINGS
                if settings.get('v4')==PROFILE and settings.get('operable')==SETTINGS:
                    continue
            if key=='reverse_allowed' and settings.get('revision')=='rgbd-v4-target-centered-dev-v31':
                from rgbd_v4.basin_pose_config import PROFILE, SETTINGS
                if settings.get('v4')==PROFILE and settings.get('operable')==SETTINGS:
                    continue
            if key=='reverse_allowed' and settings.get('revision')=='rgbd-v4-target-centered-dev-v30':
                from rgbd_v4.basin_acquisition_config import PROFILE, SETTINGS
                if settings.get('v4')==PROFILE and settings.get('operable')==SETTINGS:
                    continue
            if key=='reverse_allowed' and settings.get('revision')=='rgbd-v4-target-centered-dev-v29':
                from rgbd_v4.basin_config import PROFILE, SETTINGS
                if settings.get('v4')==PROFILE and settings.get('operable')==SETTINGS:
                    continue
            if key=='reverse_allowed' and settings.get('revision')=='rgbd-v4-target-centered-dev-v27':
                from rgbd_v4.transfer_observation_config import PROFILE, SETTINGS
                if settings.get('v4')==PROFILE and settings.get('operable')==SETTINGS:
                    continue
            if key=='reverse_allowed' and settings.get('revision')=='rgbd-v4-target-centered-dev-v26':
                from rgbd_v4.direct_faucet_config import PROFILE, SETTINGS
                if settings.get('v4')==PROFILE and settings.get('operable')==SETTINGS:
                    continue
            if key=='reverse_allowed' and settings.get('revision')=='rgbd-v4-target-centered-dev-v25':
                from rgbd_v4.faucet_entry_config import PROFILE, SETTINGS
                if settings.get('v4')==PROFILE and settings.get('operable')==SETTINGS:
                    continue
            if key=='reverse_allowed' and settings.get('revision')=='rgbd-v4-target-centered-dev-v24':
                from rgbd_v4.faucet_config import PROFILE, SETTINGS
                if settings.get('v4')==PROFILE and settings.get('operable')==SETTINGS:
                    continue
            if key=='reverse_allowed' and settings.get('revision')=='rgbd-v4-target-centered-dev-v23':
                from rgbd_v4.route_config import PROFILE, SETTINGS
                if settings.get('v4')==PROFILE and settings.get('operable')==SETTINGS:
                    continue
            if key=='reverse_allowed' and settings.get('revision')=='rgbd-v4-target-centered-dev-v22':
                from rgbd_v4.observation_config import PROFILE, SETTINGS
                if settings.get('v4')==PROFILE and settings.get('operable')==SETTINGS:
                    continue
            if key=='reverse_allowed' and settings.get('revision')=='rgbd-v4-target-centered-dev-v21':
                from rgbd_v4.unified_config import PROFILE, SETTINGS
                if settings.get('v4')==PROFILE and settings.get('operable')==SETTINGS:
                    continue
            if key=='reverse_allowed' and settings.get('revision')=='rgbd-v4-target-centered-dev-v20':
                from rgbd_v4.edge_recovery_config import PROFILE, SETTINGS
                if settings.get('v4')==PROFILE and settings.get('operable')==SETTINGS:
                    continue
            if key=='reverse_allowed' and settings.get('revision')=='rgbd-v4-target-centered-dev-v19':
                from rgbd_v4.range_aware_config import PROFILE, SETTINGS
                if settings.get('v4')==PROFILE and settings.get('operable')==SETTINGS:
                    continue
            if key=='reverse_allowed' and settings.get('revision')=='rgbd-v4-target-centered-dev-v18':
                from rgbd_v4.view_refresh_config import PROFILE, SETTINGS
                if settings.get('v4')==PROFILE and settings.get('operable')==SETTINGS:
                    continue
            raise ValueError('Unregistered sensor, evidence or movement condition: '+key)
    if settings['docking']['standoff_reference'] != 'registered_full_body_front':
        raise ValueError('A new docking-distance definition requires a separate evaluation protocol')
    if settings.get('exact_start_prior_intersections') and settings.get('start_prior_z_bounds_m') != [.05,1.15]:
        raise ValueError('Clipped certificates must retain the original start-prior height bounds')
    if any(settings.get('localization_views',{}).get(name,False) for name in
           ['prediction_writes_free_space','prediction_changes_localization_acceptance']):
        raise ValueError('View predictions cannot authorize free space or localization')
    search = settings['search']
    speed_limit = stage2_linear_limit(settings, config['execution'])
    if speed_limit > .12 and settings.get('depth_v2',{}).get('backend_mode') != 'full_height_single_map':
        raise ValueError('The faster candidate is restricted to the full-height map motion checker')
    if (not search['linear_speeds_m_s'] or
            any(not 0 < v <= speed_limit for v in search['linear_speeds_m_s']) or
            any(not abs(w) <= .4 for w in search['angular_rates_rad_s']) or
            not 0 < search['turn_rate_rad_s'] <= .4):
        raise ValueError('Search primitives exceed the forward stage-2 motion contract')
    for name in ['xy_key_m','yaw_key_rad','primitive_s','soft_wall_budget_s','horizon_m',
                 'sweep_translation_step_m','sweep_yaw_step_rad']:
        if not math.isfinite(search[name]) or search[name] <= 0:
            raise ValueError('Invalid search parameter: '+name)
    entry=settings.get('target_approach_corridor',{})
    if entry.get('enabled',False) and (
            search['goal_position_tolerance_m']>entry['entry_lateral_m'] or
            search['goal_yaw_tolerance_rad']>entry['entry_yaw_rad']):
        raise ValueError('Coarse goal completion cannot precede entry alignment readiness')
    if entry.get('enabled',False) and not search.get('goal_relative_keys',False):
        raise ValueError('Entry alignment requires goal-relative state keys')
    if entry.get('latched_entry_phases',False) and not (
            0 < entry['entry_position_latch_m'] <= entry['entry_lateral_m']):
        raise ValueError('Entry position latch must fit the lateral readiness tolerance')
    if search.get('goal_relative_keys',False) and (
            search['xy_key_m']/math.sqrt(2)>search['goal_position_tolerance_m'] or
            math.pi/max(1,int(round(2*math.pi/search['yaw_key_rad'])))>search['goal_yaw_tolerance_rad']):
        raise ValueError('State quantization must resolve goal completion tolerances')
    if not 0 < settings['views']['translation_speed_m_s'] <= .12:
        raise ValueError('Invalid observation translation speed')
    views=settings['views']
    inspection=settings.get('semantic_inspection_progress',{})
    if inspection.get('enabled',False) and not (
            0<inspection['arrival_tolerance_rad']<=views['yaw_tolerance_rad'] and
            0<inspection['arrival_fraction']<.5 and
            type(inspection['maximum_no_gain_inspections']) is int and
            1<=inspection['maximum_no_gain_inspections']<=views['maximum_views'] and
            .04<=inspection['retry_translation_m']<=.15 and
            views['deduplicate_yaw_rad']<=inspection['retry_yaw_rad']<=.65):
        raise ValueError('Invalid bounded semantic inspection progress contract')
    if settings['evidence'].get('query_local_current_frame_free',False) and not settings['evidence'].get('local_history_queries',False):
        raise ValueError('Local current-frame fusion requires source-backed local history queries')
    if views.get('budget_hypothesis_generation',False) and (
            not math.isfinite(views.get('generation_budget_fraction',.4)) or
            not 0<views.get('generation_budget_fraction',.4)<1 or
            type(views.get('maximum_scored_hypotheses',64)) is not int or
            not 1<=views.get('maximum_scored_hypotheses',64)<=512):
        raise ValueError('Invalid bounded observation hypothesis search')
    direct=search.get('straight_prefix',{})
    if direct.get('enabled',False) and not (
            math.isfinite(direct['minimum_length_m']) and
            0<direct['minimum_length_m']<=search['horizon_m']):
        raise ValueError('Invalid measured straight-prefix length')
    lookahead=search.get('tracking_lookahead_m',0.)
    runway=views.get('certified_runway_before_optional_view_m',0.)
    if (not math.isfinite(lookahead+runway) or not 0<=lookahead<=search['horizon_m'] or
            not 0<=runway<=max(search['linear_speeds_m_s'])*views['lookahead_s']):
        raise ValueError('Invalid certified tracking or observation runway')
    recovery=views.get('recovery_diagnostic_translation_limit_m',0.)
    if recovery:
        required=max(views.get('recovery_diagnostic_lateral_baseline_m',0.),
                     views.get('minimum_lateral_baseline_after_unproductive_m',0.))
        catalog=views['translation_speed_m_s']*max(views['translation_durations_s'],default=0.)
        if (not all(math.isfinite(x) for x in [recovery,required,catalog]) or
                not 0 < required <= recovery <= catalog+1e-9 or
                not views.get('recovery_diagnostic_requires_visible_probe',False)):
            raise ValueError('Recovery diagnostics cannot satisfy the required visible lateral baseline')
    if any(not .12 <= value <= .18 for value in settings['docking']['standoffs_m']):
        raise ValueError('Docking candidates exceed the registered nearfield distance range')
    config['development']['stage2_navigation'] = settings
    if 'depth_v2' in settings:
        from rgbd_v2.configuration import apply_runtime_contract
        apply_runtime_contract(config)
    if settings.get('operable') is not None:
        config['sensors'].update(imu=True,wheel_odometry_for_localization=True)
        config['development']['wheel_localization']=True
    return config


def load_job_navigation_config(policy_root,job):
    """Load the selected frozen candidate instead of silently using v5."""
    profiles={f'rgbd-stage2-nav3d-v{v}':f'femto_stage2_nav3d_v{v}.json' for v in [3,4,5]}
    name=job.get('nav3d_config_file') or profiles[job['goal_profile']]
    if Path(name).name!=name or not name.endswith('.json'):
        raise ValueError('Navigation configuration must name a frozen config file')
    path=Path(policy_root)/'config'/name
    expected=job.get('nav3d_config_sha256')
    if expected is not None and hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
        raise ValueError('Frozen navigation configuration hash mismatch')
    config=load_nav3d(path)
    if config['development']['stage2_navigation']['revision']!=job['goal_profile']:
        raise ValueError('Navigation configuration revision differs from requested profile')
    return config


class Nav3DPolicy(Full36Policy):
    def __init__(self, config, category, detector=None, peek_side=0):
        super().__init__(config,category,detector,peek_side)
        self.settings = config['development']['stage2_navigation']
        self.odometry = KeyframeSLAM(config,self.adapter)
        self.grid = PersistentEvidenceMap(config,self.odometry)
        if self.settings.get('depth_v2',{}).get('backend_mode') == 'full_height_single_map':
            from rgbd_v2.full_height_map import FullHeightMap
            self.grid=FullHeightMap(config,self.odometry)
        elif self.settings.get('depth_v2',{}).get('backend_mode') == 'two_plane':
            from rgbd_v2.plane_navigation import TwoPlaneMap
            self.grid=TwoPlaneMap(config,self.odometry)
        elif self.settings.get('depth_v2',{}).get('backend_mode') in ('layered_search','full'):
            from rgbd_v2.evidence_map import DepthV2EvidenceMap
            self.grid=DepthV2EvidenceMap(config,self.odometry)
        self.checker = LayeredBodyChecker(self.grid)
        self.body_planner = BodyLatticePlanner(config)
        self.observation_planner = ObservationPlanner(config)
        self.docking_candidates = DockingCandidates(config)
        self.target = AnchoredSurfaceTracker(config,category,self.adapter,self.odometry)
        self.target.endpoint_obstacle_count = lambda q:len(self.checker.assess(q,refine=False)['occupied_xyz'])
        self.current_applied = np.zeros(2)
        self.observation_tasks=ObservationTasks(self.settings.get('observation_tasks',{}))
        self.semantic_search_memory=SemanticSearchMemory(config)
        self.joint_goal_diagnostics=[]
        self.last_joint_goal_s=-math.inf
        self.observation_approach_offset=None
        self.observation_approach_diagnostics=[]
        self.prior_source = None
        self.restore_metadata = None
        self._reset_navigation()
        if self.settings['search'].get('resume_proposals_across_map_updates',False):
            self.body_planner.start_motion_predicate=self._start_motion_view_supported

    def _reset_navigation(self):
        self.target_bearings=TargetBearingMemory(self.config,self.adapter,self.odometry)
        self.joint_goal_diagnostics=[]
        self.last_joint_goal_s=-math.inf
        self.observation_approach_offset=None
        self.observation_approach_diagnostics=[]
        self.body_planner.session=None
        self.semantic_search_state=None
        self.semantic_inspection_retry=None
        self._last_zero_timing_s=None
        self.semantic_observation_effect=None
        self.semantic_confirmation_since=None
        self.bearing_confirmation_hold=None
        self.last_bearing_confirmation_sequence=-1
        self.semantic_support_queries=[]
        self.next_support_search_s=-math.inf
        self.support_search_geometry_epoch=self.grid.geometry_epoch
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
        self.preemptive_stop=None
        self.unproductive_probes = None
        self.unproductive_probe_source = None
        self.exploration_departure = None
        self.exploration_corridors = []
        self.exploration_heading_cursor = 0
        self.approach_corridor_prepared = False
        self.approach_corridor_phase = 'position'
        self.approach_corridor_diagnostics = None
        self.observation_planner.search_origin = None
        self.observation_planner.search_attempts = {}
        self.localization_view_diagnostics = None
        self.localization_prediction_cache = None
        self.current_frame_view_cache = None
        self.current_frame_view_diagnostics = None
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

    def _packet_goal_assessment(self, tracked):
        """Default diagnostic behavior; explicit candidates may record the decision assessment."""
        return (self.docking_candidates.assess(self.target,self.checker,self.grid.current_pose)[0]
                if tracked else dict(status='tracking_unavailable',source_sequence=None))

    def _gate(self, pose, command, duration=.4):
        command = np.asarray(command,float)
        limit = stage2_linear_limit(self.settings) if self.stage == 2 else .12
        if (command.shape != (2,) or not np.isfinite(command).all() or command[0] < 0 or
                command[0] > limit+1e-6 or abs(command[1]) > .400001 or not command.any()):
            return False
        valid,report = self.checker.motion(pose,command,duration,details=True)
        if not valid:
            self.blocker = self.checker.diagnostic(report)
            return False
        lease_check=(horizon_leased_motion_safe if self.settings['evidence'].get('qualify_motion_horizon',False) else leased_motion_safe)
        if not lease_check(self.checker,pose,self.current_applied,command):
            self.blocker = self.checker.diagnostic()
            return False
        return True

    def _lease_safe(self,pose,applied,command):
        if self.stage!=1 and self.settings['evidence'].get('qualify_motion_horizon',False):
            return horizon_leased_motion_safe(self.checker,pose,applied,command)
        return super()._lease_safe(pose,applied,command)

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
        ordered=[goal for _,goal in sorted(options,key=lambda x:x[0],reverse=True)]
        if not self.settings.get('observation_tasks',{}).get('enabled',False):return ordered
        if self.exploration_departure is not None and self.exploration_departure.get('hypothesis_only',False):
            state=self.exploration_departure
            return [self.odometry.source_pose(state['anchor_id'],np.asarray(state['goal']))]
        self.observation_tasks.update_frontiers(self.grid)
        candidates=[]
        for point in self.observation_tasks.frontiers[::8]:
            delta=point[:2]-pose[:2];distance=np.linalg.norm(delta)
            if distance<.5:continue
            length=min(.9,distance-.3)
            direction=delta/distance
            candidates.append(np.array([*(pose[:2]+length*direction),math.atan2(direction[1],direction[0])]))
        ranked=[]
        for goal in candidates+ordered:
            optimization=self.settings.get('depth_v2',{}).get('navigation_optimization',{})
            endpoint=(self.checker.occupancy_screen(goal) if optimization.get('occupancy_only_exploration_screen',False)
                      else self.checker.assess(goal,refine=False))
            if len(endpoint['occupied_xyz']) or endpoint['reason']=='map_boundary':continue
            ranked.append((self.observation_tasks.score(self.grid,self.odometry,goal),goal))
        if not ranked:return ordered
        goal=max(ranked,key=lambda item:item[0])[1]
        identifier=self.observation_tasks.register(self.odometry,goal,self.grid)
        self.exploration_departure=dict(anchor_id=self.odometry.anchor_id,goal=goal.tolist(),
            task_id=identifier,hypothesis_only=True,heading_prepared=True,
            motion_authority='current_route_edges_and_native_lease_only')
        return [goal]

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
            if state.get('task_id') is not None:self.observation_tasks.reached(state['task_id'])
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
                if self.settings.get('observation_tasks',{}).get('enabled',False):
                    task_pose=np.array([*candidate_xy,cursor[2]])
                    score+=self.observation_tasks.score(self.grid,self.odometry,task_pose)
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
        if best is not None and self.settings.get('observation_tasks',{}).get('enabled',False):
            self.exploration_departure['task_id']=self.observation_tasks.register(self.odometry,best[1],self.grid)
        return None if best is None else best[1]

    def _localization_view_model(self):
        settings = self.settings.get('localization_views',{})
        if not settings.get('enabled',False):
            return None
        if self.localization_prediction_cache is not None and self.localization_prediction_cache[0]==self.grid.revision:
            return self.localization_prediction_cache[1]
        model = LocalizationViewModel(self.grid,self.odometry,self.adapter,settings)
        model.current_frame_view=self._current_frame_view()
        self.localization_prediction_cache = self.grid.revision,model
        self.localization_view_diagnostics = dict(available=model.available,source_keyframes=model.sources,
            normal_samples=len(model.cloud),historical_feature_points=len(model.features),
            last_source_sequence=model.last_source_sequence,map_revision=self.grid.revision,
            prediction_only=True,localization_acceptance_unchanged=True,free_space_authority=False)
        return model

    def _current_frame_view(self):
        settings=self.settings.get('localization_views',{})
        if not settings.get('current_frame_horizon',{}).get('enabled',False):return None
        key=(getattr(self.odometry.native_frame,'sequence',None),self.grid.current_pose.tobytes())
        if self.current_frame_view_cache is None or self.current_frame_view_cache[0]!=key:
            from .stage2_live_view import CurrentFrameView
            self.current_frame_view_cache=(key,CurrentFrameView.capture(self.grid,self.odometry,self.adapter,settings))
        return self.current_frame_view_cache[1]

    def _guard_current_frame_view(self,frame,pose,command):
        p=self.settings.get('localization_views',{})
        if self.stage<2 or not p.get('current_frame_horizon',{}).get('enabled',False):return command
        if not command.any():
            cache=self.current_frame_view_cache
            if cache is not None and cache[0][0]==frame.sequence and cache[1] is not None:
                self.current_frame_view_diagnostics=cache[1].last_assessment
            return command
        model=self._current_frame_view()
        support=0. if model is None else model.path_support(pose,[(command,p['current_frame_horizon']['duration_s'])])
        self.current_frame_view_diagnostics=(dict(available=False,source_sequence=frame.sequence,
            reason='no_current_measured_constraints',prediction_only=True,free_space_authority=False)
            if model is None else model.last_assessment)
        if support>=p['minimum_support']:return command
        if self.view is not None:
            return self._finish_view(frame,'nav3d_observation_current_frame_localization_gap_replan')
        self.route=None
        self.body_planner.session=None
        self.status='nav3d_brake_before_current_frame_localization_gap'
        return np.zeros(2)

    def _start_motion_view_supported(self,pose,command,duration):
        p=self.settings.get('localization_views',{})
        if not p.get('current_frame_horizon',{}).get('enabled',False):return True
        model=self._current_frame_view()
        return bool(model is not None and model.path_support(self.grid.current_pose,
            [(command,min(duration,p['current_frame_horizon']['duration_s']))])>=p['minimum_support'])

    def _retain_proposal_route(self,pose,goal,require_yaw):
        route=self.route
        if (not self.settings['search'].get('resume_proposals_across_map_updates',False) or not route or
                not route.get('proposal_only',False) or route.get('proposal_invalidated',False) or
                route.get('geometry_epoch')!=self.grid.geometry_epoch or len(route['path'])<2 or
                route.get('requires_goal_yaw')!=require_yaw or goal is None or self.route_goal is None or
                np.linalg.norm(goal[:2]-self.route_goal[:2])>.10):return False
        end=np.asarray(route['path'][-1]);last=np.asarray(route['commands'][-1])
        angle=abs(wrap(end[2]-pose[2]))
        reached=(angle<=self.settings['search']['goal_yaw_tolerance_rad'] if last[0]==0 else
            np.linalg.norm(end[:2]-pose[:2])<=self.settings['search']['goal_position_tolerance_m'] and
            (not require_yaw or angle<=self.settings['search']['goal_yaw_tolerance_rad']))
        return not reached

    def _proposal_route_command(self,pose,waypoint):
        path=np.asarray(self.route['path']);distance=np.linalg.norm(path[:,:2]-pose[:2],axis=1)+.04*np.abs(
            np.arctan2(np.sin(path[:,2]-pose[2]),np.cos(path[:,2]-pose[2])))
        index=min(int(np.argmin(distance))+1,len(path)-1)
        planned=np.asarray(self.route['commands'][index-1]).copy()
        if planned[0]==0:
            error=wrap(path[index,2]-pose[2])
            if abs(error)<=self.settings['search']['goal_yaw_tolerance_rad']:return None
            planned[1]=float(np.clip(error*1.5,-abs(planned[1]),abs(planned[1])))
            candidates=[planned]
        else:
            feedback=self._toward(pose,waypoint)
            candidates=([feedback] if feedback is not None else [])+[planned]
        for command in candidates:
            if self._start_motion_view_supported(pose,command,.4) and self._gate(pose,command):return command
        self.route['proposal_invalidated']=True
        self.body_planner.session=None
        return None

    def _observation_approach_goal(self,pose,docking_goal):
        p=self.settings.get('adaptive_observation_approach',{})
        observer=getattr(self.target,'current_support',None)
        measured=None if observer is None else observer.planning_geometry(self.target.fix)
        normal=np.asarray(self.target.fix['normal']) if measured is None else measured['normal']
        default=self.settings['docking']['observation_standoff_extra_m']
        self.observation_approach_diagnostics=[]
        if not p.get('enabled',False):
            goal=docking_goal.copy();goal[:2]+=normal*default;return goal
        offsets=p.get('offsets_m',[.1,.2,.32,.48])
        upper=default if self.observation_approach_offset is None else self.observation_approach_offset
        for offset in offsets:
            if offset>upper+1e-9:continue
            goal=docking_goal.copy();goal[:2]+=normal*offset
            assessment=self.checker.assess(goal)
            self.observation_approach_diagnostics.append(dict(extra_distance_m=offset,
                goal_se2=goal.tolist(),endpoint_certified=assessment['valid'],reason=assessment['reason'],
                docking_endpoint_certified=False))
            if assessment['valid']:
                self.observation_approach_offset=offset
                return goal
        # Keep the closest previously selected observation target. Every
        # prefix is checked anew; missing evidence cannot send the robot back
        # to a farther fixed standoff merely by changing this ranking.
        goal=docking_goal.copy();goal[:2]+=normal*upper
        return goal

    def _support_departure_length(self,pose,bearing,maximum):
        """Rank a measured support by its provable turn and forward prefix."""
        angle=wrap(bearing-pose[2]);turn_s=abs(angle)/.25
        if turn_s and not self.checker.motion(pose,[0.,math.copysign(.25,angle)],turn_s):return None
        turned=np.array([*pose[:2],bearing]);speed=self.settings['views']['translation_speed_m_s']
        step=self.settings['search']['sweep_translation_step_m'];length=0.
        for distance in np.linspace(0,maximum,max(2,int(math.ceil(maximum/step))+1)):
            q=advance(turned,[speed,0.],distance/speed)
            if not self.checker.assess(q,evaluation_time_s=self.grid.time+turn_s+distance/speed,
                    evaluation_budget_m=self.grid.pose_budget+abs(angle)*.001+distance*.01)['valid']:
                if distance==0:return None
                break
            length=float(distance)
        return length

    def _choose_support_task(self,frame,pose):
        p=self.settings['semantic_search']
        if (self.grid.geometry_epoch==self.support_search_geometry_epoch and
                frame.time_s<self.next_support_search_s):return None
        self.semantic_support_queries=[]
        self.support_search_geometry_epoch=self.grid.geometry_epoch
        self.next_support_search_s=frame.time_s+p.get('failed_support_retry_s',0.)
        candidates=self.semantic_search_memory.candidates(frame.time_s,pose,self.odometry)
        # Include inexpensive, nearby bearings before spending the shared soft
        # budget on distant high-confidence tables. Confidence is not access.
        candidates.sort(key=lambda item:np.linalg.norm(item[2][:2]-pose[:2])+
            .5*abs(wrap(math.atan2(item[2][1]-pose[1],item[2][0]-pose[0])-pose[2]))-.5*item[1]['score'])
        began=time.perf_counter();choices=[]
        for _,hint,center in candidates[:p.get('maximum_support_candidates',5)]:
            if len(self.semantic_support_queries)>=3 and time.perf_counter()-began>=p.get('support_search_budget_s',4.):break
            delta=center[:2]-pose[:2];distance=np.linalg.norm(delta);bearing=math.atan2(delta[1],delta[0])
            maximum=0. if distance<=p.get('inspection_distance_m',1.) else min(.6,max(.18,distance-.8))
            length=self._support_departure_length(pose,bearing,maximum)
            turn=abs(wrap(bearing-pose[2]));score=3.*(length or 0.)+.25*hint['score']-.1*distance-.15*turn-.5*(hint['inspections']+hint.get('failed_approaches',0))
            eligible=(length is not None and (maximum==0. or length>=p.get('minimum_departure_prefix_m',.35)))
            self.semantic_support_queries.append(dict(instance_id=hint['id'],maximum_requested_m=maximum,
                measured_prefix_m=length,score=float(score),eligible=eligible,map_revision=self.grid.revision,
                task_goal_is_hypothesis=bool(p.get('short_prefix_preserves_task_intent',False)),
                prediction_writes_free_map=False,executed_motion_still_requires_current_lease=True))
            if eligible:choices.append((score,hint,center,length))
        if not choices:return None
        self.next_support_search_s=-math.inf
        return max(choices,key=lambda item:item[0])[1:]

    def _finish_bearing_confirmation_hold(self,frame):
        pending=getattr(self,'bearing_confirmation_hold',None)
        if pending is None:return
        self.view_total_s+=max(0.,frame.time_s-pending['started'])
        self.last_bearing_confirmation_sequence=max(
            [pending['source_sequence']]+[h['sequence'] for h in self.target_bearings.recent(frame.time_s)])
        self.bearing_confirmation_hold=None

    def _pause_for_first_bearing(self,frame,pose,request):
        """Brake on one fresh crop; only repeated real detections request turns.

        The deadline belongs to the first source and never follows newer
        detections. This pause has no orientation, target or free-space proof.
        """
        settings=self.settings.get('target_bearing_views',{})
        duration=settings.get('first_detection_hold_s',0.)
        if duration<=0 or not settings.get('enabled',False):return False
        pending=getattr(self,'bearing_confirmation_hold',None)
        if pending is not None:
            elapsed=max(0.,frame.time_s-pending['started'])
            if (request is not None or elapsed>=duration or
                    self.view_total_s+elapsed>=self.settings['views']['total_budget_s'] or
                    not self.target_bearings.recent(frame.time_s)):
                self._finish_bearing_confirmation_hold(frame)
                return False
            return True
        if request is not None or self.semantic_search_state is not None:return False
        if (self.view_count>=self.settings['views']['maximum_views'] or
                self.view_total_s>=self.settings['views']['total_budget_s'] or
                frame.time_s<self.target_bearings.next_attempt_s):return False
        recent=self.target_bearings.recent(frame.time_s)
        if not recent:return False
        hint=recent[-1]
        if (hint['sequence']<=max(getattr(self,'last_bearing_confirmation_sequence',-1),
                                 self.target_bearings.last_attempted_sequence) or
                hint['cropped_left']==hint['cropped_right']):return False
        sign=1. if hint['cropped_left'] else -1.
        if sign*wrap(self.target_bearings.current_yaw(hint)-pose[2])<=0:return False
        self.bearing_confirmation_hold=dict(started=frame.time_s,
            source_sequence=hint['sequence'],source_time_s=hint['time_s'],
            target_confirmed=False,translation_authority=False,rotation_authority=False,
            free_space_authority=False)
        self.view_count+=1
        return True

    def _semantic_inspection_retry_allowed(self,pose):
        settings=self.settings.get('semantic_inspection_progress',{})
        retry=getattr(self,'semantic_inspection_retry',None)
        if not settings.get('enabled',False) or retry is None:return True
        reference=self.odometry.source_pose(retry['anchor_id'],np.asarray(retry['pose']))
        if (np.linalg.norm(pose[:2]-reference[:2])>=settings['retry_translation_m'] or
                abs(wrap(pose[2]-reference[2]))>=settings['retry_yaw_rad']):
            self.semantic_inspection_retry=None
            return True
        return retry['without_view_gain']<settings['maximum_no_gain_inspections']

    def _finish_semantic_inspection(self,state,pose):
        settings=self.settings.get('semantic_inspection_progress',{})
        if not settings.get('enabled',False) or state.get('purpose')!='inspect_current_cropped_target':return
        start=(None if 'turn_start_pose' not in state else
            self.odometry.source_pose(state['anchor_id'],np.asarray(state['turn_start_pose'])))
        new_view=(start is not None and abs(wrap(pose[2]-start[2]))>=
            self.settings['views']['deduplicate_yaw_rad'])
        if self.target.complete_anchor or new_view:
            self.semantic_inspection_retry=None
            return
        self._semantic_inspection_retry_allowed(pose)
        if self.semantic_inspection_retry is None:
            self.semantic_inspection_retry=dict(anchor_id=self.odometry.anchor_id,
                pose=np.asarray(pose).tolist(),without_view_gain=0)
        self.semantic_inspection_retry['without_view_gain']+=1

    def _bounded_semantic_wait(self,frame):
        settings=self.settings.get('semantic_inspection_progress',{})
        if not settings.get('enabled',False) or not settings.get('pause_bounded_semantic_hold',False):return False
        state=self.semantic_search_state
        if state is not None and state.get('mode')=='hold':
            elapsed=frame.time_s-state['started']
            return (0<=elapsed<self.settings['views']['one_view_budget_s'] and
                self.view_total_s+elapsed<self.settings['views']['total_budget_s'] and
                state.get('until') is not None and frame.time_s<state['until'] and
                state['until']-frame.time_s<=state.get('hold_s',self.settings['views']['hold_s'])+1e-9 and
                frame.sequence in state.get('observed_sequences',[]))
        pending=getattr(self,'bearing_confirmation_hold',None)
        if pending is not None:
            elapsed=frame.time_s-pending['started']
            return (0<=elapsed<self.settings['target_bearing_views'].get('first_detection_hold_s',0.) and
                self.view_total_s+elapsed<self.settings['views']['total_budget_s'] and
                bool(self.target_bearings.recent(frame.time_s)))
        since=self.semantic_confirmation_since
        return (since is not None and 0<=frame.time_s-since<=1.5 and
            self.target.fix is not None and 0<=frame.time_s-self.target.fix['time_s']<=1.)

    def _update_zero_progress_timeout(self,frame,command,tracked):
        previous=getattr(self,'_last_zero_timing_s',None)
        if command.any():
            self.zero_since=None
        elif self.zero_since is None:
            self.zero_since=frame.time_s
        elif tracked and self._bounded_semantic_wait(frame):
            # Pause only the elapsed interval of a measured, bounded stop.
            # New semantic labels/frames alone never renew the zero timer.
            if previous is not None:self.zero_since+=max(0.,frame.time_s-previous)
        elif self.view is None and frame.time_s-self.zero_since>=self.settings['zero_command_timeout_s']:
            self.terminal=True
            self.status='nav3d_no_certified_progress'
        self._last_zero_timing_s=frame.time_s

    def _semantic_search_guidance(self,frame,pose,stopped=False):
        p=self.settings.get('semantic_search',{})
        if not p.get('enabled',False) or self.category not in p.get('categories',['board']):return None
        if (self.target.fix is not None and not self.target.complete_anchor and
                0<=frame.time_s-self.target.fix['time_s']<=1.):
            self._finish_bearing_confirmation_hold(frame)
            if self.semantic_confirmation_since is None:self.semantic_confirmation_since=frame.time_s
            if frame.time_s-self.semantic_confirmation_since<=1.5:return dict(hold=True)
        else:self.semantic_confirmation_since=None
        state=self.semantic_search_state
        allow_inspection=self._semantic_inspection_retry_allowed(pose)
        request=self.target_bearings.request(frame.time_s,pose) if allow_inspection else None
        if allow_inspection and self._pause_for_first_bearing(frame,pose,request):return dict(hold=True)
        if request is not None and (state is None or state.get('purpose')!='inspect_current_cropped_target'):
            requested_goal=request['goal'];angle=wrap(requested_goal[2]-pose[2])
            spent=self.view_total_s+(frame.time_s-state['started'] if state is not None and
                state['mode'] in ('turn','hold','advance_heading') else 0.)
            available=min(self.settings['views']['one_view_budget_s'],self.settings['views']['total_budget_s']-spent)
            prefixes=[]
            for bound in self.settings['target_bearing_views']['prefix_angles_rad']:
                delta=math.copysign(min(abs(angle),bound),angle)
                duration=abs(delta)/.25
                needed=(duration*self.settings['views'].get('execution_time_scale',1.)+
                    self.settings['target_bearing_views']['hold_s']+self.settings['views'].get('execution_reserve_s',0.))
                if needed<=available and delta not in prefixes:prefixes.append(delta)
            if (self.view_count<self.settings['views']['maximum_views'] and
                    prefixes):
                if not stopped:return dict(hold=True)
                model=self._localization_view_model()
                self.target_bearings.attempted(request,frame.time_s)
                selected=None
                for delta in prefixes:
                    command=[0.,math.copysign(.25,delta)];duration=abs(delta)/.25
                    supported=(model is None or not model.available or
                        model.path_support(pose,[(command,duration)])>=model.settings['minimum_support'])
                    if supported and self.checker.motion(pose,command,duration) and self._gate(pose,command):
                        selected=np.array([*pose[:2],wrap(pose[2]+delta)]);break
                if selected is not None:
                    if state is not None and state['mode'] in ('turn','hold','advance_heading'):
                        self.view_total_s+=frame.time_s-state['started']
                    state=dict(mode='turn',goal=selected.tolist(),anchor_id=self.odometry.anchor_id,
                        instance_id=None,started=frame.time_s,purpose=request['purpose'],
                        ultimate_bearing_goal_yaw=float(requested_goal[2]),partial_bearing_prefix=True,
                        bearing_source_sequence=request['source_sequence'],bearing_source_time_s=request['source_time_s'],
                        hold_s=self.settings['target_bearing_views']['hold_s'])
                    inspection=self.settings.get('semantic_inspection_progress',{})
                    if inspection.get('enabled',False):
                        state.update(turn_start_pose=np.asarray(pose).tolist(),
                            turn_angle_rad=wrap(selected[2]-pose[2]),
                            turn_tolerance_rad=min(inspection['arrival_tolerance_rad'],
                                abs(wrap(selected[2]-pose[2]))*inspection['arrival_fraction']))
                    self.semantic_search_state=state;self.view_count+=1;self.route=None
                    self.exploration_departure=None
        if state is not None:
            if (state.get('purpose')=='inspect_current_cropped_target' and state['mode']!='hold' and
                    not self.settings['target_bearing_views'].get('retain_started_intent',False) and
                    not self.target_bearings.recent(frame.time_s)):
                self.view_total_s+=frame.time_s-state['started'];self.semantic_search_state=None
                return dict(hold=True)
            if state['mode'] in ('turn','hold','advance_heading') and self.view_total_s+frame.time_s-state['started']>=self.settings['views']['total_budget_s']:
                self.view_total_s+=frame.time_s-state['started'];self.semantic_search_state=None
                self.stage2_failure='nav3d_observation_total_budget_exhausted';return dict(hold=True)
            goal=self.odometry.source_pose(state['anchor_id'],np.asarray(state['goal']))
            if state['mode']=='advance_heading':
                error=wrap(math.atan2(goal[1]-pose[1],goal[0]-pose[0])-pose[2])
                if abs(error)>p.get('advance_heading_tolerance_rad',.08):
                    if frame.time_s-state['started']>=self.settings['views']['one_view_budget_s']:
                        self.view_total_s+=frame.time_s-state['started']
                        self.semantic_search_memory.failed_approach(state['instance_id'],frame.time_s,'support_heading_timeout')
                        self.semantic_search_state=None;return dict(hold=True)
                    return dict(goal=np.array([*pose[:2],wrap(pose[2]+error)]),role='semantic_support_advance_heading')
                if not stopped:return dict(hold=True)
                self.view_total_s+=frame.time_s-state['started']
                state.update(mode='advance',started=frame.time_s,last_progress_s=frame.time_s,
                    progress_pose=pose.tolist(),progress_anchor_id=self.odometry.anchor_id)
            if state['mode']=='advance' and p.get('maximum_advance_s') is not None:
                previous=self.odometry.source_pose(state.get('progress_anchor_id',state['anchor_id']),
                    np.asarray(state.get('progress_pose',pose)))
                if np.linalg.norm(pose[:2]-previous[:2])>=.04:
                    state.update(last_progress_s=frame.time_s,progress_pose=pose.tolist(),
                        progress_anchor_id=self.odometry.anchor_id)
                if (frame.time_s-state['started']>=p['maximum_advance_s'] or
                        frame.time_s-state.get('last_progress_s',state['started'])>=p.get('no_advance_progress_s',5.)):
                    self.semantic_search_memory.failed_approach(state['instance_id'],frame.time_s,'support_advance_stalled')
                    self.semantic_observation_effect=dict(status='support_advance_stalled',instance_id=state['instance_id'],
                        target_observed=False,free_space_authority=False)
                    self.semantic_search_state=None;self.route=None;return dict(hold=True)
            if state['mode']=='hold':
                if not stopped:
                    state.update(until=None,observed_sequences=[]);return dict(hold=True)
                if state['until'] is None:
                    state['until']=frame.time_s+state.get('hold_s',self.settings['views']['hold_s'])
                if frame.sequence not in state['observed_sequences']:state['observed_sequences'].append(frame.sequence)
                if frame.time_s<state['until'] or len(state['observed_sequences'])<self.settings['views']['minimum_new_frames']:return dict(hold=True)
                if state['instance_id'] is not None:self.semantic_search_memory.inspected(state['instance_id'])
                self.view_total_s+=frame.time_s-state['started']
                self.semantic_observation_effect=dict(status=('measured_partial_target_inspection_complete' if
                    state.get('purpose')=='inspect_current_cropped_target' else 'measured_support_inspection_complete'),
                    observed_sequences=state['observed_sequences'],instance_id=state['instance_id'],
                    target_observed=self.target.fix is not None,free_space_authority=False)
                self._finish_semantic_inspection(state,pose)
                self.semantic_search_state=None
                return None if not self._semantic_inspection_retry_allowed(pose) else dict(hold=True)
            if state['mode']=='advance' and np.linalg.norm(goal[:2]-pose[:2])>.12:
                return dict(goal=goal,role='semantic_support_approach')
            if state['mode']=='advance':
                # Stop near the support and inspect it at a measured pose.
                self.semantic_search_state=None
                return self._semantic_search_guidance(frame,pose,stopped)
            goal[:2]=pose[:2]
            tolerance=state.get('turn_tolerance_rad',.06)
            start=(None if 'turn_start_pose' not in state else
                self.odometry.source_pose(state['anchor_id'],np.asarray(state['turn_start_pose'])))
            measured_progress=(True if start is None else
                math.copysign(1.,state['turn_angle_rad'])*wrap(pose[2]-start[2])>=
                abs(state['turn_angle_rad'])-tolerance-1e-9)
            if abs(wrap(goal[2]-pose[2]))<=tolerance and measured_progress:
                state.update(mode='hold',until=None,observed_sequences=[])
                return dict(hold=True)
            if frame.time_s-state['started']>=self.settings['views']['one_view_budget_s']:
                self.view_total_s+=frame.time_s-state['started'];self.semantic_search_state=None
                self._finish_semantic_inspection(state,pose)
                self.semantic_search_memory.inspected(state['instance_id'])
                return dict(hold=True)
            return dict(goal=goal,role='semantic_support_heading')
        # A generic support hint must not repeatedly replace an underway
        # measured transit. Fresh target/bearing handling above keeps priority.
        # This retains only task intent: the route and every outgoing native
        # lease are still checked against current evidence below in _travel.
        corridor=self.settings.get('exploration_corridors',{})
        departure=self.exploration_departure
        if (corridor.get('finish_transit_before_unconfirmed_support',False) and departure is not None and
                departure.get('heading_prepared',False) and self.route is not None and
                len(self.route.get('path',[]))>1 and not self.route.get('proposal_invalidated',False)):
            transit_goal=self.odometry.source_pose(departure['anchor_id'],np.asarray(departure['goal']))
            if (self.route_goal is not None and np.linalg.norm(self.route_goal[:2]-transit_goal[:2])<=.10 and
                    np.linalg.norm(transit_goal[:2]-pose[:2])>corridor['goal_reached_m']):
                return None
        joint=p.get('joint_support_route_selection',False)
        choice=(self._choose_support_task(frame,pose) if joint else
                self.semantic_search_memory.choose(frame.time_s,pose,self.odometry))
        if choice is None:return None
        hint,center=choice[:2];delta=center[:2]-pose[:2];distance=np.linalg.norm(delta)
        bearing=math.atan2(delta[1],delta[0])
        if distance>p.get('inspection_distance_m',1.):
            length=min(.6,max(.18,distance-.8));goal=np.array([*(pose[:2]+length*delta/max(distance,1e-9)),bearing])
            if joint:
                # The measured first prefix ranks a task. It does not prove
                # the entire departure, nor is a 2 cm prefix an already
                # reached 12 cm inspection waypoint. Keep the task intent;
                # current routes, sweeps and native brakes decide each step.
                if not p.get('short_prefix_preserves_task_intent',False):
                    length=min(length,choice[2])
                goal[:2]=pose[:2]+length*delta/max(distance,1e-9)
            state=dict(mode='advance',goal=goal.tolist(),anchor_id=self.odometry.anchor_id,
                instance_id=hint['id'],started=frame.time_s,purpose='inspect_measured_support_for_'+self.category,
                last_progress_s=frame.time_s,progress_pose=pose.tolist(),progress_anchor_id=self.odometry.anchor_id)
            if p.get('prepare_advance_heading',False) and abs(wrap(bearing-pose[2]))>p.get('advance_heading_tolerance_rad',.08):
                if self.view_count>=self.settings['views']['maximum_views'] or self.view_total_s>=self.settings['views']['total_budget_s']:return None
                state['mode']='advance_heading';self.view_count+=1
        else:
            if self.view_count>=self.settings['views']['maximum_views'] or self.view_total_s>=self.settings['views']['total_budget_s']:return None
            extra=(-.25 if hint['cropped_right'] and not hint['cropped_left'] else
                   .25 if hint['cropped_left'] and not hint['cropped_right'] else 0.)
            error=float(np.clip(wrap(bearing+extra-pose[2]),-.65,.65))
            goal=np.array([*pose[:2],wrap(pose[2]+error)])
            state=dict(mode='turn',goal=goal.tolist(),anchor_id=self.odometry.anchor_id,
                instance_id=hint['id'],started=frame.time_s,purpose='inspect_measured_support_for_'+self.category)
            self.view_count+=1
        self.exploration_departure=None
        self.semantic_search_state=state
        if state['mode']=='advance_heading':
            return dict(goal=np.array([*pose[:2],bearing]),role='semantic_support_advance_heading')
        return dict(goal=goal,role='semantic_support_approach' if state['mode']=='advance' else 'semantic_support_heading')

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
        bearing = math.atan2(delta[1],delta[0]) if distance>.015 else goal[2]
        error = wrap(bearing-pose[2])
        # A rejected 0.75 s lattice turn is not a veto on a measured, leased
        # shorter turn. Positional transit may need heading progress before
        # any translational primitive improves its metric.
        if abs(error)>.25:
            model=self._localization_view_model()
            rates=sorted({abs(w) for w in settings['angular_rates_rad_s'] if w},reverse=True)
            for rate in rates:
                command=np.array([0.,math.copysign(min(rate,abs(error)/settings['sweep_s']),error)])
                supported=(model is None or not model.available or
                    model.path_support(pose,[(command,settings['sweep_s'])])>=model.settings['minimum_support'])
                if supported and self._gate(pose,command,duration=settings['sweep_s']):
                    return command
        if distance <= .015:
            return None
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

    def _guard_exploration_prefix(self,frame,pose,stopped,goal,command,exploratory):
        p=self.settings['views']
        if (not p.get('stop_before_proactive_search',False) or not exploratory or command[0]<=0 or
                goal is None or frame.time_s<self.next_optional_observation_s or
                self.view_count>=p['maximum_views'] or self.view_total_s>=p['total_budget_s'] or
                self.route is not None and self.route.get('complete',False)):
            return command
        remaining=np.linalg.norm(np.asarray(goal)[:2]-pose[:2])
        runway=p.get('certified_runway_before_optional_view_m',0.)
        if runway>0:
            # An optional four-second observation must not steal a currently
            # certified forward corridor. This explicit extra runway is
            # checked with future evidence age/budget; actual lease and all
            # braking branches remain checked for every outgoing command.
            duration=min(p['lookahead_s'],remaining/command[0],runway/command[0])
            if self.checker.motion(pose,command,duration):return command
        horizon=min(p['lookahead_s'],remaining/command[0])
        valid,report=self.checker.motion(pose,command,horizon,details=True)
        if not valid and report['reason']=='unobserved_new_3d_body_volume':
            self.blocker=self.checker.diagnostic(report)
            return self._begin_observation(frame,pose,stopped,goal,'future_sweep_needs_observation',
                fallback=command,proactive=True)
        return command

    def _resume_preemptive_stop(self,frame,pose,stopped):
        pending=self.preemptive_stop
        if pending is None:return None
        if (self.target.complete_anchor and self.target.fix is not None and
                0<=frame.time_s-self.target.fix['time_s']<self.settings['docking']['target_memory_s']):
            self.preemptive_stop=None;return None
        if not stopped:
            if frame.time_s-pending['started']>2.:
                self.stage2_failure='nav3d_preemptive_brake_not_settled'
            self.status=self.stage2_failure or 'nav3d_preemptive_brake_for_observation'
            return np.zeros(2)
        self.preemptive_stop=None
        goal=self.odometry.source_pose(pending['anchor_id'],np.asarray(pending['goal']))
        command=np.asarray(pending['fallback'])
        if not self._gate(pose,command):self.route=None;return None
        self.status='nav3d_certified_prefix_after_preemptive_stop'
        return self._guard_exploration_prefix(frame,pose,True,goal,command,True)

    def _begin_observation(self, frame, pose, stopped, goal, reason, fallback=None,proactive=False):
        p = self.settings['views']
        # A distant evidence boundary is a reason to look for a better view,
        # not a veto on an independently certified short step and its brakes.
        if fallback is not None and frame.time_s < self.next_optional_observation_s:
            self.status = 'nav3d_certified_short_prefix'
            return fallback
        if proactive and fallback is not None and not stopped and p.get('stop_before_proactive_search',False):
            self.preemptive_stop=dict(started=frame.time_s,anchor_id=self.odometry.anchor_id,
                goal=np.asarray(goal).tolist(),fallback=np.asarray(fallback).tolist())
            self.status='nav3d_preemptive_brake_for_observation'
            return np.zeros(2)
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
            probes = self._current_unproductive_probes()
        else:
            probes = self.observation_planner.probes(self.checker,root_blocker,pose,goal)
        # Coarse rejected boxes can contain already proved fine samples.
        # Looking at those again is not evidence gain; occupied volume is a
        # path-planning obstacle, not an unknown space to clear by looking.
        probes = np.asarray(probes,float).reshape(-1,3)
        occupied = self.grid.evidence_summary(probes)['occupied']
        probes = probes[~occupied & ~self._measured_probe_free(probes)]
        diagnostic = (fallback is None or proactive) and self.diagnostic_view_count < p.get('maximum_diagnostic_views',2)
        if self.require_lateral_baseline and p.get('recovery_diagnostic_translation_limit_m',0.):
            # Recovery requires a new lateral baseline even when a previous
            # view could not predict a return. Leaving the diagnostic limits
            # at zero silently forbids every such translation in select().
            options=dict(diagnostic_translation_limit_m=p['recovery_diagnostic_translation_limit_m'],
                diagnostic_lateral_baseline_m=max(p.get('recovery_diagnostic_lateral_baseline_m',0.),
                    p.get('minimum_lateral_baseline_after_unproductive_m',0.)),
                diagnostic_requires_visible_probe=p.get('recovery_diagnostic_requires_visible_probe',True))
        else:
            options=({
            'diagnostic_translation_limit_m':p.get('proactive_diagnostic_translation_limit_m',0.),
            'diagnostic_lateral_baseline_m':p.get('proactive_diagnostic_lateral_baseline_m',0.),
            'diagnostic_requires_visible_probe':p.get('proactive_diagnostic_requires_visible_probe',False)}
            if proactive else {})
        if p.get('limit_by_remaining_execution_budget',False):
            options['remaining_execution_budget_s']=p['total_budget_s']-self.view_total_s
        choice = self.observation_planner.select(self.checker,pose,probes,self.visited_views,self._gate,
            allow_diagnostic=diagnostic,minimum_lateral_baseline_m=(
                p.get('minimum_lateral_baseline_after_unproductive_m',0.) if self.require_lateral_baseline else 0.),
            localization_model=self._localization_view_model(),**options)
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
        if (self.settings['views'].get('pause_support_advance_clock',False) and
                self.semantic_search_state is not None and self.semantic_search_state['mode']=='advance'):
            self.semantic_search_state['advance_clock_paused_at']=frame.time_s
        probes = np.asarray(choice['probes'],float).reshape(-1,3)
        choice.update(started=frame.time_s,reason=reason,edge_start=pose.tolist(),
                      initial_source_sequence=int(frame.sequence),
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
        choice.update(evidence_anchor_id=self.odometry.anchor_id,evidence_source_pose=np.asarray(pose).tolist(),
                      probes_at_source=probes.tolist(),context_probes_at_source=context.tolist())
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
        if self.settings['views'].get('reanchor_hold_evidence_on_graph_change',False):
            pending=dict(pending,probes=self._current_view_probes(pending,'probes').tolist(),
                         context_probes=self._current_view_probes(pending,'context_probes').tolist())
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
        self._remember_unproductive_probes(pending['probes'])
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

    def _current_view_probes(self,state,name):
        points=np.asarray(state.get(name+'_at_source',state.get(name,[])),float).reshape(-1,3)
        source=state.get('evidence_source_pose')
        if source is None:return points
        source=np.asarray(source)
        corrected=self.odometry.source_pose(state.get('evidence_anchor_id',state['anchor_id']),source)
        return move_points(points,compose(corrected,inverse(source)))

    def _remember_unproductive_probes(self,points):
        self.unproductive_probes=np.asarray(points,float).reshape(-1,3).copy()
        self.unproductive_probe_source=(self.odometry.anchor_id,np.asarray(self.grid.current_pose).copy())

    def _current_unproductive_probes(self):
        if self.unproductive_probe_source is None:return self.unproductive_probes
        anchor,source=self.unproductive_probe_source
        corrected=self.odometry.source_pose(anchor,source)
        return move_points(self.unproductive_probes,compose(corrected,inverse(source)))

    def _reset_view_evidence_baseline(self):
        state=self.view
        for name in ['probes','context_probes']:
            points=self._current_view_probes(state,name)
            state[name]=points.tolist()
            prefix='initial_' if name=='probes' else 'initial_context_'
            state[prefix+'free']=self._measured_probe_free(points).tolist()
            state[prefix+'occupied']=self.grid.evidence_summary(points)['occupied'].tolist()
        state['baseline_reset_after_geometry_change']=True

    def _resume_support_advance_clock(self,frame):
        support=self.semantic_search_state
        if support is not None and support['mode']=='advance' and 'advance_clock_paused_at' in support:
            paused=max(0.,frame.time_s-support.pop('advance_clock_paused_at'))
            support['started']+=paused
            support['last_progress_s']=support.get('last_progress_s',support['started']-paused)+paused
            support['excluded_observation_s']=support.get('excluded_observation_s',0.)+paused
            support.update(progress_pose=self.grid.current_pose.tolist(),progress_anchor_id=self.odometry.anchor_id)

    def _finish_view(self, frame, status):
        state = self.view
        self.view_total_s += frame.time_s-state['started']
        self._resume_support_advance_clock(frame)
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
        critical_gain=bool((current & ~initial).any() or new_occupied.any())
        context_gain=bool((current_context & ~initial_context).any() or new_context_occupied.any())
        strict=self.settings['views'].get('strict_actual_observation_gain',False) and len(probes)>0
        gained=critical_gain if strict else critical_gain or context_gain
        self.observation_effect.update(measured_critical_gain=critical_gain,measured_context_gain=context_gain,
            recovery_gain_scope='actual_blocking_volume' if strict else 'blocking_or_context_volume')
        if strict or gained or status == 'nav3d_measured_observation_complete_replan':
            self.require_lateral_baseline = not gained
            if not gained:self._remember_unproductive_probes(probes)
            else:self.unproductive_probes=None;self.unproductive_probe_source=None
        if state.get('preparatory') and status == 'nav3d_measured_observation_complete_replan':
            self.pending_observation = {k:state[k] for k in
                ['anchor_id','ultimate_hypothesis_pose','probes','predicted_gain','context_probes']}
            for key in ['evidence_anchor_id','evidence_source_pose','probes_at_source','context_probes_at_source']:
                if key in state:self.pending_observation[key]=state[key]
            self.require_lateral_baseline = False
        self.observation_effect['preparatory_prefix_only'] = bool(state.get('preparatory'))
        self.observation_effect['ultimate_view_executed'] = (not bool(state.get('preparatory')) and
            not state.get('early_measured_completion',False) and status == 'nav3d_measured_observation_complete_replan')
        self.observation_effect['early_measured_completion']=bool(state.get('early_measured_completion',False))
        self.view = None
        self.route = None
        self.route_time = -math.inf
        self.status = status
        return np.zeros(2)

    def _critical_view_objective_resolved(self,frame,pose):
        state=self.view;p=self.settings['views']
        if (not p.get('finish_after_measured_critical_gain',False) or state.get('preparatory') or
                state['mode']!='move' or frame.sequence-state.get('initial_source_sequence',frame.sequence)<p['minimum_new_frames']):
            return False
        probes=self._current_view_probes(state,'probes')
        if not len(probes):return False
        initial=np.asarray(state['initial_free'],bool)|np.asarray(state.get('initial_occupied',np.zeros(len(probes))),bool)
        needed=~initial
        if not needed.any():return False
        free=self._measured_probe_free(probes);occupied=self.grid.evidence_summary(probes)['occupied']
        if not (free|occupied)[needed].all():return False
        # The information task is satisfied, not the hypothetical endpoint.
        # Stop on the previously certified brakes, then demand actual stopped
        # frames. Neither the total budget nor the original proof age resets.
        state.update(probes=probes.tolist(),mode='observe',until=frame.time_s+p['hold_s'],
            observed_sequences=[],early_measured_completion=True,actual_early_stop_pose=np.asarray(pose).tolist())
        if self.visited_views and state.get('pose') is not None and np.allclose(self.visited_views[-1],state['pose']):
            self.visited_views[-1]=np.asarray(pose).copy()
        self.status='nav3d_measured_critical_gain_brake_and_confirm'
        return True

    def _execute_observation(self, frame, pose, stopped):
        state = self.view
        p = self.settings['views']
        if self.view_total_s+frame.time_s-state['started'] >= p['total_budget_s']:
            self.stage2_failure = 'nav3d_observation_total_budget_exhausted'
            return self._finish_view(frame,self.stage2_failure)
        if frame.time_s-state['started'] > p['one_view_budget_s']:
            return self._finish_view(frame,'nav3d_observation_timeout')
        if self._critical_view_objective_resolved(frame,pose):return np.zeros(2)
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

    def _target_approach_goal(self,pose,goal):
        p=self.settings.get('target_approach_corridor',{})
        if not p.get('enabled',False):
            return goal,True
        normal=-np.array([math.cos(goal[2]),math.sin(goal[2])])
        tangent=np.array([-normal[1],normal[0]])
        delta=pose[:2]-goal[:2]
        along=float(delta@normal);lateral=float(delta@tangent);yaw=abs(wrap(goal[2]-pose[2]))
        allowed_yaw=p['reset_yaw_rad']
        if p.get('entry_heading_hysteresis',False):
            allowed_yaw=max(allowed_yaw,math.atan2(abs(lateral),max(along,.12))+p['entry_yaw_rad'])
        capture=p.get('forward_capture',{})
        bearing_error=abs(wrap(math.atan2(goal[1]-pose[1],goal[0]-pose[0])-pose[2]))
        capture_geometry=bool(capture.get('enabled',False) and
            along>=capture['minimum_along_m'] and abs(lateral)<=capture['maximum_lateral_m'] and
            bearing_error<=capture['maximum_bearing_rad'])
        forward_capture=bool(self.approach_corridor_prepared and capture_geometry)
        capture_after_entry_heading=False
        if self.approach_corridor_prepared and (
                abs(lateral)>p['reset_lateral_m'] and not forward_capture or
                yaw>allowed_yaw and not (forward_capture and capture.get('keep_prepared_while_goal_forward',False)) or
                along<-.025):
            self.approach_corridor_prepared=False
            self.approach_corridor_phase='position'
        if (abs(lateral)<=p['entry_lateral_m'] and yaw<=p['entry_yaw_rad'] and along>=-.025):
            self.approach_corridor_prepared=True
        entry=goal.copy();entry[:2]+=normal*p['entry_distance_m']
        nominal_entry=entry.copy()
        if p.get('latched_entry_phases',False) and not self.approach_corridor_prepared:
            # A new measured surface or standoff may move the nominal entry
            # across a distance threshold while the robot is turning. Finish
            # that heading subtask before deciding whether lateral adjustment
            # is still required. This state selects goals; it grants no motion.
            if self.approach_corridor_phase=='position' and (
                    np.linalg.norm(entry[:2]-pose[:2])<=p['entry_position_latch_m'] or
                    abs(lateral)<=p['entry_lateral_m'] and along>=-.025):
                self.approach_corridor_phase='heading'
            if self.approach_corridor_phase=='heading':
                if yaw<=p['entry_yaw_rad']:
                    capture_after_entry_heading=bool(
                        capture.get('allow_after_completed_entry_heading',False) and capture_geometry)
                    if (p.get('entry_heading_hysteresis',False) and abs(lateral)<=p['reset_lateral_m'] and along>=-.025 or
                            capture_after_entry_heading):
                        self.approach_corridor_prepared=True
                        forward_capture=bool(capture_geometry)
                    self.approach_corridor_phase='position'
                else:
                    # Recheck the turn at actual measured XY. Never chase a
                    # previous rotation centre or assert that XY did not move.
                    entry[:2]=pose[:2]
        self.approach_corridor_diagnostics=dict(prepared=self.approach_corridor_prepared,
            lateral_m=lateral,along_m=along,yaw_error_rad=yaw,real_goal_se2=goal.tolist(),
            entry_goal_se2=entry.tolist(),nominal_entry_goal_se2=nominal_entry.tolist(),
            phase='prepared' if self.approach_corridor_prepared else self.approach_corridor_phase,
            forward_capture_candidate=forward_capture,capture_bearing_error_rad=bearing_error,
            forward_capture_after_entry_heading=capture_after_entry_heading,
            map_revision=self.grid.revision,motion_authority=False)
        # Preparation is geometric goal selection, not clearance. The lattice,
        # current body sweep, native lease and all brakes still decide motion.
        return (goal if self.approach_corridor_prepared else entry),self.approach_corridor_prepared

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
        if self.preemptive_stop is not None:
            command=self._resume_preemptive_stop(frame,pose,stopped)
            if command is not None:return command
        if self.view is not None:
            return self._execute_observation(frame,pose,stopped)
        if self.pending_observation is not None:
            command = self._resume_observation(frame,pose,stopped)
            if command is not None:
                return command
        assessment,goal = self.docking_candidates.assess(self.target,self.checker,pose)
        if (self.settings['docking'].get('joint_route_selection',False) and self.target.complete_anchor and
                self.target.fix is not None and frame.time_s-self.last_joint_goal_s>=self.settings['replan_period_s']):
            assessment,goal,records=self.docking_candidates.select_connected(
                self.target,self.checker,pose,self.body_planner,assessment,goal)
            self.joint_goal_diagnostics=records;self.last_joint_goal_s=frame.time_s
        self.goal_assessment = assessment
        remembered = (self.target.complete_anchor and self.target.fix is not None and
            0 <= frame.time_s-self.target.fix['time_s'] < self.settings['docking']['target_memory_s'])
        if remembered:self._finish_bearing_confirmation_hold(frame)
        role = 'exploration'
        staged=getattr(self,'staged_approach',None)
        if remembered and staged is not None:
            goal=staged.staging_goal(self)
            role='target_staging_approach'
        elif remembered and assessment['status'] == 'certified_endpoint':
            role = 'target_approach'
            goal,prepared=self._target_approach_goal(pose,goal)
            if not prepared:
                role='target_corridor_entry'
            if (prepared and np.linalg.norm(goal[:2]-pose[:2]) <= self.close['approach_handover_m'] and
                    self.checker.assess(pose)['valid']):
                # The endpoint and the final connector must both be supported.
                connector = self.body_planner.route(self.checker,pose,goal,max_expansions=100)
                if connector['complete']:
                    self.route = connector
                    self.route_goal = goal.copy()
                    self.action_audit=dict(assessment,route_certified=True,planning_goal_role=role,
                        planning_goal_route_certified=True,planning_goal_se2=goal.tolist(),
                        route_map_revision=self.grid.revision)
                    self.status = 'nav3d_brake_for_alignment_handover'
                    if stopped:
                        self.stage = 3
                        self.status = 'nav3d_certified_alignment_handover'
                    return np.zeros(2)
        elif (remembered and assessment['status']=='pending_depth_evidence' and
                self.settings.get('approach_pending_endpoint_with_certified_prefix',False)):
            # Unknown final placement is not a veto on a separately certified
            # prefix toward it. Stage 3 still requires the entire endpoint AND
            # its connector; every executed prefix has the usual body/lease
            # proof and every native early-braking branch.
            role = 'target_pending_evidence_approach'
            goal,prepared=self._target_approach_goal(pose,goal)
            if not prepared:
                role='target_corridor_entry'
        elif remembered and assessment['status'] in ('pending_depth_evidence','rejected_obstacle','rejected_map_boundary'):
            self.approach_corridor_prepared=False
            self.approach_corridor_phase='position'
            self.approach_corridor_diagnostics=None
            goal = self._observation_approach_goal(pose,goal)
            role = 'target_observation_approach'
        else:
            goal = None
            self.approach_corridor_prepared=False
            self.approach_corridor_phase='position'
            self.approach_corridor_diagnostics=None
        if not remembered:
            guidance=self._semantic_search_guidance(frame,pose,stopped)
            if guidance is not None:
                if guidance.get('hold'):
                    self.status='nav3d_semantic_support_stopped_observation';return np.zeros(2)
                goal=guidance['goal'];role=guidance['role']
        if remembered and self.semantic_search_state is not None:
            if self.semantic_search_state['mode'] in ('turn','hold','advance_heading'):
                self.view_total_s+=frame.time_s-self.semantic_search_state['started']
            self.semantic_search_state=None
        exploratory=bool(not remembered and (
            not self.settings.get('proactive_views_only_for_unguided_exploration',False) or role=='exploration'))
        if role in ('semantic_support_heading','semantic_support_advance_heading'):
            command=np.array([0.,float(np.clip(wrap(goal[2]-pose[2])*1.5,-.25,.25))])
            duration=(abs(wrap(goal[2]-pose[2]))/max(abs(command[1]),1e-9)
                      if role=='semantic_support_advance_heading' else .4)
            state=self.semantic_search_state
            prefix=bool(role=='semantic_support_advance_heading' and state is not None and
                state.get('mode')=='advance_heading' and
                self.settings['semantic_search'].get('certified_heading_prefix_after_initial_turn',False) and
                state.get('heading_initial_full_turn'))
            if prefix:duration=min(duration,.4)
            model=self._localization_view_model()
            commands=[command]
            if prefix and self.settings['semantic_search'].get('adaptive_heading_prefix_rate',False):
                for rate in self.settings['semantic_search'].get('heading_prefix_rates_rad_s',[.25,.12,.06]):
                    slower=np.array([0.,math.copysign(min(abs(command[1]),abs(rate)),command[1])])
                    if not any(np.array_equal(slower,old) for old in commands):commands.append(slower)
            for candidate in commands:
                supported=(model is None or not model.available or model.path_support(pose,[(candidate,duration)])>=model.settings['minimum_support'])
                if supported and self.checker.motion(pose,candidate,duration) and self._gate(pose,candidate):
                    if (state is not None and state.get('mode')=='advance_heading' and
                            self.settings['semantic_search'].get('certified_heading_prefix_after_initial_turn',False)):
                        state['heading_current_check']=dict(source_sequence=frame.sequence,source_time_s=frame.time_s,
                            map_revision=self.grid.revision,horizon_s=duration,full_remaining_turn=not prefix,
                            selected_angular_rate_rad_s=abs(float(candidate[1])),
                            whole_future_path_authority=False,motion_authority='current_native_lease_only')
                    self.status='nav3d_certified_semantic_support_heading';return candidate
            return self._begin_observation(frame,pose,stopped,goal,'semantic_heading_needs_measured_evidence')
        task_priority=self.settings.get('task_motion_before_lateral_observation',False)
        retry_measured_task=(self.settings.get('retry_measured_task_after_unproductive_view',False) and
            goal is not None and role=='semantic_support_approach')
        if (self.settings['views'].get('require_lateral_before_unconfirmed_exploration',False) and
                not remembered and not retry_measured_task):
            task_priority=False
        if self.require_lateral_baseline and not task_priority and not (
                role in ('target_approach','target_pending_evidence_approach','target_corridor_entry') and
                self.settings.get('prefer_certified_target_progress',False)):
            return self._begin_observation(frame,pose,stopped,goal,'measured_view_requires_lateral_baseline')
        entry_position_phase=(role=='target_corridor_entry' and (
            self.approach_corridor_diagnostics['phase']=='position' if
            self.settings['target_approach_corridor'].get('latched_entry_phases',False) else
            np.linalg.norm(goal[:2]-pose[:2])>self.settings['target_approach_corridor'].get('position_phase_radius_m',.12)))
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
        if (role=='target_corridor_entry' and not entry_position_phase and
                self.settings['target_approach_corridor'].get('latched_entry_phases',False)):
            self.route=None
            self.route_goal=goal.copy()
            self.action_audit=dict(assessment,route_certified=False,planning_goal_role=role,
                planning_goal_route_certified=False,planning_goal_se2=goal.tolist(),route_map_revision=None)
            error=wrap(goal[2]-pose[2])
            command=np.array([0.,float(np.clip(error*1.5,-.25,.25))])
            model=self._localization_view_model()
            supported=(model is None or not model.available or
                model.path_support(pose,[(command,.4)])>=model.settings['minimum_support'])
            if supported and self._gate(pose,command):
                self.status='nav3d_certified_entry_final_heading_prefix'
                return command
        if entry_position_phase and self.settings['target_approach_corridor'].get('prepare_position_heading',False):
            bearing=math.atan2(goal[1]-pose[1],goal[0]-pose[0])
            error=wrap(bearing-pose[2])
            if abs(error)>.25:
                command=np.array([0.,float(np.clip(error*1.5,-.25,.25))])
                model=self._localization_view_model()
                supported=(model is None or not model.available or
                    model.path_support(pose,[(command,.4)])>=model.settings['minimum_support'])
                if supported and self._gate(pose,command):
                    self.status='nav3d_certified_entry_heading_prefix'
                    return command
        goals = [goal] if goal is not None else self._exploration_goals(pose)
        require_goal_yaw=(not entry_position_phase and role in (
            'target_approach','target_pending_evidence_approach','target_corridor_entry','target_observation_approach'))
        if self.settings.get('transit_goal_heading',False):
            # Observation poses are positional waypoints, not docking poses.
            # Close to a real endpoint the connector still requires final yaw.
            if role=='target_observation_approach':
                require_goal_yaw=False
            elif role in ('target_approach','target_pending_evidence_approach') and np.linalg.norm(goal[:2]-pose[:2]) > self.close['approach_handover_m']:
                require_goal_yaw=False
        if role=='semantic_support_heading':require_goal_yaw=True
        retained_goal=goal if goal is not None else goals[0] if len(goals)==1 else None
        retain_proposal=self._retain_proposal_route(pose,retained_goal,require_goal_yaw)
        proposal_finished=bool(self.route and self.route.get('proposal_only',False) and not retain_proposal)
        continue_search=bool(self.settings['search'].get('resume_proposals_across_map_updates',False) and
            stopped and self.route and self.route.get('search_pending',False) and len(self.route['path'])<2)
        if (self.route is None or proposal_finished or not retain_proposal and (
                frame.time_s-self.route_time >= self.settings['replan_period_s'] or continue_search) or
                self.route.get('requires_goal_yaw',require_goal_yaw)!=require_goal_yaw or
                self.route_goal is None or goal is not None and np.linalg.norm(goal[:2]-self.route_goal[:2]) > .10):
            self.route = None
            for candidate in goals[:3]:
                trial = self.body_planner.route(self.checker,pose,candidate,
                    require_yaw=require_goal_yaw)
                if self.route is None or trial['progress_m'] > self.route['progress_m']:
                    self.route = trial
                    self.route_goal = candidate.copy()
                if trial['complete'] or trial['progress_m'] >= .10:
                    break
            self.route_time = frame.time_s
        route_current_complete=bool(self.route and self.route['complete'] and self.route['map_revision']==self.grid.revision)
        same_docking_goal=(self.route_goal is not None and 'goal_se2' in assessment and
                           np.allclose(self.route_goal,assessment['goal_se2'],atol=1e-6,rtol=0.))
        self.action_audit = dict(assessment,route_certified=bool(role=='target_approach' and
                                assessment['status']=='certified_endpoint' and route_current_complete and same_docking_goal and
                                self.route.get('requires_goal_yaw',True)),
                                planning_goal_role=role,planning_goal_route_certified=route_current_complete,
                                planning_goal_se2=None if self.route_goal is None else self.route_goal.tolist(),
                                route_map_revision=None if self.route is None else self.route['map_revision'])
        waypoint = route_waypoint(self.route,pose)
        if waypoint is None:
            if (self.settings['search'].get('resume_proposals_across_map_updates',False) and stopped and
                    self.route and self.route.get('search_pending',False)):
                self.status='nav3d_search_continues_with_new_depth';return np.zeros(2)
            if role=='target_corridor_entry':
                guidance=self.route_goal.copy()
                if entry_position_phase:
                    guidance[2]=math.atan2(guidance[1]-pose[1],guidance[0]-pose[0])
                command=self._toward(pose,guidance,speed=.06)
                if command is not None:
                    self.status='nav3d_certified_entry_pose_prefix'
                    return command
            command = self._certified_incremental_prefix(pose,self.route_goal)
            if command is not None:
                self.status = ('nav3d_certified_incremental_turn_prefix' if command[0]==0 else
                               'nav3d_certified_incremental_prefix')
                return self._guard_exploration_prefix(frame,pose,stopped,self.route_goal,command,exploratory)
            if self.route is not None and self.route['blocker'] is not None:
                self.blocker=self.route['blocker']
            elif self.settings.get('task_motion_before_lateral_observation',False) and self.route and self.route.get('exit_reason') in (
                    'soft_wall_budget_exhausted','expansion_limit_exhausted'):
                # Budget truncation supplies no measured obstacle or unknown
                # volume. Keep acquiring depth while the planner can retry.
                self.status='nav3d_search_budget_without_evidence_blocker'
                return np.zeros(2)
            return self._begin_observation(frame,pose,stopped,self.route_goal,'route_evidence_boundary')
        command = (self._proposal_route_command(pose,waypoint) if self.route.get('proposal_only',False) else
                   self._toward(pose,waypoint))
        if command is None:
            command = self._certified_incremental_prefix(pose,waypoint)
            if command is not None:
                self.status = 'nav3d_certified_incremental_prefix'
                return self._guard_exploration_prefix(frame,pose,stopped,self.route_goal,command,exploratory)
            return self._begin_observation(frame,pose,stopped,self.route_goal,'local_body_sweep_blocked')
        p = self.settings['views']
        if p.get('stop_before_proactive_search',False):
            self.status='nav3d_'+role
            return self._guard_exploration_prefix(frame,pose,stopped,self.route_goal,command,exploratory)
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

    def _record_semantic_heading_certificate(self,frame,command):
        state=self.semantic_search_state
        if (not self.settings.get('semantic_search',{}).get('certified_heading_prefix_after_initial_turn',False) or
                state is None or state.get('mode')!='advance_heading' or not command.any() or
                self.status!='nav3d_certified_semantic_support_heading'):
            return
        check=state.get('heading_current_check',{})
        if check.get('source_sequence')==frame.sequence and check.get('full_remaining_turn'):
            # Record only after current-frame localization and the final native
            # lease pass. This historical planning proof grants no future edge.
            state.setdefault('heading_initial_full_turn',dict(check,motion_authority=False))

    def _align(self, frame, pose, stopped):
        assessment,_ = self.docking_candidates.assess(self.target,self.checker,pose)
        self.goal_assessment = assessment
        if assessment['status'] != 'certified_endpoint':
            self.stage = 2
            self.arrival_frames = []
            self.route = None
            self.status = 'nav3d_endpoint_changed_replan'
            return np.zeros(2)
        if self.settings.get('forward_alignment_recovery',False) and self.target.confirmed(frame.time_s):
            goal=self.target.goal();forward=np.array([math.cos(goal[2]),math.sin(goal[2])])
            if (goal[:2]-pose[:2])@forward < -self.close['longitudinal_tolerance_m']:
                self.stage=2;self.route=None;self.arrival_frames=[]
                self.approach_corridor_prepared=False;self.approach_corridor_phase='position'
                self.status='nav3d_close_goal_behind_forward_only_replan'
                return np.zeros(2)
        return super()._align(frame,pose,stopped)

    def _guard_current_support_range(self,frame,pose,command):
        # Entry positioning uses its independently checked transit pose. The
        # range interlock applies after preparation, when closing the final
        # gap, and during precision alignment. It must not strand an entry
        # manoeuvre while the camera is facing away from the support.
        if self.stage==2 and not self.approach_corridor_prepared:return command
        p=self.settings.get('current_support_geometry',{})
        if (not p.get('require_current_near_forward',False) or command[0]<=0 or
                not self.target.complete_anchor or self.target.fix is None or self.category not in p['categories']):return command
        goal=self.target.goal()
        old_time=self.target.fix.get('geometry_source_time_s',self.target.fix['time_s'])
        if (np.linalg.norm(goal[:2]-pose[:2])<=p['near_goal_distance_m'] and
                self.target.current_support.planning_geometry(self.target.fix) is None and
                frame.time_s-old_time>p['maximum_age_s']):
            # Forward capture can leave a large heading error near the table.
            # Keep the range interlock, but complete the ordinary docking
            # heading first so current RGB-D can see the support again.
            # The remembered normal selects a heading; only the current body
            # sweep, current-view guard and native brakes authorize rotation.
            if (p.get('recover_heading_when_stale',False) and
                    0<=frame.time_s-self.target.fix['time_s']<self.settings['docking']['target_memory_s']):
                error=wrap(goal[2]-pose[2])
                tolerance=self.settings['target_approach_corridor']['entry_yaw_rad']
                limit=.2 if self.stage==3 else .25
                turn=np.array([0.,float(np.clip(error*1.5,-limit,limit))])
                if abs(error)>tolerance and self._gate(pose,turn):
                    self.route=None;self.status='nav3d_certified_current_support_heading_recovery'
                    return turn
            self.route=None;self.status='nav3d_current_support_measurement_required'
            return np.zeros(2)
        return command

    def step_native(self, frame, applied_vw=(0.,0.)):
        """Localize, map, semantic-update, decide, then certify in that order."""
        wall_started=time.perf_counter()
        timing={}
        applied = np.asarray(applied_vw,float)
        if applied.shape != (2,) or not np.isfinite(applied).all():
            raise ValueError('Invalid receiver actuator feedback')
        self.current_applied = applied
        self.native_frame = frame.validate(self.config)
        self.current_frame_view_diagnostics=None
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
        self.odometry.allow_local_graph_optimization=bool(np.max(abs(applied))<.005)
        self.odometry.suspend_loop_closure = bool(
            self.settings.get('defer_normal_loops_during_observation_motion',False) and
            self.view is not None and self.view.get('mode')=='move')
        self.odometry.stationary_rotation = self.stage == 1 and self.config['development']['startup']['constrain_pose_to_stationary_rgbd_yaw']
        if self.settings['slam'].get('stationary_pivot_during_navigation_enabled',False):
            pivot=self.odometry.navigation_pivot_allowed(frame.time_s,applied,
                getattr(self,'_previous_localization_request',None))
            if self.stage>=2:self.odometry.stationary_rotation=pivot
        aligned = self.adapter.aligned_depth_grid(frame)
        timing['sensor_alignment_s']=time.perf_counter()-wall_started
        phase_started=time.perf_counter()
        tracking = self.odometry.step(aligned)
        timing['localization_s']=time.perf_counter()-phase_started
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
            phase_started=time.perf_counter()
            self.grid.integrate(aligned,pose)
            timing['mapping_s']=time.perf_counter()-phase_started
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
                    self._resume_support_advance_clock(frame)
                    if (self.settings['views'].get('strict_actual_observation_gain',False) and
                            len(self.view.get('probes',[]))>0):
                        self._remember_unproductive_probes(self._current_view_probes(self.view,'probes'))
                        self.require_lateral_baseline=True
                        self.observation_effect=dict(status='observation_gain_not_certified_after_map_correction',
                            map_correction_is_measured_gain=False,actual_gain_evaluation_completed=False)
                self.route = None
                if keep_hold:
                    if self.settings['views'].get('reanchor_hold_evidence_on_graph_change',False):
                        self._reset_view_evidence_baseline()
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
                    self.approach_corridor_prepared = False
                    self.approach_corridor_phase = 'position'
                    self.pending_observation = None
                    self.unproductive_probes = None
                    self.unproductive_probe_source = None
                    self.exploration_departure = None
            if hasattr(self,'update_semantics'):
                phase_started=time.perf_counter();self.update_semantics(frame,pose)
                timing['semantics_s']=time.perf_counter()-phase_started
            elif self.native_detector is not None and frame.time_s-self.last_detection_s >= self.config['perception']['period_s']-1e-8:
                phase_started=time.perf_counter()
                detections=self.native_detector.detect(frame,self.category)
                self.target.identity_landmarks=(frame.sequence,frame.time_s,
                    getattr(self.native_detector,'last_identity_landmarks',[]))
                if self.settings.get('semantic_experiment',{}).get('sink_parts',{}).get('retain_known_faucet',False):
                    self.target.current_support.now=frame.time_s
                    self.target.current_support.budget=self.grid.pose_budget
                self.target_bearings.observe(frame,pose,detections)
                self.target.update_native(frame,pose,detections)
                search=self.settings.get('semantic_search',{})
                if search.get('enabled',False) and self.category in search.get('categories',['board']):
                    self.semantic_search_memory.observe(frame,pose,getattr(self.native_detector,'last_surfaces',[]),
                        self.adapter,self.odometry)
                timing['semantics_s']=time.perf_counter()-phase_started
                self.last_detection_s = frame.time_s
            phase_started=time.perf_counter()
            if self.stage>=2:
                self.target.current_support.update(frame,pose,self.target.fix,self.category,
                    self.target.complete_anchor,self.grid.pose_budget)
            timing['current_support_geometry_s']=time.perf_counter()-phase_started
            phase_started=time.perf_counter()
            if changed or self.odometry.relocalized:
                self.arrival_frames = []
                self.status = 'nav3d_geometry_changed_brake_and_revalidate'
            elif self.stage == 1:
                command = self._startup(aligned,pose,applied,stopped)
            elif self.stage == 2:
                command = self._travel(frame,pose,stopped)
            else:
                command = self._align(aligned,pose,stopped)
            command=self._guard_current_support_range(frame,pose,command)
            command=self._guard_current_frame_view(frame,pose,command)
            timing['planning_and_control_s']=time.perf_counter()-phase_started
            if command[0] < 0 and not getattr(self,'_reverse_command_allowed',lambda command:False)(command):
                raise RuntimeError('Stage-2 navigation has no reverse authority')
            phase_started=time.perf_counter()
            if command.any() and not self._lease_safe(pose,applied,command):
                self.blocker = self.checker.diagnostic()
                command[:] = 0
                self.status = 'nav3d_native_lease_not_certified'
            timing['final_lease_check_s']=time.perf_counter()-phase_started
            self._record_semantic_heading_certificate(frame,command)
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
            self._update_zero_progress_timeout(frame,command,tracking.tracked)
        phase_started=time.perf_counter()
        self.goal_assessment = self._packet_goal_assessment(tracking.tracked)
        timing['endpoint_assessment_s']=time.perf_counter()-phase_started
        timing['total_s']=time.perf_counter()-wall_started
        self._previous_localization_request=command.copy()
        support=None if self.target.fix is None else self.target.current_support.planning_geometry(self.target.fix)
        if support is not None:
            support={k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in support.items()}
        return dict(method_revision=self.settings['revision'],policy_revision=self.settings['revision'],
            observation_sequence=frame.sequence,clock_id='local_monotonic',
            map_revision=self.grid.revision,geometry_epoch=self.grid.geometry_epoch,
            all_early_brakes_certified=bool(command.any()),
            computation_timings_s=timing,observation_wall_monotonic_s=wall_started,
            decision_wall_monotonic_s=time.perf_counter(),source_evidence_quality=self.grid.source_eligibility(),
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
            stage2_preemptive_stop=self.preemptive_stop,
            stage2_exploration_departure=self.exploration_departure,
            stage2_exploration_corridors=self.exploration_corridors,
            stage2_observation_tasks=self.observation_tasks.diagnostics(),
            stage2_joint_goal_queries=self.joint_goal_diagnostics,
            stage2_observation_approach=self.observation_approach_diagnostics,
            stage2_semantic_search=dict(state=self.semantic_search_state,
                evidence=self.semantic_search_memory.diagnostics(),last_effect=self.semantic_observation_effect,
                candidate_queries=self.semantic_support_queries,
                **(dict(inspection_retry=self.semantic_inspection_retry) if
                    self.settings.get('semantic_inspection_progress',{}).get('enabled',False) else {})),
            stage2_target_bearing_views=self.target_bearings.diagnostics(),
            stage2_target_bearing_confirmation=getattr(self,'bearing_confirmation_hold',None),
            stage2_approach_corridor=self.approach_corridor_diagnostics,
            current_support_geometry=support,
            stage2_target_identity=dict(rejected_candidates=getattr(self.target,'rejected_identity_candidates',0),
                last_rejection=getattr(self.target,'last_identity_rejection',None)),
            stage2_target_association=getattr(self.target,'association_diagnostics',None),
            stage2_localization_view_prediction=self.localization_view_diagnostics,
            stage2_current_frame_view_prediction=self.current_frame_view_diagnostics,
            initial_target_view_prepared=self.initial_target_view_prepared,
            measured_observation_effect=self.observation_effect,docking_candidate_assessment=self.goal_assessment,
            docking_candidates=self.docking_candidates.last,action_goal_assessment=self.action_audit,
            target_confirmed=self.target.confirmed(frame.time_s),target_identity_anchor=self.target.complete_anchor,
            goal_category=self.category,desired_front_standoff_m=.12,heading_tolerance_rad=.012,
            semantic_detector_enabled=self.native_detector is not None,lidar_used=False,oracle_used=False,
            startup_clearance_prior_enabled=True,route_projection_authorizes_motion=False,
            three_stage_experiment=True,cleared_start_departure_prior=True,
            stationary_pose_constraint_during_startup=self.stage==1 and self.odometry.stationary_rotation,
            stationary_pose_constraint_during_navigation=self.stage>=2 and self.odometry.stationary_rotation,
            stationary_navigation_constraint=getattr(self.odometry,'navigation_pivot_diagnostic',None),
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
