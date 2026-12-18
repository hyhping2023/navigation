"""Public observations deliberately contain no simulator state or sensor depth."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import json
from pathlib import Path
import numpy as np


class Action(IntEnum):
    TURN_LEFT = 0
    TURN_RIGHT = 1
    FORWARD = 2
    BACKWARD = 3
    PAUSE = 4
    ARRIVE = 5


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else Path(__file__).parents[1] / "config/method.json"
    result = json.loads(path.read_text())
    if result["action_contract"] not in ("differential_six_v1","continuous_goal_exclusive_v1","continuous_curvature_v1"):
        raise ValueError("Incompatible action vocabulary")
    if result["action_contract"]=="differential_six_v1" and result["action_names"] != [a.name for a in Action]:
        raise ValueError("Incompatible action vocabulary")
    if result.get('practical_motion',{}).get('enabled'):
        execution=result['execution'];lease=execution.get('command_lease_s',0.)
        if (result['action_contract']!='continuous_curvature_v1' or not np.isfinite(lease)
                or not 1./execution['observation_hz']<=lease<=.20
                or result['navigation_safety']['prediction_horizon_s']<lease+1./execution['control_hz']):
            raise ValueError('Practical motion requires a bounded receiver lease and matching safety horizon')
        practical=result['practical_motion'];extra=practical.get('planning_extra_margin_m',0.)
        if not np.isfinite(extra) or extra<0.:
            raise ValueError('Planning clearance reserve must be finite and nonnegative')
        if practical.get('current_scan_stop_recovery'):
            stop=practical.get('scan_stop_margin_m',float('nan'))
            normal=result['robot']['obstacle_margin_m']+result['curvature']['local_geometry_margin_m']
            if not np.isfinite(stop) or not result['navigation_safety']['escape_hard_margin_m']<=stop<=normal:
                raise ValueError('Current-scan stop clearance must lie between hard recovery and ordinary margins')
        if practical.get('cached_parking_geometry'):
            memory=practical.get('parking_geometry_memory_s',0.)
            if not result.get('target_depth',{}).get('enabled') or not np.isfinite(memory) or not 0.<memory<=45.:
                raise ValueError('Cached parking geometry needs target depth and a bounded memory')
    if result.get('geometry',{}).get('backend')=='laser_icp':
        if (not result.get('lidar',{}).get('enabled') or result['geometry'].get('depth_provider')!='disabled'
                or result.get('rgb_height_guard',{}).get('enabled') or result.get('metric_front',{}).get('enabled')
                or not result.get('practical_motion',{}).get('enabled')):
            raise ValueError('Laser-only navigation requires C1, disabled RGB depth/height veto and practical motion')
    perception=result.get('perception',{})
    startup=result.get('adaptive_startup',{})
    if startup.get('enabled'):
        if not (result.get('practical_motion',{}).get('enabled')
                and result.get('geometry',{}).get('backend')=='laser_icp'
                and result.get('forward_navigation',{}).get('enabled')):
            raise ValueError('Adaptive startup requires forward-only practical C1 navigation')
        limits={'coverage_stall_s':(1.,3.),'maximum_startup_s':(10.,30.),
                'target_evidence_age_s':(.3,2.),'route_probe_interval_s':(.5,2.),
                'route_probe_budget_s':(.05,.65),'relocation_speed_m_s':(.06,.20),
                'relocation_timeout_s':(3.,10.),'blocked_wait_s':(1.,3.)}
        for key,(lo,hi) in limits.items():
            value=startup.get(key,float('nan'))
            if not np.isfinite(value) or not lo<=value<=hi:
                raise ValueError('Invalid adaptive startup limit: '+key)
        distances=startup.get('relocation_distances_m',[])
        if (type(startup.get('maximum_relocations')) is not int
                or not 1<=startup['maximum_relocations']<=2
                or type(startup.get('allow_verified_target_exit')) is not bool
                or not distances or not all(np.isfinite(d) and .20<=d<=.35 for d in distances)):
            raise ValueError('Adaptive startup needs bounded forward relocation and explicit target-exit policy')
        if type(startup.get('current_scan_stop_recovery',False)) is not bool:
            raise ValueError('Adaptive startup controlled-stop recovery must be boolean')
    egress=result.get('startup_egress',{})
    if egress.get('enabled'):
        if not startup.get('enabled') or startup['allow_verified_target_exit']:
            raise ValueError('Three-stage startup egress requires panorama before navigation')
        for key,lo,hi in (('maximum_radius_m',.20,.50),('maximum_speed_m_s',.04,.15),
                          ('maximum_unknown_padding_fraction',.01,.15),('maximum_total_distance_m',.2,.70)):
            value=egress.get(key,float('nan'))
            if not np.isfinite(value) or not lo<=value<=hi:
                raise ValueError('Invalid startup egress bound: '+key)
        if type(egress.get('maximum_probe_steps')) is not int or not 1<=egress['maximum_probe_steps']<=4:
            raise ValueError('Startup egress observation probes must be bounded')
        if type(egress.get('rotation_unknown_padding',False)) is not bool:
            raise ValueError('Startup rotation padding policy must be boolean')
    reverse=result.get('startup_reverse_reobserve',{})
    if reverse.get('enabled'):
        if not egress.get('enabled') or startup.get('allow_verified_target_exit'):
            raise ValueError('Startup reverse requires bounded egress and a complete panorama')
        for key,lo,hi in (('speed_m_s',.02,.06),('maximum_total_reverse_m',.05,.20),
                          ('settle_s',.2,.5),('observe_s',.3,1.),('timeout_s',2.,5.)):
            value=reverse.get(key,float('nan'))
            if not np.isfinite(value) or not lo<=value<=hi:
                raise ValueError('Invalid startup reverse bound: '+key)
        distances=reverse.get('distances_m',[])
        if (type(reverse.get('maximum_attempts')) is not int
                or not 1<=reverse['maximum_attempts']<=2 or not distances
                or not all(np.isfinite(d) and .05<=d<=.10 for d in distances)):
            raise ValueError('Startup reverse requires 5--10cm distances and at most two attempts')
    observation=result.get('startup_active_observation',{})
    if observation.get('enabled'):
        if (not egress.get('enabled') or startup.get('allow_verified_target_exit')
                or reverse.get('enabled')):
            raise ValueError('Active startup observations need bounded egress and exclusive recovery ownership')
        if type(observation.get('allow_checked_incremental_panorama',False)) is not bool:
            raise ValueError('Incremental panorama admission must be an explicit boolean')
        for key in ('joint_escape_search', 'exact_body_query', 'goal_directed_route', 'retain_certified_brake',
                    'command_odometry_budget', 'admit_reached_rotation_site', 'time_aware_route',
                    'peek_after_relocation', 'bounded_exploration', 'progressive_peeks', 'clearance_exploration',
                    'precise_short_moves', 'fine_route_fallback', 'resume_interrupted_moves',
                    'require_fine_goal_arrival','targeted_observation','efficient_route_search','retain_rotation_goal',
                    'preserve_station_panorama'):
            if type(observation.get(key, False)) is not bool: raise ValueError('Invalid startup option: '+key)
        speed=observation.get('panorama_speed_rad_s',.7)
        if not np.isfinite(speed) or not .7<=speed<=result['execution']['angular_speed_rad_s']:
            raise ValueError('Panorama speed must remain inside the execution angular-speed limit')
        if observation.get('preserve_station_panorama') and not observation.get('command_odometry_budget'):
            raise ValueError('Panorama resumption requires receiver-model translation accounting')
        if observation.get('efficient_route_search'):
            limit=observation.get('route_wall_limit_s',float('nan'))
            if not np.isfinite(limit) or not 4.<=limit<=30.:
                raise ValueError('Efficient startup search requires a finite 4--30s wall budget')
        if observation.get('time_aware_route'):
            reserve=observation.get('panorama_reserve_s',float('nan'))
            if not np.isfinite(reserve) or not 10.<=reserve<=15.:
                raise ValueError('Timed startup routes must reserve a complete panorama and stopped recheck')
            early=observation.get('early_rotation_reserve_m',0.)
            if not np.isfinite(early) or not 0.<=early<=.03:
                raise ValueError('Invalid early rotation-site reserve')
        if observation.get('joint_escape_search'):
            for key,lo,hi in (('rotation_reserve_rad',.02,.08), ('translation_reserve_m',.005,.02)):
                value=observation.get(key,float('nan'))
                if not np.isfinite(value) or not lo<=value<=hi: raise ValueError('Invalid startup reserve: '+key)
        for key,lo,hi in (('peek_angle_rad',.08,.26),('maximum_peek_travel_rad',.4,2.),
                          ('forward_speed_m_s',.04,.10),('reverse_speed_m_s',.02,.06),
                          ('maximum_reverse_m',.06,.20),('action_timeout_s',2.,5.),
                          ('settle_s',.2,.5),('observe_s',.3,1.)):
            value=observation.get(key,float('nan'))
            if not np.isfinite(value) or not lo<=value<=hi:
                raise ValueError('Invalid active startup observation bound: '+key)
        for key,maximum in (('maximum_peek_actions',6),('maximum_translation_actions',4),
                            ('maximum_reverse_actions',2)):
            if type(observation.get(key)) is not int or not 1<=observation[key]<=maximum:
                raise ValueError('Unbounded active startup observation actions: '+key)
        for key,lo,hi in (('forward_distances_m',.05,.15),('reverse_distances_m',.05,.10)):
            if observation.get('joint_escape_search'):lo=.02
            distances=observation.get(key,[])
            if not distances or not all(np.isfinite(d) and lo<=d<=hi for d in distances):
                raise ValueError('Invalid active startup observation distances: '+key)
    edge=result.get('edge_alignment',{})
    if edge.get('enabled'):
        if not (result['geometry']['backend']=='laser_icp' and result.get('target_depth',{}).get('enabled')
                and result.get('practical_motion',{}).get('cached_parking_geometry')):
            raise ValueError('Edge alignment requires target-associated C1 geometry and cached parking')
        for key in ('minimum_span_m','maximum_rmse_m','confirmation_span_s','confirmation_memory_s',
                    'maximum_normal_spread_rad','maximum_center_spread_m','selected_memory_s',
                    'revision_hold_s','revision_angle_rad','revision_lateral_m','route_lateral_tolerance_m',
                    'capture_lateral_tolerance_m','heading_tolerance_rad','visual_bearing_tolerance_rad',
                    'maximum_visual_trim_rad','minimum_position_correction_m','maximum_position_correction_m'):
            if not np.isfinite(edge[key]) or edge[key]<=0.:raise ValueError('Invalid edge alignment limit: '+key)
        if (edge['minimum_points']<10 or edge['confirmation_scans']<3
                or not edge['confirmation_span_s']<=edge['revision_hold_s']<=edge['confirmation_memory_s']
                or edge['selected_memory_s']>result['practical_motion']['parking_geometry_memory_s']
                or edge['maximum_visual_trim_rad']>=edge['heading_tolerance_rad']
                or edge['heading_tolerance_rad']>.12 or edge['visual_bearing_tolerance_rad']>.20
                or edge['capture_lateral_tolerance_m']>edge['route_lateral_tolerance_m']
                or edge['route_lateral_tolerance_m']>.06
                or not 0.<edge['minimum_position_correction_m']<edge['maximum_position_correction_m']<=.30
                or edge['maximum_geometry_revisions'] not in (0,1)
                or edge['maximum_position_corrections'] not in (0,1)):
            raise ValueError('Edge alignment must use bounded pose tolerances and at most one correction')
        if edge.get('current_pose_capture'):
            memory=edge.get('candidate_memory_s',float('nan'));slack=edge.get('capture_standoff_slack_m',float('nan'))
            if (not np.isfinite(memory) or not edge['confirmation_memory_s']<=memory<=8.
                    or memory>edge['selected_memory_s'] or not np.isfinite(slack) or not 0.<slack<=.20):
                raise ValueError('Current-pose parking requires bounded candidate memory and distance slack')
        if 'current_pose_lateral_tolerance_m' in edge:
            lateral=edge['current_pose_lateral_tolerance_m']
            if (not edge.get('current_pose_capture') or not np.isfinite(lateral)
                    or not edge['capture_lateral_tolerance_m']<=lateral<=.12):
                raise ValueError('Current-pose lateral bound must preserve the final angular and body constraints')
        if 'current_pose_after_failed_routes' in edge:
            minimum=edge['current_pose_after_failed_routes']
            if not edge.get('current_pose_capture') or type(minimum) is not int or not 0<=minimum<=3:
                raise ValueError('Current-pose fallback requires a bounded integer count of failed joint routes')
    if perception.get('async_search') and not result.get('curvature',{}).get('async_target_updates'):
        raise ValueError('Asynchronous search requires the bounded background perception worker')
    if 'sweep_yaw_rad' in perception:
        angular=perception['sweep_yaw_rad'];period=perception.get('minimum_period_s',0.)
        if not np.isfinite(angular) or angular<=0. or not np.isfinite(period) or not 0.<period<=perception['period_s']:
            raise ValueError('Angular detection cadence needs a positive yaw gap and bounded minimum period')
    target_depth=result.get('target_depth',{})
    if target_depth.get('enabled'):
        if result['geometry']['backend']!='laser_icp' or result['geometry']['depth_provider']!='disabled':
            raise ValueError('Target-only depth requires an independent laser-only navigation geometry')
        if target_depth.get('provider')!='moge2' or target_depth.get('use_for_occupancy') is not False:
            raise ValueError('Target depth must be MoGe2 and cannot modify occupancy')
        for key in ('minimum_depth_m','maximum_depth_m','minimum_uncertainty_m','relative_uncertainty',
                    'confirmation_memory_s','confirmation_span_s','confirmation_spread_m'):
            if not np.isfinite(target_depth[key]) or target_depth[key]<=0.:raise ValueError('Invalid target-depth setting: '+key)
        if (not 0.<target_depth['minimum_valid_fraction']<=1.
                or target_depth['minimum_depth_m']>=target_depth['maximum_depth_m']
                or type(target_depth['erosion_pixels']) is not int or target_depth['erosion_pixels']<0
                or target_depth['minimum_pixels']<1 or target_depth['confirmation_observations']<2):
            raise ValueError('Invalid target depth mask or confirmation limits')
        if target_depth.get('guard_background_support'):
            if (not np.isfinite(target_depth['background_plane_tolerance_m'])
                    or target_depth['background_plane_tolerance_m']<0.
                    or not np.isfinite(target_depth['orientation_memory_s'])
                    or not 0.<target_depth['orientation_memory_s']<=5.):
                raise ValueError('Invalid target background plane guard')
        if 'bearing_tangent_max_condition' in target_depth:
            condition=target_depth['bearing_tangent_max_condition']
            if not np.isfinite(condition) or condition<1.:raise ValueError('Invalid bearing refinement conditioning limit')
    safety=result.get('navigation_safety',{})
    if safety.get('relocate_stalled_survey'):
        stall=safety.get('survey_coverage_stall_s',float('nan'))
        if not np.isfinite(stall) or not 0.<stall<30.:raise ValueError('Invalid startup coverage stall interval')
    return result


@dataclass(frozen=True)
class Observation:
    rgb: np.ndarray
    time_s: float
    previous_action: Action = Action.PAUSE

    def __post_init__(self):
        if self.rgb.ndim!=3 or self.rgb.shape[2]!=3 or min(self.rgb.shape[:2])<2 or self.rgb.dtype != np.uint8:
            raise ValueError("Expected an HxWx3 RGB uint8 image")
        if not np.isfinite(self.time_s) or self.time_s < 0:
            raise ValueError("Invalid simulation timestamp")
        object.__setattr__(self, "previous_action", Action(self.previous_action))


@dataclass(frozen=True)
class Geometry:
    depth_m: np.ndarray
    map_from_camera: np.ndarray
    map_from_base: np.ndarray
    tracked: bool
    inliers: int
    source: str = "rgb_metric_pnp"

    def __post_init__(self):
        object.__setattr__(self,"tracked",bool(self.tracked))
        object.__setattr__(self,"inliers",int(self.inliers))
        if self.depth_m.ndim != 2 or self.map_from_camera.shape != (4, 4) or self.map_from_base.shape != (4, 4):
            raise ValueError("Invalid predicted geometry shape")
        if not np.isfinite(self.map_from_camera).all() or not np.isfinite(self.map_from_base).all():
            raise ValueError("Nonfinite pose prediction")
        if self.source not in ("rgb_metric_pnp", "rgb_droid", "rgb_lidar_icp", "laser_icp"):
            raise ValueError("Runtime geometry requires a supported sensor estimator")


@dataclass(frozen=True)
class Detection:
    label_index: int
    score: float
    name: str
    mask: np.ndarray


@dataclass(frozen=True)
class Plan:
    path_xy: np.ndarray
    mode: str
    target_xy: np.ndarray | None = None
    terminal_yaw: float | None = None
    target_reliable: bool = False
    clearance_forward_m: float = 0.0
    clearance_backward_m: float = 0.0
    rotation_safe: bool = False
    path_complete: bool = True
    path_version: int = 0
    diagnostics: dict | None = None

    def __post_init__(self):
        if self.mode not in ("explore", "target", "no_frontier", "no_path"):
            raise ValueError("Unknown planning state")
        if self.path_xy.ndim != 2 or self.path_xy.shape[1] != 2 or not np.isfinite(self.path_xy).all():
            raise ValueError("Invalid planner path")
