"""Versioned work-area approach and measured temporal-map contracts."""
import math
from .configuration import DEFAULTS as LEGACY

REVISION='rgbd-v4-target-centered-dev-v4'
PROFILE=dict(LEGACY,revision=REVISION,arrival_protocol='workarea_front_aligned_v1',
    target_normal_required=True,transit_memory_s=240.)
SETTINGS=dict(region_radius_m=.18,region_update_limit_m=.04,
    edge_min_span_m=.20,edge_max_residual_m=.018,
    edge_direction_tolerance_rad=math.radians(12),edge_age_s=2.,
    arrival_yaw_rad=math.radians(5),entry_yaw_rad=math.radians(3),
    staging_yaw_rad=math.radians(4),staging_tangent_offsets_m=[0.,-.06,.06,-.12,.12],
    normal_target_radius_m=.8,edge_confirmation_frames=2,
    recovery_after_s=.6,recovery_route_blacklist_s=12.,maximum_recoveries=3,
    reobserve_yaw_rad=.22,reobserve_s=3.,
    local_map_age_s=3.,longterm_map_age_s=600.,confidence_half_life_s=180.,
    clearing_observations=4,clearing_interval_s=.2,clearing_depth_margin_m=.07,
    local_map_radius_m=2.8,
    fusion_mode='rgbd_imu_encoders',wheel_radius_m=.06493695735931398,wheel_track_m=.3260039520263672,
    gyro_noise_rad_s=.006,wheel_distance_noise_m=.004,
    sensor_translation_gate_m=.025,sensor_yaw_gate_rad=.04,
    sensor_max_gap_s=.12,sensor_max_age_s=.15,
    raw_command_is_odometry=False,imu_orientation_used=False,
    arm_workspace_verified=False)

def validate_operable(config):
    nav=config['development']['stage2_navigation']
    if nav['revision'] in ('rgbd-v4-target-centered-dev-v37','rgbd-v4-target-centered-dev-v38'):
        from .navigation_profile import PROFILE as profile, SETTINGS as settings
        if nav['v4']!=dict(profile,revision=nav['revision']) or nav.get('operable')!=settings:
            raise ValueError('Resolved current navigation profile required')
        return settings
    if nav['revision']=='rgbd-v4-target-centered-dev-v36':
        from .basin_depth_config import PROFILE as profile, SETTINGS as settings
        if nav['v4']!=profile or nav.get('operable')!=settings:
            raise ValueError('Explicit unified work-area controller required')
        return settings
    if nav['revision']=='rgbd-v4-target-centered-dev-v35':
        from .basin_sim_config import PROFILE as profile, SETTINGS as settings
        if nav['v4']!=profile or nav.get('operable')!=settings:
            raise ValueError('Explicit unified work-area controller required')
        return settings
    if nav['revision']=='rgbd-v4-target-centered-dev-v34':
        from .basin_front_config import PROFILE as profile, SETTINGS as settings
        if nav['v4']!=profile or nav.get('operable')!=settings:
            raise ValueError('Explicit unified work-area controller required')
        return settings
    if nav['revision']=='rgbd-v4-target-centered-dev-v33':
        from .basin_parked_config import PROFILE as profile, SETTINGS as settings
        if nav['v4']!=profile or nav.get('operable')!=settings:
            raise ValueError('Explicit unified work-area controller required')
        return settings
    if nav['revision']=='rgbd-v4-target-centered-dev-v32':
        from .basin_arrival_config import PROFILE as profile, SETTINGS as settings
        if nav['v4']!=profile or nav.get('operable')!=settings:
            raise ValueError('Explicit unified work-area controller required')
        return settings
    if nav['revision']=='rgbd-v4-target-centered-dev-v31':
        from .basin_pose_config import PROFILE as profile, SETTINGS as settings
        if nav['v4']!=profile or nav.get('operable')!=settings:
            raise ValueError('Explicit unified work-area controller required')
        return settings
    if nav['revision']=='rgbd-v4-target-centered-dev-v30':
        from .basin_acquisition_config import PROFILE as profile, SETTINGS as settings
        if nav['v4']!=profile or nav.get('operable')!=settings:
            raise ValueError('Explicit unified work-area controller required')
        return settings
    if nav['revision']=='rgbd-v4-target-centered-dev-v29':
        from .basin_config import PROFILE as profile, SETTINGS as settings
        if nav['v4']!=profile or nav.get('operable')!=settings:
            raise ValueError('Explicit unified work-area controller required')
        return settings
    if nav['revision']=='rgbd-v4-target-centered-dev-v27':
        from .transfer_observation_config import PROFILE as profile, SETTINGS as settings
        if nav['v4']!=profile or nav.get('operable')!=settings:
            raise ValueError('Explicit unified work-area controller required')
        return settings
    if nav['revision']=='rgbd-v4-target-centered-dev-v26':
        from .direct_faucet_config import PROFILE as profile, SETTINGS as settings
        if nav['v4']!=profile or nav.get('operable')!=settings:
            raise ValueError('Explicit unified work-area controller required')
        return settings
    if nav['revision']=='rgbd-v4-target-centered-dev-v25':
        from .faucet_entry_config import PROFILE as profile, SETTINGS as settings
        if nav['v4']!=profile or nav.get('operable')!=settings:
            raise ValueError('Explicit unified work-area controller required')
        return settings
    if nav['revision']=='rgbd-v4-target-centered-dev-v24':
        from .faucet_config import PROFILE as profile, SETTINGS as settings
        if nav['v4']!=profile or nav.get('operable')!=settings:
            raise ValueError('Explicit unified work-area controller required')
        return settings
    if nav['revision']=='rgbd-v4-target-centered-dev-v23':
        from .route_config import PROFILE as profile, SETTINGS as settings
        if nav['v4']!=profile or nav.get('operable')!=settings:
            raise ValueError('Explicit unified work-area controller required')
        return settings
    if nav['revision']=='rgbd-v4-target-centered-dev-v22':
        from .observation_config import PROFILE as profile, SETTINGS as settings
        if nav['v4']!=profile or nav.get('operable')!=settings:
            raise ValueError('Explicit unified work-area controller required')
        return settings
    if nav['revision']=='rgbd-v4-target-centered-dev-v21':
        from .unified_config import PROFILE as profile, SETTINGS as settings
        if nav['v4']!=profile or nav.get('operable')!=settings:
            raise ValueError('Explicit unified work-area controller required')
        return settings
    if nav['revision']=='rgbd-v4-target-centered-dev-v20':
        from .edge_recovery_config import PROFILE as profile, SETTINGS as settings
        if nav['v4']!=profile or nav.get('operable')!=settings:
            raise ValueError('Explicit fresh edge and bounded body recovery profile required')
        return settings
    if nav['revision']=='rgbd-v4-target-centered-dev-v19':
        from .range_aware_config import PROFILE as profile, SETTINGS as settings
        if nav['v4']!=profile or nav.get('operable')!=settings:
            raise ValueError('Explicit range-aware stopped-view profile required')
        return settings
    if nav['revision']=='rgbd-v4-target-centered-dev-v18':
        from .view_refresh_config import PROFILE as profile, SETTINGS as settings
        if nav['v4']!=profile or nav.get('operable')!=settings:
            raise ValueError('Explicit stopped-view refresh and stage-2 reverse profile required')
        return settings
    if nav['revision']=='rgbd-v4-target-centered-dev-v17':
        from .staging_plan_config import PROFILE as profile,SETTINGS as settings
        if nav['v4']!=profile or nav.get('operable')!=settings:
            raise ValueError('Explicit committed staging and view profile required')
        return settings
    if nav['revision']=='rgbd-v4-target-centered-dev-v16':
        from .entry_heading_config import PROFILE as profile,SETTINGS as settings
        if nav['v4']!=profile or nav.get('operable')!=settings:
            raise ValueError('Explicit joint entry-heading profile required')
        return settings
    if nav['revision']=='rgbd-v4-target-centered-dev-v15':
        from .completed_view_config import PROFILE as profile,SETTINGS as settings
        if nav['v4']!=profile or nav.get('operable')!=settings:
            raise ValueError('Explicit bounded complete-view handover profile required')
        return settings
    if nav['revision']=='rgbd-v4-target-centered-dev-v14':
        from .view_goal_config import PROFILE as profile,SETTINGS as settings
        if nav['v4']!=profile or nav.get('operable')!=settings:
            raise ValueError('Explicit persistent observation destination profile required')
        return settings
    if nav['revision']=='rgbd-v4-target-centered-dev-v13':
        from .goal_scan_config import PROFILE as profile,SETTINGS as settings
        if nav['v4']!=profile or nav.get('operable')!=settings:
            raise ValueError('Explicit bounded next-goal observation profile required')
        return settings
    if nav['revision']=='rgbd-v4-target-centered-dev-v12':
        from .view_alignment_config import PROFILE as profile,SETTINGS as settings
        if nav['v4']!=profile or nav.get('operable')!=settings:
            raise ValueError('Explicit clipped staging observation profile required')
        return settings
    if nav['revision']=='rgbd-v4-target-centered-dev-v11':
        from .tracking_config import PROFILE as profile,SETTINGS as settings
        if nav['v4']!=profile or nav.get('operable')!=settings:
            raise ValueError('Explicit measured tracking handover profile required')
        return settings
    if nav['revision']=='rgbd-v4-target-centered-dev-v10':
        from .handover_config import PROFILE as profile,SETTINGS as settings
        if nav['v4']!=profile or nav.get('operable')!=settings:
            raise ValueError('Explicit stable handover profile required')
        return settings
    if nav['revision']=='rgbd-v4-target-centered-dev-v9':
        from .arrival_config import PROFILE as profile,SETTINGS as settings
        if nav['v4']!=profile or nav.get('operable')!=settings:
            raise ValueError('Explicit arrival-brake profile required')
        return settings
    if nav['revision']=='rgbd-v4-target-centered-dev-v8':
        from .endpoint_config import PROFILE as profile,SETTINGS as settings
        if nav['v4']!=profile or nav.get('operable')!=settings:
            raise ValueError('Explicit endpoint-centred staging profile required')
        return settings
    if nav['revision']=='rgbd-v4-target-centered-dev-v7':
        from .staging_config import PROFILE as profile,SETTINGS as settings
        if nav['v4']!=profile or nav.get('operable')!=settings:
            raise ValueError('Explicit map-anchored staging profile required')
        return settings
    if nav['revision']=='rgbd-v4-target-centered-dev-v6':
        from .scene_config import PROFILE as profile,SETTINGS as settings
        if nav['v4']!=profile or nav.get('operable')!=settings:
            raise ValueError('Explicit single-owner operable profile required')
        return settings
    if nav['revision']=='rgbd-v4-target-centered-dev-v5':
        from .clock_config import PROFILE as profile,SETTINGS as settings
        if nav['v4']!=profile or nav.get('operable')!=settings:
            raise ValueError('Explicit clock-consistent operable profile required')
        return settings
    if nav['revision']!=REVISION or nav['v4']!=PROFILE or nav.get('operable')!=SETTINGS:
        raise ValueError('Explicit frozen operable-region contract required')
    return SETTINGS
