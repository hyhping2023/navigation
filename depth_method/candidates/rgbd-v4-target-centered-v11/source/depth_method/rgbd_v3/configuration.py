"""Explicit v3 contract; map and physical execution limits remain inherited."""
import math
from . import REVISION


DEFAULTS = dict(revision=REVISION,enabled=True,
    practical_docking={'enabled': True, 'reference_uses_practical_window': True, 'front_gap_min_m': 0.1, 'front_gap_max_m': 0.22, 'lateral_max_m': 0.12, 'yaw_max_rad': 0.08726646259971647, 'position_buffer_m': 0.015, 'yaw_buffer_rad': 0.015, 'local_correction_max_yaw_rad': 0.08726646259971647, 'local_correction_resume_yaw_rad': 0.02, 'local_correction_max_s': 3.0, 'maximum_local_corrections': 2},
    approach_reference=dict(enabled=True,maximum_age_s=60.,measurement_age_s=2.,
        contradiction_observations=3,contradiction_span_s=.8,plane_consistency_m=.025,
        yaw_consistency_rad=.08,writes_free_map=False),
    frontal_handover=dict(early_reference_collection=True,observation_ranking='missing_geometry_then_travel_and_turn_time',route_recovery=dict(consecutive_rejections=3,rejection_seconds=.5,maximum_recoveries=2),pivot_angular_limit_rad_s=.4,current_pose_reobservation=True,endpoint_compatible_reference_refresh=True,activation_goal_distance_m=1.2,observation_gaps_m=[.65,.8],
        geometry_age_s=2.,geometry_observations=3,geometry_span_s=.8,
        geometry_position_spread_m=.025,geometry_yaw_spread_rad=.08,
        maximum_observation_s=4.,maximum_views=2,reference_age_s=20.,
        reference_position_change_m=.035,reference_yaw_change_rad=.04,
        position_tolerance_m=.012,lateral_tolerance_m=.015,along_tolerance_m=.02,yaw_tolerance_rad=.02,
        entry_lateral_offsets_m=[0.,-.02,.02,-.04,.04,-.06,.06],
        entry_lengths_m=[.08,.12,.18,.25,.35,.5,.65,.8],
        writes_free_map=False),
    stage3_handover_heading='current_target_goal_before_fresh_view_and_entry_commit',
    loop_scheduling='one_normal_correction_per_stopped_handover_window_no_revision_rearm',
    incremental_map=dict(tile_m=.5,active_half_span_m=1.5,motion_required_half_span_m=.65,sources_per_frame=16,
        geometry_cache_bytes=134217728,unknown_dirty_tiles=True),
    target_handoff=dict(maximum_s=12.,hold_s=1.5,maximum_holds=2,heading_tolerance_rad=.04),
    fixed_return=dict(maximum_reanchor_step_m=.05,maximum_reanchor_step_rad=.1),
    transit_speed_m_s=.15,exploration_speed_m_s=.12,precision_speed_m_s=.03,exit_speed_m_s=.03,
    circular_transit=True,entry_standoff_m=.12,staging_extra_m=.02,minimum_entry_length_m=.08,
    transit_tracking_reserve_m=.015,transit_replan_deviation_m=.012,
    transit_near_boundary_lookahead_m=.15,
    transit_route_cover='maximum_translation_half_control_interval',
    staging_search=dict(step_m=.025,boundary_refinement_m=.005,
        lateral_offsets_m=[0.,-.04,.04],ranking='transit_turn_entry_and_known_exit_time'),
    entry_tracking_margin_m=.015,entry_position_tolerance_m=.012,entry_yaw_tolerance_rad=.025,
    target_recovery_rule='original_arrival_window_with_tracking_reserve',
    entry_endpoint_selection='center_then_original_arrival_window_with_tracking_reserve',
    path_validation_sampling='bounded_se2_segments_3mm_5mrad_before_continuous_cover',
    semantic_period_s=.5,semantic_max_source_age_s=3.,semantic_startup_drain_wall_s=3.,
    stopped_confirmation_s=.5,minimum_confirmation_frames=3,
    reverse_scope='stage3_entry_and_executed_transit_tail_retrace_only',maximum_exit_distance_m=.8,
    earlier_return=dict(departure_prefix_m=.25,departure_reserve_m=.0175,minimum_circle_extra_m=.08,minimum_lookback_m=.05,maximum_lookback_m=.5,
        maximum_total_exit_m=.8,rectangle_tracking_margin_m=.015),
    clearance_following=dict(control_hz=30,slow_below_m=.04,medium_below_m=.08,alignment_yaw_rad=.02,
        realign_yaw_rad=.04,position_tolerance_m=.012),
    hardware_connected=False,semantic_relevance_backend='existing_blip2_itm',
    minimum_semantic_panorama_fraction=1.,maximum_entry_replans=2,
    bearing_memory_s=30.,bearing_prefix_m=.6,bearing_cone_rad=.35,bearing_minimum_observations=2,
    pivot_requires_settled_reference=True,observation_loop='v3_only',
    pivot_settle_speed='continuous_receiver_and_request_feedback',
    depth_motion_sampling_strides=[6,4,3,2,1],depth_motion_bidirectional=True,
    depth_motion_consensus='two_bidirectional_scales_original_agreement_thresholds',
    candidate_inspection=dict(maximum_s=12.,source_age_s=30.,hold_s=1.5,
        maximum_moves=2,prefix_m=.30,maximum_route_m=.45,
        minimum_target_range_m=.9,heading_tolerance_rad=.04),
    stopped_depth_recovery=dict(enabled=True,maximum_reference_age_s=2.,
        maximum_attempts=3,minimum_stopped_s=.35,minimum_confirmations=2,
        maximum_translation_m=.08,maximum_yaw_rad=.12,
        maximum_pose_spread_m=.006,maximum_yaw_spread_rad=.008),
    native_lease_cache_scope='identical_observation_geometry_and_command',
    entry_certification_stage='stopped_staging_after_fresh_observation',
    entry_standoff_candidates_m=[.12,.14,.16],
    staging_reselection='fresh_target_complete_entry_and_circular_reposition',
    reposition_position_tolerance_m=.012,
    staging_arrival_screen='eight_position_directions_three_heading_errors_actual_pose_recertified')


def validate(config):
    nav=config['development']['stage2_navigation']; p=nav.get('v3')
    if nav.get('revision')!=REVISION or p != DEFAULTS:
        raise ValueError('Explicit versioned v3 configuration required')
    identity=nav.get('target_identity',{}).get('object_depth_reference')
    if identity != dict(enabled=True,categories=['board'],horizontal_tolerance_m=.04,
            height_tolerance_m=.02,quantiles=[.02,.98],maximum_source_age_s=60.,
            writes_free_map=False,refreshes_surface_geometry=False):
        raise ValueError('Explicit measured object identity contract required')
    if nav['depth_v2']['backend_mode']!='full_height_single_map' or nav['depth_v2']['full_height_map']['free_rule']!='measured_ray_crosses_column_endpoint_outside_column':
        raise ValueError('V3 retains the original full-height ray-column map')
    if config['robot']['obstacle_margin_m']!=.04 or config['execution']['control_hz']!=30:
        raise ValueError('V3 retains body margin and original control frequency')
    if any(not math.isfinite(p[k]) or not 0<p[k]<=.15 for k in ('transit_speed_m_s','exploration_speed_m_s','precision_speed_m_s','exit_speed_m_s')):
        raise ValueError('Invalid v3 speed')
    if nav.get('reverse_allowed') is not False:
        raise ValueError('Global reverse permission must stay disabled')
    from femto_dev.synchronous_execution import validate as validate_control
    validate_control(config)
    return p
