"""Explicit task contract for the independently versioned v4 controller."""
import math
from . import REVISION

DEFAULTS = dict(enabled=True, revision=REVISION,
    arrival_protocol='visible_target_center_and_gap_v1',target_center_definition='visible_task_region_horizontal_extent',
    desired_gap_m=.20, minimum_gap_m=.15, maximum_gap_m=.30,
    horizontal_center_tolerance=.05, approach_center_tolerance=.08,
    identity_source_age_s=2., local_source_age_s=1., transit_memory_s=30.,
    minimum_depth_points=20, instance_association_radius_m=.40,
    maximum_target_center_step_m=.25, confirmation_s=.5,
    minimum_confirmation_sources=2, maximum_local_entry_m=.35,
    local_speed_m_s=.03, center_angular_speed_rad_s=.20,
    staging_target_distances_m=[.70,.85,1.0,1.2],
    staging_bearing_offsets_rad=[0.,-.30,.30,-.60,.60],
    maximum_observation_moves=2, local_wait_s=3.,
    range_corridor_extra_m=.04, obstacle_minimum_points=5,
    target_support_neighborhood_m=.45,
    endpoint_target_tolerance_m=.025,
    collision_margin_m=.04, writes_free_map=False,
    target_normal_required=False, complete_shape_required=False,
    precise_lateral_docking_required=False,
    vertical_center_required=False,
    maximum_center_recoveries=2,
    dense_partition_recovery=True,
    local_controller='image_center_and_live_range_inside_short_reference_corridor',
    local_angular_limit_rad_s=.08,local_center_deadband=.015,
    local_corridor_deviation_m=.025)


def validate(config):
    nav=config['development']['stage2_navigation']
    p=nav.get('v4')
    operable=nav.get('operable') is not None
    if operable:
        from .operable_config import validate_operable
        validate_operable(config)
    elif nav.get('revision') != REVISION or p != DEFAULTS:
        raise ValueError('Explicit versioned v4 target-centred contract required')
    if nav['depth_v2']['backend_mode'] != 'full_height_single_map':
        raise ValueError('V4 requires the original full-height ray-column map')
    if nav['depth_v2']['full_height_map']['free_rule'] != 'measured_ray_crosses_column_endpoint_outside_column':
        raise ValueError('V4 cannot reinterpret unseen space as free')
    if config['robot']['obstacle_margin_m'] != .04 or config['execution']['control_hz'] != 30:
        raise ValueError('V4 retains the original physical margin and control clock')
    expected_reverse = nav.get('revision') in ('rgbd-v4-target-centered-dev-v18','rgbd-v4-target-centered-dev-v19','rgbd-v4-target-centered-dev-v20','rgbd-v4-target-centered-dev-v21','rgbd-v4-target-centered-dev-v22','rgbd-v4-target-centered-dev-v23','rgbd-v4-target-centered-dev-v24','rgbd-v4-target-centered-dev-v25','rgbd-v4-target-centered-dev-v26','rgbd-v4-target-centered-dev-v27','rgbd-v4-target-centered-dev-v29','rgbd-v4-target-centered-dev-v30','rgbd-v4-target-centered-dev-v31','rgbd-v4-target-centered-dev-v32','rgbd-v4-target-centered-dev-v33','rgbd-v4-target-centered-dev-v34','rgbd-v4-target-centered-dev-v35','rgbd-v4-target-centered-dev-v36','rgbd-v4-target-centered-dev-v37','rgbd-v4-target-centered-dev-v38')
    if nav.get('reverse_allowed') is not expected_reverse:
        raise ValueError('Reverse permission must match the explicit navigation revision')
    if nav.get('v3',{}).get('enabled') is not False:
        raise ValueError('The v3 docking state machine must be disabled in v4')
    inherited=nav['v3']
    for key in ('transit_speed_m_s','exploration_speed_m_s','precision_speed_m_s','exit_speed_m_s'):
        if not math.isfinite(inherited[key]) or not 0<inherited[key]<=.15:
            raise ValueError('Invalid v4 motion limit')
    from femto_dev.synchronous_execution import validate as validate_control
    validate_control(config)
    return p
