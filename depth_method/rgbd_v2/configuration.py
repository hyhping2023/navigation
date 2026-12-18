"""Only storage and the explicit backend can change through this v2 profile."""
import math
import hashlib
import json
from pathlib import Path
from . import REVISION


def apply_runtime_contract(config):
    from .staged_approach import configure as configure_staging
    configure_staging(config)
    settings=config['development']['stage2_navigation'];v2=settings['depth_v2']
    runtime=v2.get('runtime_execution',{})
    if runtime:
        system=v2.get('system',{})
        if (runtime.get('revision')!='rgbd-v2-runtime-execution-dev-v2' or
                runtime.get('physical_driver_connected') is not False or runtime.get('real_time_accepted') is not False or
                v2.get('backend_mode')!='full_height_single_map' or system.get('enabled') is not True or
                system.get('inference_process_separate') is not True or system.get('worker_queue_capacity')!=1 or
                system.get('capture_clock')!='perf_counter_monotonic' or
                runtime.get('cooperative_engine_driver') and system.get('hot_frame_transport') is not True or
                not 0<system.get('semantic_max_source_age_s',0)<=2 or
                type(runtime.get('archive_queue_capacity')) is not int or not 1<=runtime['archive_queue_capacity']<=32):
            raise ValueError('Explicit bounded cooperative runtime required; physical realtime remains unaccepted')
        for name in ['cooperative_engine_driver','early_execution_publication','asynchronous_map_archive','cache_native_projection']:
            if type(runtime.get(name)) is not bool:raise ValueError('Boolean runtime option required: '+name)
    if v2.get('backend_mode')=='full_height_single_map':
        from .full_height_map import apply_contract
        from .target_acquisition import configure
        from .entry_goal import configure as configure_entry
        return configure_entry(configure(apply_contract(config)))
    if v2.get('backend_mode')=='two_plane':
        from .plane_navigation import apply_contract
        from .target_acquisition import configure
        from .entry_goal import configure as configure_entry
        return configure_entry(configure(apply_contract(config)))
    if v2.get('implementation_revision')!=REVISION or v2.get('backend_mode') not in ('off','shadow','layered_search','full'):
        raise ValueError('Explicit, versioned depth-v2 backend required')
    if not v2.get('require_full_padded_height',False):raise ValueError('Full padded height cannot be clipped')
    if config['robot']['obstacle_margin_m']!=.04:raise ValueError('Retain registered 4 cm body margin')
    if settings['start_prior_z_bounds_m']!=[.05,1.15]:raise ValueError('The original prior height must remain fixed')
    geometry=v2.get('nominal_base_geometry')
    slices=v2.get('height_slices',{})
    optimization=v2.get('navigation_optimization',{})
    rays=v2.get('ray_free_space',{})
    if rays:
        if (rays.get('revision')!='rgbd-v2-ray-free-dev-v1' or rays.get('enabled') is not True or
                not slices.get('enabled',False) or not v2.get('traversability',{}).get('enabled',False) or
                type(rays.get('columns_per_layer_per_frame')) is not int or
                not 1<=rays['columns_per_layer_per_frame']<=2048 or
                type(rays.get('maximum_bytes')) is not int or not 1024<=rays['maximum_bytes']<=128*1024*1024 or
                type(rays.get('maximum_filter_images')) is not int or not 1<=rays['maximum_filter_images']<=16 or
                type(rays.get('exact_pixel_fallback_volumes_per_frame')) is not int or
                not 0<=rays['exact_pixel_fallback_volumes_per_frame']<=64 or
                not math.isfinite(rays.get('local_radius_m',float('nan'))) or not .5<=rays['local_radius_m']<=3. or
                rays.get('writes_start_prior') is not False):
            raise ValueError('Explicit bounded measured ray-free height coverage required')
    for name in ('broad_envelope_rejection_before_raw_points','lazy_raw_spatial_index','sync_index_every_frame'):
        if name in optimization and type(optimization[name]) is not bool:
            raise ValueError('Boolean navigation optimization required: '+name)
    if v2.get('source_volume_proof_mode') not in (None,'pixel_cell_clipped_convex_volume'):
        raise ValueError('Unknown original-source convex-volume proof contract')
    for name in ('adaptive_multiview_volume_cover','batch_native_body_envelopes','weak_source_proof_cache','incremental_start_obstacle_veto','progressive_root_search','oriented_native_batch_envelopes','compact_volume_proof_telemetry','rebuild_start_obstacle_veto','batched_source_frustum_prefilter','pixel_volume_necessary_samples','partial_verified_start_cover','reuse_decision_goal_assessment_for_packet','recover_forward_capture_after_completed_entry'):
        if name in v2 and type(v2[name]) is not bool:raise ValueError('Boolean volume optimization required: '+name)
    if v2.get('batched_source_frustum_prefilter',False) and v2.get('source_volume_proof_mode')!='pixel_cell_clipped_convex_volume':
        raise ValueError('Source frustum prefilter requires the original pixel-cell volume predicate')
    if v2.get('pixel_volume_necessary_samples',False) and v2.get('source_volume_proof_mode')!='pixel_cell_clipped_convex_volume':
        raise ValueError('Necessary samples may only reject before the complete pixel-cell predicate')
    if v2.get('partial_verified_start_cover',False) and not v2.get('rebuild_start_obstacle_veto',False):
        raise ValueError('Partial fixed-start cover requires the complete all-return obstacle veto')
    directional=v2.get('directional_evidence_hold',{})
    if directional and (directional.get('enabled') is not True or directional.get('heading_change_rad')!=.35 or
            directional.get('stationary_span_s')!=.2 or directional.get('maximum_s')!=2. or
            directional.get('uses_existing_observation_budget') is not True or directional.get('motion_authority') is not False):
        raise ValueError('Bounded measured directional observations without motion authority required')
    if type(v2.get('minimum_search_work_units',0)) is not int or v2.get('minimum_search_work_units',0) not in (0,1):
        raise ValueError('Only one bounded minimum search work unit is supported')
    if 'qualified_witness_cache_bytes' in v2 and (type(v2['qualified_witness_cache_bytes']) is not int or not 1024<=v2['qualified_witness_cache_bytes']<=32*1024*1024):
        raise ValueError('Bounded qualified-witness cache required')
    tiles=v2.get('fixed_spatial_tile_cover',{})
    if tiles and (tiles.get('enabled') is not True or tiles.get('xy_pitch_m')!=.05 or
                  tiles.get('z_step_m')!=.2 or v2.get('direct_required_volume_cover') is not True or
                  tiles.get('writes_free_map') is not False):
        raise ValueError('Explicit fixed spatial proof tiles with no map writes required')
    baseline=v2.get('departure_baseline',{})
    if baseline and (baseline.get('enabled') is not True or baseline.get('stage')!=2 or
            baseline.get('distance_m')!=.05 or baseline.get('maximum_center_radius_m')!=.06 or
            baseline.get('maximum_s')!=24. or baseline.get('hold_s')!=.3 or
            baseline.get('view_offsets_rad')!=([.7,0.,-.7] if baseline.get('motion_heading_offset_rad')==math.pi else [-.7,.7,0.]) or
            baseline.get('motion_heading_offset_rad') not in (None,math.pi) or
            baseline.get('center_guard_mode') not in (None,'refine_full_body_certificate') or
            baseline.get('uses_existing_view_budget') is not True or
            not v2.get('verified_start',{}).get('enabled',False)):
        raise ValueError('Bounded forward-only initial observation and original view budgets required')
    heading_offset=v2.get('startup_handoff',{}).get('handover_heading_offset_rad',0.)
    if heading_offset not in (0.,math.pi) or heading_offset and not baseline.get('enabled',False):
        raise ValueError('An opposite-heading handover requires the explicit initial observation maneuver')
    functional=v2.get('functional_validation_contract',{})
    if functional and (functional.get('revision')!='rgbd-v2-functional-only-v1' or
            functional.get('physics_paused_for_inference') is not True or
            functional.get('hardware_realtime_accepted') is not False or
            functional.get('source_clock')!='synchronous_simulation' or
            v2.get('system',{}).get('enabled') is not False):
        raise ValueError('Long functional queries require explicitly paused simulation; no realtime authority')
    if v2.get('direct_required_volume_cover',False):
        cover_limit=5. if (v2.get('system',{}).get('enabled') is False and
            (functional or v2.get('simulation_measurement_contract',{}).get('revision')=='ideal-rtx-depth-calibrated-v1')) else .5
        if (v2.get('source_volume_proof_mode')!='pixel_cell_clipped_convex_volume' or
                not 0<v2.get('direct_cover_budget_s',0)<=cover_limit or
                not 0<v2.get('cover_cache_quantum_m',0)<=.005 or
                v2.get('reuse_qualified_volume_witnesses') is not True):
            raise ValueError('Explicit bounded direct-volume cover and original witnesses required')
    handoff=v2.get('startup_handoff',{})
    if handoff.get('minimum_translation_features',0) and (
            handoff.get('minimum_translation_features')!=100 or handoff.get('retarget_weak_handover') is not True or
            not baseline.get('enabled',False)):
        raise ValueError('Measured translation-view selection requires the bounded initial observation')
    if handoff:
        if (handoff.get('revision')!='rgbd-v2-forward-handoff-dev-v3' or handoff.get('enabled') is not True or
                type(handoff.get('minimum_observations')) is not int or handoff['minimum_observations']<3 or
                not .25<=handoff.get('minimum_observed_azimuth_fraction',0)<=1 or
                not 0<handoff.get('minimum_stationary_span_s',0)<=2 or
                not 0<handoff.get('maximum_observation_gap_s',0)<=2 or
                not 0<handoff.get('maximum_center_drift_m',0)<=.02):
            raise ValueError('Explicit measured forward-view handover required')
        if handoff.get('mode')=='bounded_semantic_scan' and (
                not -math.pi/2<=handoff.get('scan_angle_rad',0)<0 or
                not .2<=handoff.get('scan_end_hold_s',0)<=2.):
            raise ValueError('Bounded measured startup scan parameters required')
    if slices.get('uncertainty_intersection','axis_aligned_envelope') not in ('axis_aligned_envelope','source_ray_segment'):
        raise ValueError('Only original envelope or original axial ray uncertainty supported')
    start=v2.get('verified_start',{})
    if start and (start.get('revision')!='rgbd-v2-verified-start-20mm-v1' or
                  start.get('enabled') is not True or start.get('radius_m')!=.5 or
                  start.get('z_bounds_m')!=[.02,1.15] or start.get('fixed_at_original_start') is not True or
                  start.get('writes_camera_free_map') is not False):
        raise ValueError('Explicit independently verified fixed 20 mm startup volume required')
    measurement=v2.get('simulation_measurement_contract',{})
    if measurement:
        receipt_path=Path(__file__).resolve().parents[1]/'config/femto_depth_proxy_calibration_v3.json'
        if (measurement.get('revision')!='ideal-rtx-depth-calibrated-v1' or
                measurement.get('physical_sensor_accepted') is not False or
                measurement.get('renderer')!='RayTracedLighting' or
                not receipt_path.exists() or
                hashlib.sha256(receipt_path.read_bytes()).hexdigest()!=measurement.get('calibration_sha256')):
            raise ValueError('Independent ideal-proxy calibration receipt required; no hardware authority')
        receipt=json.loads(receipt_path.read_text())
        if (not receipt['passed'] or receipt['physical_sensor_accepted'] or
                receipt['scope']!='independent_ideal_RTX_proxy_calibration_not_hardware_sensor_calibration' or
                receipt['heldout_maximum_error_m']>=receipt['proposed_depth_error_constant_m'] or
                receipt['depth_interval_m']!=[.25,2.88]):
            raise ValueError('Invalid measured ideal-proxy calibration')
        camera=config['camera']
        if (camera['width']!=512 or camera['height']!=512 or camera['pixel_center_offset']!=.5 or
                abs(camera['K'][0][0]-receipt['nominal_fx_px'])>1e-5 or
                abs(camera['K'][1][1]-receipt['nominal_fx_px'])>1e-5 or
                camera['depth_min_m']!=.25 or camera['depth_max_m']!=2.88):
            raise ValueError('Ideal-proxy calibration does not match this camera')
        config['mapping']['depth_error_constant_m']=receipt['proposed_depth_error_constant_m']
        config['mapping']['depth_error_quadratic_m']=receipt['proposed_depth_error_quadratic_m']
        config['mapping']['measurement_contract']='ideal-rtx-depth-calibrated-v1'
    if optimization:
        if (optimization.get('revision')!='rgbd-v2-slice-navigation-dev-v2' or
                not slices.get('enabled',False) or v2['backend_mode']!='full' or
                any(type(optimization.get(k)) is not bool for k in (
                    'reject_before_free_proofs','incremental_slice_heading_fields','eager_heading_masks',
                    'eager_floor_projection','complete_shutdown_diagnostic'))):
            raise ValueError('Explicit versioned measured-slice navigation optimization required')
    if slices.get('enabled',False):
        if (slices.get('revision')!='rgbd-v2-height-slices-dev-v1' or
                v2['backend_mode']!='full' or not v2.get('traversability',{}).get('enabled') or
                slices.get('height_membership')!='original_measured_coordinates' or
                slices.get('vertical_body_padding_m')!=[0.,0.] or
                slices.get('vertical_error_policy')!='retain_original_measured_error_envelopes' or
                slices.get('measured_geometry_verified') is not False or
                type(slices.get('maximum_bytes')) is not int or slices['maximum_bytes']<1024):
            raise ValueError('Explicit measured-height slicing and separate nominal vertical contract required')
    if geometry is not None:
        if (geometry.get('revision')!='rgbd-v2-base-clearance-20mm-v1' or
                geometry.get('minimum_entity_z_m')!=.02 or geometry.get('measurement_verified') is not False or
                geometry.get('source')!='user_specified_nominal_20261101'):
            raise ValueError('Only the explicitly registered nominal 20 mm base geometry is supported')
        base=config['robot']['collision_boxes_base'][0]
        top=base['center'][2]+base['size'][2]/2
        base['center'][2]=(top+.02)/2;base['size'][2]=top-.02
    refinement=v2.get('traversability',{})
    system=v2.get('system',{})
    if system.get('enabled',False):
        if (v2['backend_mode']!='full' or not refinement.get('enabled') or
                system.get('capture_clock')!='perf_counter_monotonic' or
                system.get('inference_process_separate') is not True or
                system.get('native_physics_continues_during_inference') is not True or
                system.get('worker_queue_capacity')!=1 or
                not 0<system.get('semantic_max_source_age_s',0)<=2.):
            raise ValueError('Complete system requires bounded async inference and real capture-clock control')
    if refinement.get('enabled',False):
        if v2['backend_mode']!='full':raise ValueError('Required-volume refinement needs an explicit full candidate')
        for key in ('envelope_group_resolution_m','soft_query_budget_s','free_subdivision_m'):
            value=refinement.get(key,0)
            if not math.isfinite(value) or value<=0:raise ValueError('Invalid refinement setting: '+key)
        if refinement['envelope_group_resolution_m']>config['mapping']['resolution_m']:
            raise ValueError('Return groups must fit the coarse index resolution')
        for key in ('maximum_required_parts','source_volume_cache_entries','body_report_cache_entries','maximum_audit_records'):
            if type(refinement.get(key)) is not int or refinement[key]<1:raise ValueError('Invalid refinement capacity: '+key)
    if v2['backend_mode'] in ('layered_search','full'):
        low=v2.get('map_z_min_m',config['mapping']['z_min_m'])
        if (low not in (0.,.02,.05,-.05) or low>config['mapping']['z_min_m'] or
                low<0 and geometry is None):
            raise ValueError('Storage may extend downward as unknown, not shrink')
        config['mapping']['z_min_m']=low
        config['mapping']['obstacle_pixel_stride']=1
        settings['evidence']['local_history_queries']=True
        settings['evidence']['query_local_current_frame_free']=True
    return config
