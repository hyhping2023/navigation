"""Causal navigation export with graph revisions, blockers and candidate states."""
import json
import numpy as np


def snapshot_arrays(policy, sequence):
    # Capture arrays on the policy owner thread. Compression can then run
    # without racing the next localization/map/target update.
    grid=policy.grid;known,occupied=grid.layers()
    fresh=grid.time-grid.free_at<=grid.p['free_age_s'];fix=policy.target.fix
    arrays=dict(sequence=sequence,pose=policy.odometry.pose,
        target_center=np.array([]) if fix is None else fix['center'],
        target_surface=np.array([]) if fix is None else fix['surface'],
        target_normal=np.array([]) if fix is None else fix['normal'],
        target_category=policy.category,target_time_s=np.nan if fix is None else fix['time_s'],
        target_confirmed=policy.target.confirmed(grid.time),
        prior_anchor=np.array([]) if policy.checker.anchor is None else policy.checker.anchor,
        origin=grid.origin,resolution=grid.resolution,z=grid.z,
        occupied_ijk=np.column_stack(np.nonzero(grid.occupied)).astype(np.int16),
        observed_free_fraction=fresh.mean(axis=2).astype(np.float16),
        full_height_free=known,occupied_2d=occupied,
        observed_height_fraction=(np.isfinite(grid.free_at)|grid.occupied).mean(axis=2).astype(np.float16),
        time_s=grid.time,goal=np.array([]) if policy.target.fix is None else policy.target.goal())
    assessment = policy.goal_assessment
    route = policy.route
    # A route certificate is always tied to its exact map revision; the next
    # frame can invalidate it. Endpoint certification is a separate property.
    fresh_route = bool(route and route['complete'] and route['map_revision'] == policy.grid.revision)
    same_goal=(policy.route_goal is not None and 'goal_se2' in assessment and
               np.allclose(policy.route_goal,assessment['goal_se2'],atol=1e-6,rtol=0.))
    docking_route=bool(fresh_route and same_goal and assessment['status']=='certified_endpoint' and
                       route.get('requires_goal_yaw',True))
    arrays.update(goal_certification_state=np.array(assessment['status']),
        goal_endpoint_certified=np.array(assessment['status']=='certified_endpoint'),
        goal_route_certified=np.array(docking_route),
        planning_goal_route_certified=np.array(fresh_route),
        planning_goal_se2=np.array([]) if policy.route_goal is None else policy.route_goal,
        goal_assessment_json=np.array(json.dumps(assessment)),
        docking_candidates_json=np.array(json.dumps(policy.docking_candidates.last)),
        stage2_guidance_path=np.asarray([] if route is None else route['path']),
        stage2_route_json=np.array(json.dumps(route)),
        blocking_volume_json=np.array(json.dumps(policy.blocker)),
        slam_json=np.array(json.dumps(policy.odometry.diagnostics())),
        geometry_epoch=np.array(policy.grid.geometry_epoch),map_revision=np.array(policy.grid.revision),
        policy_revision=np.array(policy.settings['revision']),
        display_full_height_projection_authorizes_motion=np.array(False),
        display_free_projection_scope=np.array('materialized_coarse_full_height_only'),
        display_lazy_history_queries=np.array(bool(getattr(policy.grid,'lazy_history_active',False))),
        display_fine_body_proofs_in_projection=np.array(False))
    if hasattr(policy.checker,'layers'):
        from rgbd_v2.diagnostics import export_layers,export_traversability
        arrays.update(export_layers(policy.checker.layers))
        arrays.update(export_traversability(policy.checker))
        arrays['depth_v2_stats_json']=np.array(json.dumps(policy.checker.stats()))
    if getattr(policy.checker,'mode',None)=='two_plane':
        arrays.update(display_full_height_projection_authorizes_motion=np.array(False),
            display_free_projection_scope=np.array('two_exact_planes_planning_free'),
            legacy_full_height_free_field_scope=np.array('two_planes_only_not_full_height'),
            two_plane_common_free=policy.grid.free_voxels().all(2),
            display_two_plane_map_authorizes_motion=np.array(True))
    if getattr(policy.checker,'mode',None)=='full_height_single_map':
        arrays.update(display_full_height_projection_authorizes_motion=np.array(True),
            display_free_projection_scope=np.array(policy.grid.settings['free_rule']),
            display_full_volume_free_proof=np.array(not policy.grid.ray_rule),
            legacy_full_height_free_field_scope=np.array('full_audited_height_single_map'),
            display_two_plane_map_authorizes_motion=np.array(False))
    return {name:np.asarray(value).copy() for name,value in arrays.items()}


def save_map_snapshot(policy,path,sequence):
    np.savez_compressed(path,**snapshot_arrays(policy,sequence))
