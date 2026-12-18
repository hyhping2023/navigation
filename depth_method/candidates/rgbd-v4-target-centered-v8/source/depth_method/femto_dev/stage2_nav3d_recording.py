"""Causal navigation export with graph revisions, blockers and candidate states."""
import json
import numpy as np
from .inference import save_map_snapshot as measured_snapshot


def save_map_snapshot(policy, path, sequence):
    measured_snapshot(policy,path,sequence)
    with np.load(path,allow_pickle=False) as saved:
        arrays = {name:saved[name] for name in saved.files}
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
        docking_candidates_json=np.array(json.dumps(policy.docking_candidates.last if hasattr(policy,'docking_candidates') else [])),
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
    if hasattr(policy,'v3'):
        if hasattr(policy.grid,'dirty_mask'):
            arrays.update(v3_dirty_map_cells=policy.grid.dirty_mask[:,:,0],
                v3_incremental_map_stats_json=np.array(json.dumps(policy.grid.stats)))
        circle=policy._refresh_circle()
        poses,staging=(policy.dock_plan.current(policy.odometry) if policy.dock_plan is not None else (None,None))
        arrays.update(v3_circle_center_free=circle.allowed,v3_circle_radius_m=policy.radius,
            v3_transit_path=np.asarray([] if policy.transit_path is None else policy.transit_path),
            v3_entry_path=np.asarray([] if poses is None or not getattr(policy,'entry_committed',True) else poses),
            v3_entry_committed=np.array(getattr(policy,'entry_committed',True)),
            v3_staging_pose=np.asarray([] if staging is None else staging),
            v3_phase=np.array(policy.phase),v3_semantic_panorama_bins=policy.semantic_coverage)
    if hasattr(policy.grid,'export_temporal'):
        arrays.update(policy.grid.export_temporal())
        arrays['v4_workarea_edge_json']=np.array(json.dumps(policy.edge_diagnostic))
        arrays['v4_task_region_json']=np.array(json.dumps(policy.target.diagnostics()))
    np.savez_compressed(path,**arrays)
