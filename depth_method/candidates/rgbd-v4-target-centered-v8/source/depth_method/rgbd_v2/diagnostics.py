"""Layer display never claims that the fixed startup prior was measured."""
import numpy as np


def export_layers(layers):
    if getattr(layers,'two_plane',False) or getattr(layers,'single_map',False):return layers.checker.export()
    s=layers.snapshot
    if s is None:return {}
    result={}
    for index,(box,z,occupied,free,pending) in enumerate(layers.layers):
        result[box.name+'_occupied']=occupied.copy()
        result[box.name+'_free']=free.copy()
        result[box.name+'_pending']=pending.copy()
        result[box.name+'_unknown']=~(occupied|free|pending)
        result[box.name+'_height_m']=np.array(layers.body.z_bounds(box))
        if s.height_free is not None:
            result[box.name+'_ray_free_until']=s.height_free[index]['free_until'].copy()
            result[box.name+'_uncomputed']=s.height_free[index]['pending'].copy()
        if s.height_slices is not None:
            projection=s.height_slices[index]
            result[box.name+'_measured_slice_occupied']=projection['measured'].copy()
            result[box.name+'_measurement_uncertainty']=projection['uncertain'].copy()
            result[box.name+'_slice_complete']=np.array(projection['complete'])
    result.update(v2_origin_xyz=np.array(s.origin),v2_resolution_xyz=np.array(s.resolution),
                  v2_map_revision=np.array(s.version.revision),
                  v2_full_padded_height_covered=np.array(layers.height_audit['full_padded_volume_covered']),
                  v2_start_prior_written_to_free_map=np.array(False),
                  v2_green_layer_is_whole_robot_clearance=np.array(False))
    result['v2_height_projection_mode']=np.array('measured_coordinates_before_xy_raster' if s.height_slices is not None else 'legacy_coarse_voxel_intervals')
    result['v2_free_projection_mode']=np.array('source_backed_exact_height_intersections' if s.height_free is not None else 'whole_coarse_voxels')
    return result


def export_traversability(checker):
    """Local query results only; unqueried poses remain uncomputed."""
    import json
    g=checker.grid
    if not getattr(checker,'refinement_enabled',False):return {}
    report=checker.last_report
    ground=g.observed_ground.export(g.time,g.dev['static_memory_max_s'])
    query_rows=[]
    for saved in checker.required.reports.values():
        if (saved.get('map_revision')==g.revision and saved.get('evidence_revision')==g.evidence_revision and
                'query_pose_se2' in saved):
            query_rows.append([*saved['query_pose_se2'],int(saved['valid'])])
    if (report is not None and report.get('assessment_complete',False) and
            report.get('map_revision')==g.revision and report.get('evidence_revision')==g.evidence_revision and
            'query_pose_se2' in report):
        query_rows.append([*report['query_pose_se2'],int(report['valid'])])
    result=dict(v2_observed_ground_rows=ground,
        v2_ground_rows_fields=np.array(['cell_x','cell_y','envelope_low_z','envelope_high_z','sequence','time_s']),
        v2_ground_is_body_clearance=np.array(False),
        v2_evidence_revision=np.array(g.evidence_revision),
        v2_current_required_volume_json=np.array(json.dumps(checker.diagnostic(report))),
        v2_current_pose=np.asarray(g.current_pose,float),
        v2_query_pose=np.asarray([] if report is None else report.get('query_pose_se2',[]),float),
        v2_exact_body_query_rows=np.asarray(query_rows,float).reshape(-1,4),
        v2_current_query_is_motion_certificate=np.array(False),
        v2_unqueried_robot_poses_state=np.array('UNCOMPUTED'),
        v2_ground_summary_json=np.array(json.dumps(g.observed_ground.latest)))
    if getattr(g,'ray_free',None) is not None:
        result['v2_ray_free_stats_json']=np.array(json.dumps(g.ray_free.stats()))
    from .start_certificate import certificate
    if certificate(g.config) is not None and checker.anchor is not None:
        result['v2_fixed_start_anchor']=np.asarray(checker.anchor,float)
        result['v2_fixed_start_radius_m']=np.array(.5)
    if getattr(g,'height_slices',None) is not None:
        from .slice_support import observed_support
        result['v2_measured_height_slice_stats_json']=np.array(json.dumps(g.height_slices.stats()))
        result['v2_vertical_body_padding_m']=np.array(checker.body.vertical_padding)
        result['v2_observed_support_json']=np.array(json.dumps(observed_support(g.height_slices,checker.body,g.current_pose,g.occupied)))
    return result

