"""Current point correspondence to a qualified outer face; no map authority."""
import math
import numpy as np


def corresponding_outer_patch(points,fix,pose,config,reference):
    settings=config['development']['stage2_navigation']
    p=settings['depth_v2']['staged_approach']['outer_surface']
    limits=settings['depth_v2']['staged_approach']['qualified_outer_correspondence']
    n=np.asarray(reference['normal'],float);surface=np.asarray(reference['surface'],float)
    points=np.asarray(points,float)
    semantic_n=np.asarray(fix['normal']);tangent=np.array([-semantic_n[1],semantic_n[0]])
    low,high=fix['finite_edge_tangent_interval_m'];along=points[:,:2]@tangent
    height=settings['depth_v2']['full_height_map']['body_bounds_m'][1][2]
    keep=abs((points[:,:2]-surface[:2])@n)<=limits['maximum_plane_shift_m']
    keep&=(along>=low-settings['current_support_geometry']['edge_overlap_tolerance_m'])
    keep&=(along<=high+settings['current_support_geometry']['edge_overlap_tolerance_m'])
    keep&=(points[:,2]>=p['minimum_height_m'])&(points[:,2]<=height)
    patch=points[keep]
    if len(patch)<config['docking']['min_surface_points']:return None
    _,ids=np.unique(np.floor(patch/p['voxel_m']).astype(np.int64),axis=0,return_index=True)
    patch=patch[np.sort(ids)]
    if len(patch)>p['maximum_points']:
        patch=patch[np.linspace(0,len(patch)-1,p['maximum_points'],dtype=int)]
    if len(patch)<config['docking']['min_surface_points']:return None
    anchor=np.median(patch,axis=0)
    # The established horizontal normal disambiguates a thin rim: fit its XY
    # line, rather than requiring three well-conditioned points in a 3D plane.
    _,singular,vt=np.linalg.svd(patch[:,:2]-anchor[:2],full_matrices=False)
    if len(singular)<2 or singular[0]<.03:return None
    normal=vt[-1]
    if normal@n<0:normal=-normal
    if normal@n<math.cos(limits['maximum_normal_change_rad']):return None
    if normal@(np.asarray(pose)[:2]-anchor[:2])<=0:return None
    selected=patch[abs((patch[:,:2]-anchor[:2])@normal)<=config['docking']['plane_tolerance_m']]
    if (len(selected)<config['docking']['min_surface_points'] or
            len(selected)/len(patch)<config['docking']['min_plane_inlier_ratio']):return None
    tangent=np.array([-n[1],n[0]])
    overlap=float(np.ptp(np.quantile(selected[:,:2]@tangent,[.02,.98])))
    span=float(np.ptp(np.quantile(selected[:,2],[.02,.98])))
    if overlap<p['minimum_overlap_m'] or span<p['minimum_vertical_span_m']:return None
    anchor=np.median(selected,axis=0)
    shift=float((anchor[:2]-surface[:2])@normal/(normal@n))
    if abs(shift)>limits['maximum_plane_shift_m']:return None
    # Compare and report ranges at the same reference tangent; a changing
    # visible patch centre must not masquerade as front/back motion.
    anchor[:2]=surface[:2]+n*shift
    outward=float((anchor[:2]-np.asarray(fix['surface'])[:2])@semantic_n)
    if not -p['maximum_inward_shift_m']<=outward<=p['maximum_outward_shift_m']:return None
    clipped_overlap=None
    if limits.get('require_original_semantic_predicates',False):
        # Reuse the original finite semantic extent, normal and centre-side
        # conditions. Width within the expanded ROI alone is insufficient.
        semantic_tangent=np.array([-semantic_n[1],semantic_n[0]])
        lower,upper=np.quantile(selected[:,:2]@semantic_tangent,[.02,.98])
        clipped_overlap=min(high,float(upper))-max(low,float(lower))
        if (clipped_overlap<p['minimum_overlap_m'] or
                normal@semantic_n<math.cos(p['maximum_normal_change_rad']) or
                normal@(np.asarray(fix['center'])[:2]-anchor[:2])>.04):return None
    return dict(surface=anchor,normal=normal,quality=float(len(selected)/len(patch)),
        visible_patch_overlap_m=overlap,visible_patch_vertical_span_m=span,
        measured_points=len(selected),plane_shift_m=abs(outward),outward_shift_m=outward,
        geometry_kind='observed_outer_support',free_space_authority=False,
        qualified_outer_correspondence=True,correspondence_reference_sequence=reference['outer_sequence'],
        correspondence_reference_time_s=reference['outer_time_s'],correspondence_plane_shift_m=shift,
        correspondence_original_age_s=reference['original_age_s'],
        **(dict(finite_semantic_overlap_m=clipped_overlap,original_semantic_predicates_checked=True)
           if clipped_overlap is not None else {}))
