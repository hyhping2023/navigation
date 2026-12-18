"""Independent geometry audit for a work-area front approach; evaluator only."""
import math
from .target_centered import score as camera_geometry

def geometry_score(pose,category,target_bounds,workareas,definition,config,outcome,contacts):
    score=camera_geometry(pose,category,target_bounds,workareas,config,outcome,contacts)
    normal=definition['normal'];desired=math.atan2(-normal[1],-normal[0])
    delta=float(pose[2])-desired;error=abs(math.atan2(math.sin(delta),math.cos(delta)))
    aligned=error<=config['development']['stage2_navigation']['operable']['arrival_yaw_rad']
    return dict(score,scoring_protocol='workarea_front_geometry_audit_v1',audit_only=True,
        surface_normal_tolerance_applied=True,independent_front_yaw_error_rad=error,front_aligned=aligned,
        geometry_success=bool(score['near'] and aligned and outcome=='arrived_rgbd_confirmed' and not contacts),
        success=False,visible_working_region_review_required=True,GT_policy_input=False)
