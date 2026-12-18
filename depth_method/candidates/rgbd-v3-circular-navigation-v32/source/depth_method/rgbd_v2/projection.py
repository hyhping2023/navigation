"""Every valid native-depth return, with its full metric uncertainty bounds."""
import numpy as np
from rgbdnav.contracts import base_from_optical,pose_matrix,transform


def measured_returns(frame,adapter,pose,config):
    frame.validate(config);depth=frame.depth_m;camera=config['camera']
    valid=(adapter.circle&np.isfinite(depth)&(depth>=camera['depth_min_m'])&
           (depth<=camera['depth_max_m']))
    own=(np.isfinite(adapter.self_depth)&np.isfinite(depth)&
         (np.abs(depth-adapter.self_depth)<=config['development']['self_depth_match_tolerance_m']))
    v,u=np.nonzero(valid&~own);z=depth[v,u];k=np.asarray(camera['K'])
    points=np.column_stack(((u+.5-k[0,2])*z/k[0,0],(v+.5-k[1,2])*z/k[1,1],z))
    z=points[:,2]
    error=config['mapping']['depth_error_constant_m']+config['mapping']['depth_error_quadratic_m']*z*z
    matrix=pose_matrix(pose)@base_from_optical(config['camera'])
    world=transform(points,matrix)
    uncertainty=np.abs((points*(error/z)[:,None])@matrix[:3,:3].T)
    return world,uncertainty,dict(valid_returns=len(points),depth_pixels=depth.size,
        pixel_stride=1,free_space_created=False,source_sequence=frame.sequence,
        filtering='registered_circular_range_and_matching_self_depth_template_only')

