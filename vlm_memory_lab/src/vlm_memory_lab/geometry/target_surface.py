"""Measure a VLM-proposed front-edge region using independent RGB/depth optics.

This is an experimental target-relative measurement, not an instance identity,
arrival, collision or calibrated-confidence certificate. No scene map is read.
"""
import math
import numpy as np
from .free_volume import box_vertices
from .v17_pixel_volume import transform


def projected_depth_points(depth,depth_k,rgb_k,depth_to_base,rgb_to_base,rgb_shape):
    depth=np.asarray(depth);h,w=rgb_shape[:2]
    yy,xx=np.nonzero(np.isfinite(depth)&(depth>=.25)&(depth<=2.88))
    z=depth[yy,xx]
    optical=np.column_stack(((xx-depth_k[0,2])*z/depth_k[0,0],(yy-depth_k[1,2])*z/depth_k[1,1],z))
    base=transform(optical,depth_to_base)
    rgb=transform(base,np.linalg.inv(rgb_to_base));valid=rgb[:,2]>.01
    base,rgb=base[valid],rgb[valid]
    uv=rgb[:,:2]/rgb[:,2,None]*np.array([rgb_k[0,0],rgb_k[1,1]])+np.array([rgb_k[0,2],rgb_k[1,2]])
    pixel=np.floor(uv+.5).astype(int)
    valid=(pixel[:,0]>=0)&(pixel[:,0]<w)&(pixel[:,1]>=0)&(pixel[:,1]<h)
    base,rgb,uv,pixel=base[valid],rgb[valid],uv[valid],pixel[valid]
    # Each RGB pixel contributes only its nearest projected depth return.
    order=np.argsort(rgb[:,2],kind="stable");keys=pixel[order,1]*w+pixel[order,0]
    _,first=np.unique(keys,return_index=True);keep=order[first]
    return base[keep],uv[keep]


def measure_front_edge(depth,depth_k,rgb_k,depth_to_base,rgb_to_base,rgb_shape,roi,collision_bounds,*,frame_id,observed_s):
    roi=np.asarray(roi,float)
    if (roi.shape!=(4,) or not np.isfinite(roi).all() or not 0<=roi[0]<roi[2]<=1 or not 0<=roi[1]<roi[3]<=1):
        raise ValueError("invalid_normalized_RGB_region")
    result={"valid":False,"source_frame_id":frame_id,"observed_s":observed_s,"rgb_roi_normalized":roi.tolist(),
        "association":"VLM_proposed_worktable_front_edge; identity_not_certified","calibrated_error_bound":False,
        "arrival_verified":False,"motion_authorized":False}
    points,uv=projected_depth_points(depth,depth_k,rgb_k,depth_to_base,rgb_to_base,rgb_shape)
    h,w=rgb_shape[:2];lo=roi[:2]*[w,h];hi=roi[2:]*[w,h]
    mask=(uv>=lo).all(1)&(uv<=hi).all(1)
    all_points,all_uv=points,uv
    points=points[mask];result["projected_region_returns"]=len(points)
    if len(points)<20:return dict(result,reason="insufficient_front_edge_returns")
    # A front edge should extend laterally and be thin along the approach axis.
    # Search measured front-depth clusters; no furniture coordinates or height.
    candidates=[]
    for x in np.arange(max(.1,float(points[:,0].min())),float(points[:,0].max())+.015,.015):
        q=points[abs(points[:,0]-x)<=.015]
        if len(q)>=20 and np.ptp(q[:,1])>=.25:
            candidates.append(q)
    if not candidates:return dict(result,reason="no_laterally_supported_front_edge")
    q=min(candidates,key=lambda q:float(np.median(q[:,0])))
    _,_,plane_vectors=np.linalg.svd(q-np.mean(q,axis=0),full_matrices=False)
    plane_normal=plane_vectors[-1]
    if abs(plane_normal[2])>.35 or np.ptp(q[:,2])<.008:
        return dict(result,reason="selected_region_does_not_support_vertical_front_rim")
    center=np.median(q[:,:2],axis=0)
    _,_,vectors=np.linalg.svd(q[:,:2]-center,full_matrices=False)
    normal=vectors[-1]
    if normal[0]<0:normal=-normal
    residual=abs((q[:,:2]-center)@normal)
    result.update(fit_returns=len(q),lateral_span_m=float(np.ptp(q[:,1])),fit_residual_p95_m=float(np.quantile(residual,.95)))
    if normal[0]<.7 or np.quantile(residual,.95)>.015:return dict(result,reason="front_edge_orientation_or_residual_unreliable")
    vertices=np.concatenate([box_vertices(*np.asarray(b["bounds_base_m"])) for b in collision_bounds])
    face=float(np.median(q[:,:2]@normal));robot_support=float(np.max(vertices[:,:2]@normal))
    # A front-rim rectangle must not select the background immediately below
    # a nearer foreground tabletop/rim. This veto uses the original projected
    # returns, not the scene map or a known furniture coordinate.
    upper=(all_uv[:,0]>=lo[0])&(all_uv[:,0]<=hi[0])&(all_uv[:,1]>=lo[1]-.045*h)&(all_uv[:,1]<lo[1])
    if upper.sum()>=20:
        foreground=float(np.quantile(all_points[upper,:2]@normal,.25))
        result["above_region_foreground_separation_m"]=face-foreground
        if face-foreground>.08:
            return dict(result,reason="foreground_above_ROI_contradicts_front_rim")
    gap=face-robot_support
    spread=max(.01,float(np.quantile(residual,.95)))
    return dict(result,valid=True,reason="measured_RGB_associated_front_edge",front_clearance_estimate_m=gap,
        front_clearance_descriptive_interval_m=[gap-spread,gap+spread],
        face_normal_yaw_rad=float(math.atan2(normal[1],normal[0])),
        region_bearing_rad=float(math.atan2(center[1],center[0])),surface_center_base_m=[*center.tolist(),float(np.median(q[:,2]))],
        interval_is_calibrated_confidence=False,metric_definition="normal distance from robot collision support to selected visible front-edge plane")
