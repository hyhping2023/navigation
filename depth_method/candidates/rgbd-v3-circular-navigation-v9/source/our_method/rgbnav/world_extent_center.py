"""Measure the horizontal middle on a measured plane before averaging edges.

Pixel bbox midpoints are not invariant to perspective. The extrema of a
projective coordinate occur on the mask boundary while its ray denominator
keeps one sign, so contour vertices suffice without projecting every pixel.
"""
import cv2
import numpy as np


def world_extent_center(mask,camera,K,normal,offset):
    contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not contours:return None
    uv=np.concatenate([c.reshape(-1,2) for c in contours]).astype(float)
    if len(uv)<4:return None
    rays=np.column_stack(((uv[:,0]-K[0,2])/K[0,0],(uv[:,1]-K[1,2])/K[1,1],np.ones(len(uv))))
    direction=rays@camera[:3,:3].T;denominator=direction[:,:2]@normal
    if (abs(denominator)<.2).any():return None
    parameter=(offset-normal@camera[:2,3])/denominator
    if not np.isfinite(parameter).all() or (parameter<=0.).any():return None
    xy=camera[:2,3]+parameter[:,None]*direction[:,:2]
    tangent=np.array([-normal[1],normal[0]]);position=xy@tangent
    center=normal*offset+tangent*.5*(position.min()+position.max())
    return dict(center_xy=center,tangent_extent_m=[float(position.min()),float(position.max())],
        contour_vertices=len(uv),projected_boundary_xy=xy)
