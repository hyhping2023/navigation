"""A one-sided crop constrains a VIEW move, never target centre or free space."""
import math
import numpy as np


def lateral_view_shift(observation,live,pose,tangent,rgb_from_base,intrinsics,width,limit):
    crop=observation['crop'];left=bool(crop['left']);right=bool(crop['right'])
    if left==right or live.get('point_base') is None:return None
    bounds=observation['bounds']
    # With right clipping, this is a lower bound on the actual image centre;
    # with left clipping it is an upper bound. Do not treat it as a centre fix.
    bound=.5*(bounds[0]+width) if right else .5*(bounds[2]+1)
    pixels=width*.5-bound
    if abs(pixels)<=width*.05:return None
    point=np.asarray(live['point_base'],float)
    optical=rgb_from_base[:3,:3]@point+rgb_from_base[:3,3]
    if not np.isfinite(optical).all() or optical[2]<=.1:return None
    c,s=math.cos(pose[2]),math.sin(pose[2])
    base_tangent=np.r_[np.asarray(tangent)@np.array([[c,-s],[s,c]]),0.]
    direction=rgb_from_base[:3,:3]@base_tangent
    derivative=-intrinsics[0,0]*(direction[0]*optical[2]-optical[0]*direction[2])/optical[2]**2
    if abs(derivative)<1e-6:return None
    shift=float(np.clip(pixels/derivative,-limit,limit))
    if abs(shift)<.04:return None
    return dict(tangent_shift_m=shift,crop_side='right' if right else 'left',
        centre_bound_px=bound,centre_was_measured=False,free_space_authority=False)
