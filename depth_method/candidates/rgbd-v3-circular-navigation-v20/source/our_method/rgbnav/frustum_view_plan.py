"""Plan independent full-silhouette views from the actual stopped base pose.

The seed camera supplies the angular reference. These are observation intents,
never metric stereo sources or arrival certificates. Collision validation is
supplied by the same known-space rectangular checker used by navigation.
"""
import math
import cv2
import numpy as np


def wrap(a):return math.atan2(math.sin(a),math.cos(a))


def camera_at(pose,base_camera):
    c,s=np.cos(pose[2]),np.sin(pose[2]);base=np.eye(4)
    base[:2,:2]=[[c,-s],[s,c]];base[:2,3]=pose[:2]
    return base@base_camera


def plan_views(mask,source_camera,stopped_pose,base_camera,K,normal,offset,turn_clear,*,margin_px=8.,separation_rad=.075,prefer_pair=True):
    contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not contours:return None,dict(reason='missing_full_source_contour')
    uv=np.concatenate([c.reshape(-1,2) for c in contours]).astype(float)
    if uv[:,0].min()<=3 or uv[:,0].max()>=mask.shape[1]-4:return None,dict(reason='source_horizontally_clipped')
    ray=np.column_stack(((uv[:,0]-K[0,2])/K[0,0],(uv[:,1]-K[1,2])/K[1,1],np.ones(len(uv))))@source_camera[:3,:3].T
    denominator=ray[:,:2]@normal
    if (abs(denominator)<.2).any():return None,dict(reason='unobservable_source_plane')
    distance=(offset-normal@source_camera[:2,3])/denominator
    if not np.isfinite(distance).all() or (distance<=0).any():return None,dict(reason='invalid_plane_intersection')
    world=source_camera[:3,3]+ray*distance[:,None]
    reference=math.atan2(source_camera[1,2],source_camera[0,2])-math.atan2(base_camera[1,2],base_camera[0,2])
    candidates=[]
    for delta in np.linspace(-.3,.3,121):
        pose=np.r_[stopped_pose[:2],wrap(reference+delta)];camera=camera_at(pose,base_camera)
        optical=(world-camera[:3,3])@camera[:3,:3]
        if (optical[:,2]<=.1).any():continue
        u=optical[:,0]/optical[:,2]*K[0,0]+K[0,2]
        reserve=float(min(u.min(),mask.shape[1]-1-u.max()))
        if reserve<margin_px:continue
        if not turn_clear(stopped_pose,pose[2]):continue
        source_heading=math.atan2(source_camera[1,2],source_camera[0,2])
        camera_heading=math.atan2(camera[1,2],camera[0,2])
        independent=bool(abs(wrap(camera_heading-source_heading))>=separation_rad
            or np.linalg.norm(camera[:2,3]-source_camera[:2,3])>=.045)
        candidates.append(dict(pose=pose,margin_px=reserve,independent=independent,delta_rad=float(delta)))
    singles=[v for v in candidates if v['independent']]
    if singles and not prefer_pair:
        chosen=min(singles,key=lambda v:abs(wrap(v['pose'][2]-stopped_pose[2]))-.001*v['margin_px'])
        return np.array([chosen['pose']]),dict(reason='one_source_relative_independent_full_view',candidates=len(candidates),
            minimum_pixel_margin=chosen['margin_px'],source_relative_delta_rad=chosen['delta_rad'])
    pairs=[]
    for a in candidates:
        for b in candidates:
            separation=abs(wrap(b['pose'][2]-a['pose'][2]))
            if separation<separation_rad:continue
            # Both turns from the stopped pose already passed. Their union
            # covers the intermediate arc unless the shortest pair turn
            # crosses the opposite branch of the circle.
            ra=wrap(a['pose'][2]-stopped_pose[2]);rb=wrap(b['pose'][2]-stopped_pose[2])
            if abs(ra-rb)>math.pi and not turn_clear(a['pose'],b['pose'][2]):continue
            travel=abs(wrap(a['pose'][2]-stopped_pose[2]))+separation
            pairs.append((travel-.001*min(a['margin_px'],b['margin_px']),a,b))
    if not pairs:
        if singles:
            chosen=min(singles,key=lambda v:abs(wrap(v['pose'][2]-stopped_pose[2]))-.001*v['margin_px'])
            return np.array([chosen['pose']]),dict(reason='one_source_relative_independent_full_view',candidates=len(candidates),
                minimum_pixel_margin=chosen['margin_px'],source_relative_delta_rad=chosen['delta_rad'])
        return None,dict(reason='full_view_frustum_requires_farther_staging',candidates=len(candidates))
    _,a,b=min(pairs,key=lambda v:v[0])
    return np.array([a['pose'],b['pose']]),dict(reason='two_independent_views_inside_full_mask_frustum',candidates=len(candidates),
        minimum_pixel_margin=min(a['margin_px'],b['margin_px']),pair_separation_rad=abs(wrap(b['pose'][2]-a['pose'][2])))
