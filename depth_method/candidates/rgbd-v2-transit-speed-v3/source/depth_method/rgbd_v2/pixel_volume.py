"""Complete convex-volume proofs using measured pixel cells and exact clipping.

Every source pixel cell intersecting the volume must remain valid. Its required depth is the
maximum depth of the volume intersected with that pixel pyramid; extrema lie
on original volume edges or on pyramid corner rays intersecting volume faces.
"""
import numpy as np
from scipy.spatial import ConvexHull,QhullError
from rgbdnav.contracts import transform


def pixel_cell_depth_bounds(optical, xx, yy, camera):
    optical=np.asarray(optical,float);xx=np.asarray(xx,float).ravel();yy=np.asarray(yy,float).ravel()
    k=np.asarray(camera['K']);offset=camera['pixel_center_offset']
    ul=(xx-.5+offset-k[0,2])/k[0,0];ur=(xx+.5+offset-k[0,2])/k[0,0]
    vl=(yy-.5+offset-k[1,2])/k[1,1];vr=(yy+.5+offset-k[1,2])/k[1,1]
    n=len(optical)//2
    bottom=np.arange(0,2*n,2);top=bottom+1
    a=np.r_[bottom,top,bottom];b=np.r_[np.roll(bottom,-1),np.roll(top,-1),top]
    first=optical[a];delta=optical[b]-first
    # Inside each pixel pyramid means each of these four values is >= 0.
    values=np.stack((first[None,:,0]-ul[:,None]*first[None,:,2],
        ur[:,None]*first[None,:,2]-first[None,:,0],
        first[None,:,1]-vl[:,None]*first[None,:,2],
        vr[:,None]*first[None,:,2]-first[None,:,1]),axis=-1)
    slopes=np.stack((delta[None,:,0]-ul[:,None]*delta[None,:,2],
        ur[:,None]*delta[None,:,2]-delta[None,:,0],
        delta[None,:,1]-vl[:,None]*delta[None,:,2],
        vr[:,None]*delta[None,:,2]-delta[None,:,1]),axis=-1)
    tolerance=1e-10
    positive=slopes>1e-18;negative=slopes<-1e-18
    denominator=np.where(positive|negative,slopes,1.)
    crossing=(-tolerance-values)/denominator
    low=np.maximum(0.,np.max(np.where(positive,crossing,-np.inf),axis=-1))
    high=np.minimum(1.,np.min(np.where(negative,crossing,np.inf),axis=-1))
    valid=(low<=high)&~np.any((~positive&~negative)&(values<-tolerance),axis=-1)
    edge_depth=np.maximum(first[None,:,2]+low*delta[None,:,2],first[None,:,2]+high*delta[None,:,2])
    bounds=np.max(np.where(valid,edge_depth,-np.inf),axis=1)
    normals=ConvexHull(optical).equations
    rays=np.stack((np.stack((ul,vl,np.ones(len(xx))),axis=1),
        np.stack((ul,vr,np.ones(len(xx))),axis=1),
        np.stack((ur,vl,np.ones(len(xx))),axis=1),
        np.stack((ur,vr,np.ones(len(xx))),axis=1)),axis=1)
    slopes=rays@normals[:,:3].T;values=normals[:,3]
    positive=slopes>1e-18;negative=slopes<-1e-18
    crossing=(tolerance-values)/np.where(positive|negative,slopes,1.)
    near=np.maximum(0.,np.max(np.where(negative,crossing,-np.inf),axis=-1))
    far=np.min(np.where(positive,crossing,np.inf),axis=-1)
    valid=(near<=far)&~np.any((~positive&~negative)&(values>tolerance),axis=-1)
    bounds=np.maximum(bounds,np.max(np.where(valid,far,-np.inf),axis=1))
    return bounds


def convex_volume_pixel_proof(vertices,camera_from_map,depth,camera,settings,necessary_samples=False):
    vertices=np.asarray(vertices,float)
    if vertices.ndim!=2 or vertices.shape[1]!=3 or len(vertices)<6 or not np.isfinite(vertices).all():return False
    optical=transform(vertices,camera_from_map)
    if optical[:,2].min()<camera['depth_min_m'] or optical[:,2].max()>settings['integration_max_depth_m']:return False
    k=np.asarray(camera['K']);uv=optical[:,:2]/optical[:,2,None]*np.diag(k)[:2]+k[:2,2]-camera['pixel_center_offset']
    low=np.nextafter(uv.min(0),-np.inf);high=np.nextafter(uv.max(0),np.inf)
    if (low<0).any() or (high>[depth.shape[1]-1,depth.shape[0]-1]).any():return False
    if necessary_samples:
        # These points belong to the convex volume. A containing pixel must
        # prove at least their optical depth. Failure is conclusive; success
        # still requires the original complete pixel-pyramid clipping below.
        center=optical.mean(0)
        center_uv=center[:2]/center[2]*np.diag(k)[:2]+k[:2,2]-camera['pixel_center_offset']
        sampled_uv=np.vstack((uv,center_uv));sampled_z=np.r_[optical[:,2],center[2]]
        indices=np.rint(sampled_uv).astype(int)
        measured=depth[indices[:,1],indices[:,0]].astype(float)
        if (not np.isfinite(measured).all() or (measured<camera['depth_min_m']).any() or
                (measured>camera['depth_max_m']).any()):return False
        error=settings['depth_error_constant_m']+settings['depth_error_quadratic_m']*measured**2
        if (measured-error<sampled_z-1e-8).any():return False
    x0,y0=np.floor(low).astype(int);x1,y1=np.ceil(high).astype(int)
    patch=depth[y0:y1+1,x0:x1+1]
    xx,yy=np.meshgrid(np.arange(x0,x1+1),np.arange(y0,y1+1))
    try:bounds=pixel_cell_depth_bounds(optical,xx,yy,camera)
    except (QhullError,ValueError,FloatingPointError):return False
    active=np.isfinite(bounds)
    if not active.any() or np.isposinf(bounds).any():return False
    measured=patch.ravel()[active].astype(float)
    if not np.isfinite(measured).all() or (measured<camera['depth_min_m']).any() or (measured>camera['depth_max_m']).any():return False
    error=settings['depth_error_constant_m']+settings['depth_error_quadratic_m']*measured**2
    return bool((measured-error>bounds[active]).all())
