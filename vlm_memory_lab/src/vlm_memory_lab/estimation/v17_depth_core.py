"""Pure functions extracted unchanged from frozen v17; see V17_DEPTH_PROVENANCE.json.

No policy, simulator or privileged-pose imports. Thresholds remain those of v17.
"""
import math
import numpy as np
from scipy.spatial import cKDTree


def sparse_surface_samples(depth,camera,extrinsic,stride=6):
    h,w=depth.shape;v,u=np.mgrid[1:h-1:stride,1:w-1:stride]
    k=np.asarray(camera['K']);offset=camera['pixel_center_offset']
    def points(yy,xx):
        z=depth[yy,xx]
        cloud=np.stack(((xx+offset-k[0,2])*z/k[0,0],(yy+offset-k[1,2])*z/k[1,1],z),axis=-1)
        return cloud@extrinsic[:3,:3].T+extrinsic[:3,3]
    center=points(v,u);dx=points(v,u+1)-points(v,u-1);dy=points(v+1,u)-points(v-1,u)
    normals=np.cross(dx,dy);length=np.linalg.norm(normals,axis=2);normals/=np.maximum(length[...,None],1e-12)
    z=depth[v,u];good=np.isfinite(z)&np.isfinite(normals).all(axis=2)&(length>1e-9)&(abs(normals[:,:,2])<.8)
    for yy,xx in [(v-1,u),(v+1,u),(v,u-1),(v,u+1)]:
        other=depth[yy,xx];good&=np.isfinite(other)&(abs(other-z)<.04+.02*z)
    return center[good],normals[good]


def fit_depth_se2_clouds(source,target,normals,initial=None):
    """Measured full-SE(2) point-to-plane registration, with rank rejection.

    No translation is fixed or inferred from the command. A floor or a single
    wall cannot supply all three directions and must reject this fallback.
    """
    if min(len(source),len(target))<80:return None
    tree=cKDTree(target);translation=np.zeros(2);yaw=0.
    if initial is not None:
        initial=np.asarray(initial,float)
        if initial.shape!=(3,) or not np.isfinite(initial).all():
            raise ValueError('Finite measured SE2 initial estimate required')
        translation=initial[:2].copy();yaw=float(initial[2])
    for _ in range(16):
        c,s=math.cos(yaw),math.sin(yaw);rot=np.array([[c,-s],[s,c]])
        rotated=source.copy();rotated[:,:2]=source[:,:2]@rot.T
        predicted=rotated.copy();predicted[:,:2]+=translation
        distance,index=tree.query(predicted,k=1,workers=1);n=normals[index]
        residual=((predicted-target[index])*n).sum(1)
        good=(distance<.18)&(abs(residual)<.06)
        if good.sum()<80 or good.mean()<.35:return None
        j=np.column_stack((n[:,0],n[:,1],-n[:,0]*rotated[:,1]+n[:,1]*rotated[:,0]))[good]
        weights=np.minimum(1.,.015/np.maximum(abs(residual[good]),1e-9));h=(j.T*weights)@j
        if np.linalg.eigvalsh(h/good.sum())[0]<.002:return None
        update=-np.linalg.solve(h,j.T@(weights*residual[good]))
        length=np.linalg.norm(update[:2]);translation+=update[:2]*min(1.,.04/max(length,1e-9));yaw+=float(np.clip(update[2],-.06,.06))
        if np.linalg.norm(update)<1e-5:break
    median=float(np.median(abs(residual[good])))
    if median>.015:return None
    c,s=math.cos(yaw),math.sin(yaw)
    return np.array([[c,-s],[s,c]]),translation,int(good.sum()),median
