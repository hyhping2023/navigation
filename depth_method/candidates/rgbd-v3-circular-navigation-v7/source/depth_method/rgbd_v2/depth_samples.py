"""The original normal samples computed only at the requested pixel locations."""
import numpy as np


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
