"""Conservative acceleration of unchanged complete pixel-cell volume tests.

Batch culling can only remove witnesses. It never supplies positive freedom.
Exact v17 clipping is needed only for ambiguous pixels; pixels beyond the
volume's global far bound plus a numerical guard cannot falsify the proof.
There is no cached positive geometry or renewed source deadline.
"""
import numpy as np
from scipy.spatial import QhullError

from .free_volume import FreeVolumeMemory
from .v17_pixel_volume import convex_volume_pixel_proof,pixel_cell_depth_bounds,transform


def selective_convex_volume_proof(vertices,camera_from_map,depth,camera,settings,necessary_samples=False):
    vertices=np.asarray(vertices,float)
    if vertices.shape!=(8,3) or not np.isfinite(vertices).all():return False
    edges=np.array([vertices[2]-vertices[0],vertices[6]-vertices[0],vertices[1]-vertices[0]])
    lengths=np.linalg.norm(edges,axis=1)
    if (lengths<1e-9).any():
        return convex_volume_pixel_proof(vertices,camera_from_map,depth,camera,settings,necessary_samples)
    unit=edges/lengths[:,None]
    expected=vertices[0]+np.array([[0,0,0],[0,0,1],[1,0,0],[1,0,1],[1,1,0],[1,1,1],[0,1,0],[0,1,1]])@edges
    if not np.allclose(unit@unit.T,np.eye(3),atol=1e-9,rtol=0) or not np.allclose(vertices,expected,atol=1e-9,rtol=0):
        return convex_volume_pixel_proof(vertices,camera_from_map,depth,camera,settings,necessary_samples)
    optical=transform(vertices,camera_from_map)
    if optical[:,2].min()<camera['depth_min_m'] or optical[:,2].max()>settings['integration_max_depth_m']:return False
    k=np.asarray(camera['K'])
    uv=optical[:,:2]/optical[:,2,None]*np.diag(k)[:2]+k[:2,2]-camera['pixel_center_offset']
    low=np.nextafter(uv.min(0),-np.inf);high=np.nextafter(uv.max(0),np.inf)
    if (low<0).any() or (high>[depth.shape[1]-1,depth.shape[0]-1]).any():return False
    if necessary_samples:
        center=optical.mean(0)
        center_uv=center[:2]/center[2]*np.diag(k)[:2]+k[:2,2]-camera['pixel_center_offset']
        sampled_uv=np.vstack((uv,center_uv));sampled_z=np.r_[optical[:,2],center[2]]
        indices=np.rint(sampled_uv).astype(int);measured=depth[indices[:,1],indices[:,0]].astype(float)
        if (not np.isfinite(measured).all() or (measured<camera['depth_min_m']).any() or (measured>camera['depth_max_m']).any()):return False
        error=settings['depth_error_constant_m']+settings['depth_error_quadratic_m']*measured**2
        if (measured-error<sampled_z-1e-8).any():return False
    x0,y0=np.floor(low).astype(int);x1,y1=np.ceil(high).astype(int)
    xx,yy=np.meshgrid(np.arange(x0,x1+1),np.arange(y0,y1+1))
    measured=depth[y0:y1+1,x0:x1+1].ravel().astype(float)
    error=settings['depth_error_constant_m']+settings['depth_error_quadratic_m']*measured**2
    valid=np.isfinite(measured)&(measured>=camera['depth_min_m'])&(measured<=camera['depth_max_m'])
    # Inputs here are rigid transforms of AABBs from FreeVolumeMemory. Expanding
    # their six orthogonal unit-normal planes by v17's 1e-10 clipping tolerance
    # changes the far support by <=sqrt(3)*1e-10 m. A 1 um guard is conservative.
    ambiguous=~valid|(measured-error<=optical[:,2].max()+1e-6)
    if not ambiguous.any():return True
    try:bounds=pixel_cell_depth_bounds(optical,xx.ravel()[ambiguous],yy.ravel()[ambiguous],camera)
    except (QhullError,ValueError,FloatingPointError):return False
    if np.isposinf(bounds).any():return False
    active=np.isfinite(bounds)
    subset=measured[ambiguous];subset_valid=valid[ambiguous]
    subset_error=error[ambiguous]
    return bool((subset_valid[active]&(subset[active]-subset_error[active]>bounds[active])).all())


class SelectiveFreeVolumeMemory(FreeVolumeMemory):
    def _pixel_volume_proof(self,*args):return selective_convex_volume_proof(*args)

    def _filter_candidates(self,candidates,vertices,now_s,horizon_s,origin,query_position_budget_m,query_yaw_budget_rad):
        if not candidates:return []
        positions=np.asarray([f.base_origin_xy for f in candidates])
        source_radius=np.linalg.norm(vertices[None,:,:2]-positions[:,None,:],axis=2).max(1)
        query_radius=np.linalg.norm(vertices[:,:2]-origin,axis=1).max()
        padding=np.asarray([f.position_budget_m for f in candidates])+query_position_budget_m
        padding+=source_radius*np.asarray([f.yaw_budget_rad for f in candidates])+query_radius*query_yaw_budget_rad
        padding+=(now_s+horizon_s-np.asarray([f.observed_s for f in candidates]))*.002
        low=np.broadcast_to(vertices.min(0),(len(candidates),3)).copy();high=np.broadcast_to(vertices.max(0),low.shape).copy()
        low[:,:2]-=padding[:,None];high[:,:2]+=padding[:,None]
        mask=np.array([[0,0,0],[0,0,1],[1,0,0],[1,0,1],[1,1,0],[1,1,1],[0,1,0],[0,1,1]],bool)
        expanded=np.where(mask[None,:,:],high[:,None,:],low[:,None,:])
        matrices=np.asarray([f.camera_from_local for f in candidates])
        optical=np.einsum('fni,fji->fnj',expanded,matrices[:,:3,:3])+matrices[:,None,:3,3]
        uv=optical[:,:,:2]/np.maximum(optical[:,:,2,None],1e-15)*np.diag(self.k)[:2]+self.k[:2,2]-.5
        # This is a negative-only prefilter. Keep near-boundary cases for the
        # scalar predicate so BLAS rounding cannot decide a pixel boundary.
        eps=1e-8
        sizes=np.array([[f.depth.shape[1]-1,f.depth.shape[0]-1] for f in candidates])
        visible=(optical[:,:,2].min(1)>=self.depth_range[0]-eps)&(optical[:,:,2].max(1)<=self.depth_range[1]+eps)
        visible&=(uv.min(1)>=-eps).all(1)&(uv.max(1)<=sizes+eps).all(1)
        chosen=np.flatnonzero(visible)
        if not len(chosen):return []
        p=optical[chosen];center=p.mean(1)
        center_uv=center[:,:2]/center[:,2,None]*np.diag(self.k)[:2]+self.k[:2,2]-.5
        sampled_uv=np.concatenate((uv[chosen],center_uv[:,None,:]),axis=1)
        sampled_z=np.concatenate((p[:,:,2],center[:,2,None]),axis=1)
        indices=np.rint(sampled_uv).astype(int)
        keep=[]
        for row,index in enumerate(chosen):
            f=candidates[index];xy=indices[row]
            # Keep all edge/tie cases rather than selecting a potentially
            # different pixel than the original scalar floating-point path.
            fraction=sampled_uv[row]-np.floor(sampled_uv[row])
            if (np.abs(fraction-.5)<eps).any() or (xy<0).any() or (xy>sizes[index]).any():
                keep.append(f);continue
            measured=f.depth[xy[:,1],xy[:,0]].astype(float)
            valid=np.isfinite(measured)&(measured>=self.depth_range[0])&(measured<=self.depth_range[1])
            error=.005+.001*measured**2
            if valid.all() and (measured-error>=sampled_z[row]-1e-8-eps).all():keep.append(f)
        return keep
