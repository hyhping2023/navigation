"""RGB low-obstacle coverage; never consumes scene reference geometry."""
import numpy as np
from scipy import ndimage
from .geometry import camera_intrinsics,base_from_camera


def vertical_points(depth,config,*,stride=4):
    depth=np.asarray(depth,float)[::stride,::stride]
    intrinsics=camera_intrinsics(config['camera']);transform=base_from_camera(config['camera'])
    v,u=np.indices(depth.shape);u=u*stride;v=v*stride
    optical=np.stack(((u-intrinsics[0,2])*depth/intrinsics[0,0],
        (v-intrinsics[1,2])*depth/intrinsics[1,1],depth),axis=-1)
    points=optical@transform[:3,:3].T+transform[:3,3]
    dx=points[1:-1,2:]-points[1:-1,:-2]
    dy=points[2:,1:-1]-points[:-2,1:-1]
    normal=np.cross(dx,dy);norm=np.linalg.norm(normal,axis=-1)
    vertical=abs(normal[...,2])<=.45*np.maximum(norm,1e-12)
    mid=points[1:-1,1:-1];z=depth[1:-1,1:-1]
    valid=(np.isfinite(mid).all(-1)&(z>=.55)&(z<=3.5)&(norm>1e-7)&vertical
        &(mid[...,2]>=.045)&(mid[...,2]<=1.04)&(mid[...,0]>=.35))
    labels,count=ndimage.label(valid)
    sizes=np.bincount(labels.ravel());sizes[0]=0
    valid &= sizes[labels]>=12
    uv=np.stack((u[1:-1,1:-1],v[1:-1,1:-1]),axis=-1)
    return mid[valid],uv[valid]


def independent_view(a,b):
    return np.linalg.norm(a[:2]-b[:2])>=.035 or abs(np.arctan2(np.sin(a[2]-b[2]),np.cos(a[2]-b[2])))>=.06


class LowObstacleMemory:
    """Retain observed low vertical surfaces while they leave the camera view.

    This is a prototype heuristic, not a calibrated depth confidence bound.
    Laser free rays never erase its observations. Two independent RGB free
    observations may remove a voxel; mere age or camera clipping may not.
    """
    def __init__(self,config):
        self.config=config;self.voxels={};self.stats={}

    def update(self,geometry,time_s):
        base=geometry.map_from_base
        pose=np.r_[base[:2,3],np.arctan2(base[1,0],base[0,0])]
        depth=geometry.depth_m;camera=geometry.map_from_camera
        intrinsics=camera_intrinsics(self.config['camera'])
        removed=[]
        if self.voxels:
            keys=list(self.voxels);records=[self.voxels[key] for key in keys]
            xyz=np.array([r['xyz'] for r in records]);optical=(xyz-camera[:3,3])@camera[:3,:3]
            z=optical[:,2];uv=np.rint(optical[:,:2]/np.maximum(z[:,None],1e-8)
                *np.array([intrinsics[0,0],intrinsics[1,1]])+intrinsics[:2,2]).astype(int)
            visible=(z>=.55)&(z<=3.5)&(uv[:,0]>=0)&(uv[:,0]<depth.shape[1])&(uv[:,1]>=0)&(uv[:,1]<depth.shape[0])
            for i in np.flatnonzero(visible):
                u,v=uv[i];observed=depth[v,u];record=records[i]
                free=bool(np.isfinite(observed) and observed>z[i]+.12+.08*z[i])
                if free and (record['free_pose'] is None or independent_view(pose,record['free_pose'])):
                    record['free_votes']+=1;record['free_pose']=pose.copy()
                    if record['free_votes']>=2:removed.append(keys[i])
        for key in removed:self.voxels.pop(key,None)
        points,_=vertical_points(depth,self.config)
        # The proven stove failure is below the C1 layer. This first guard
        # explicitly addresses that height band, without claiming 3D coverage.
        points=points[points[:,2]<=self.config['lidar']['base_from_lidar_translation_m'][2]-.01]
        world=points@base[:3,:3].T+base[:3,3]
        if len(world):
            cells=np.floor(world/.05).astype(int)
            unique,inverse=np.unique(cells,axis=0,return_inverse=True)
            sums=np.zeros((len(unique),3));np.add.at(sums,inverse,world)
            means=sums/np.bincount(inverse)[:,None]
            for cell,xyz in zip(unique,means):
                key=tuple(cell);record=self.voxels.get(key)
                if record is None:
                    self.voxels[key]=dict(xyz=xyz,positive_votes=1,positive_pose=pose.copy(),free_votes=0,free_pose=None)
                else:
                    record['free_votes']=0
                    if independent_view(pose,record['positive_pose']):
                        record['positive_votes']=min(3,record['positive_votes']+1)
                        record['positive_pose']=pose.copy()
        self.stats=dict(source='estimated_RGB_low_vertical_surface_memory',positive_voxels=len(self.voxels),
            confirmed_voxels=sum(r['positive_votes']>=2 for r in self.voxels.values()),
            removed_by_independent_RGB_free_views=len(removed),time_s=time_s,
            age_does_not_clear=True,laser_free_does_not_clear=True,full_height_coverage=False)

    def occupied_mask(self,grid):
        mask=np.zeros(grid.seen.shape,bool)
        xyz=np.array([r['xyz'] for r in self.voxels.values() if r['positive_votes']>=2]).reshape(-1,3)
        if len(xyz):
            cells=grid.cells(xyz[:,:2]);cells=cells[grid.inside(cells)]
            mask[tuple(cells.T)]=True
            # A fixed extra 5cm envelope is a prototype safety heuristic.
            mask=ndimage.binary_dilation(mask,iterations=1)
        return mask
