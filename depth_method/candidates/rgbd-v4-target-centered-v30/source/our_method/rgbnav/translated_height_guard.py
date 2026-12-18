"""Current low-depth veto plus persistent evidence from translated RGB views."""
import numpy as np
from scipy import ndimage
from .geometry import camera_intrinsics
from .rgb_height_guard import vertical_points,independent_view


class TranslatedLowObstacleMemory:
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
        positive_view=camera[:2,3].copy();self.time=float(time_s)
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
                    self.voxels[key]=dict(xyz=xyz,positive_votes=1,positive_pose=positive_view.copy(),free_votes=0,free_pose=None,last_positive_s=float(time_s))
                else:
                    record['free_votes']=0;record['last_positive_s']=float(time_s)
                    if np.linalg.norm(positive_view-record['positive_pose'])>=.08:
                        record['positive_votes']=min(3,record['positive_votes']+1)
                        record['positive_pose']=positive_view.copy()
        self.stats=dict(source='estimated_RGB_low_vertical_surface_memory',positive_voxels=len(self.voxels),
            confirmed_voxels=sum(r['positive_votes']>=2 for r in self.voxels.values()),
            removed_by_independent_RGB_free_views=len(removed),time_s=time_s,
            age_does_not_clear_confirmed=True,unconfirmed_live_veto_age_s=.35,positive_camera_baseline_m=.08,laser_free_does_not_clear=True,full_height_coverage=False)

    def occupied_mask(self,grid):
        mask=np.zeros(grid.seen.shape,bool)
        xyz=np.array([r['xyz'] for r in self.voxels.values() if r['positive_votes']>=2 or getattr(self,'time',-1e6)-r['last_positive_s']<=.35]).reshape(-1,3)
        if len(xyz):
            cells=grid.cells(xyz[:,:2]);cells=cells[grid.inside(cells)]
            mask[tuple(cells.T)]=True
            # A fixed extra 5cm envelope is a prototype safety heuristic.
            mask=ndimage.binary_dilation(mask,iterations=1)
        return mask
