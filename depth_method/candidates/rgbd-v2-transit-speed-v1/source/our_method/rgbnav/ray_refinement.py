"""Staged query refinement: keep occupied cells; check their body intersection.

This refines collision queries only. It neither clears map cells nor reduces
the requested footprint margin. Both a current and an independent C1 view
must observe the entire intersecting polygon as free. RGB vetoes remain hard.
"""
import math
import numpy as np
from .laser_front import laser_pose_quality


def clip_polygon(polygon,normal,offset):
    if not len(polygon):return polygon
    result=[];previous=polygon[-1];before=float(previous@normal-offset)
    for point in polygon:
        after=float(point@normal-offset)
        if (before>=-1e-10)!=(after>=-1e-10):
            result.append(previous+(point-previous)*before/(before-after))
        if after>=-1e-10:result.append(point)
        previous,before=point,after
    return np.asarray(result,float).reshape(-1,2)


class RayView:
    def __init__(self,geometry,config):
        points=np.asarray(geometry.lidar_points,float)
        self.valid=points.shape==(500,3)
        if not self.valid:return
        self.step=2*math.pi/500;self.time=float(geometry.lidar_time_s)
        self.rotation=geometry.map_from_base[:2,:2].copy()
        self.pose=np.r_[geometry.map_from_base[:2,3],math.atan2(self.rotation[1,0],self.rotation[0,0])]
        mount=np.asarray(config['lidar']['base_from_lidar_translation_m'])
        self.origin=self.pose[:2]+mount[:2]@self.rotation.T
        distance=np.linalg.norm(points,axis=1)
        valid=np.isfinite(points).all(1)&(distance>=config['lidar']['min_range_m'])&(distance<=config['lidar']['max_range_m']+.04)
        angle=np.arctan2(points[:,1],points[:,0]);expected=np.arange(500)*self.step
        mismatch=abs(np.arctan2(np.sin(angle-expected),np.cos(angle-expected)))
        if np.any(mismatch[valid]>1e-4):self.valid=False;return
        if np.any(abs(points[valid,2])>1e-4):self.valid=False;return
        local=points+mount;a,b,c,d=config['robot']['footprint_xy_m']
        own=(local[:,0]>=a)&(local[:,0]<=c)&(local[:,1]>=b)&(local[:,1]<=d)
        self.ranges=np.where(valid&~own,distance,np.nan)
        self.bound=float(config['lidar']['measurement_bound_m'])

    def polygon_free(self,polygon):
        p=(np.asarray(polygon)-self.origin)@self.rotation
        if not len(p):return True
        center=p.mean(0);radii=np.linalg.norm(p,axis=1)
        if radii.min()<.10 or radii.max()>2.:return False
        middle=math.atan2(center[1],center[0]);angles=np.arctan2(p[:,1],p[:,0])
        delta=np.arctan2(np.sin(angles-middle),np.cos(angles-middle))
        if np.ptp(delta)>=math.pi:return False
        first=int(math.floor((middle+delta.min())/self.step))
        last=int(math.ceil((middle+delta.max())/self.step))
        indices=np.arange(first,last+1)%500;values=self.ranges[indices]
        if not np.isfinite(values).all():return False
        if radii.max()<values.min()-self.bound-1e-6:return True
        if last<=first:return False
        for index in range(first,last):
            lo=index*self.step;hi=(index+1)*self.step
            piece=clip_polygon(p,np.array([-math.sin(lo),math.cos(lo)]),0.)
            piece=clip_polygon(piece,np.array([math.sin(hi),-math.cos(hi)]),0.)
            if not len(piece):continue
            limit=min(self.ranges[index%500],self.ranges[(index+1)%500])-self.bound
            if np.linalg.norm(piece,axis=1).max()>=limit-1e-6:return False
        return True


def independent(a,b):
    return np.linalg.norm(a[:2]-b[:2])>=.035 or abs(math.atan2(math.sin(a[2]-b[2]),math.cos(a[2]-b[2])))>=.06


class RayRefinement:
    def __init__(self,config):
        self.config=config;self.current=None;self.history=[]

    def update(self,geometry,time_s):
        self.current=None
        if not laser_pose_quality(geometry,time_s,self.config['axis_docking']):return
        view=RayView(geometry,self.config)
        if not view.valid:return
        self.current=view
        self.history=[old for old in self.history if time_s-old.time<=5.]
        if not self.history or independent(view.pose,self.history[-1].pose):
            self.history.append(view)
        self.history=self.history[-30:]

    def prior(self):
        if self.current is None:return None
        return next((view for view in reversed(self.history) if view.time<self.current.time
            and independent(view.pose,self.current.pose)),None)

    def body_cells_free(self,grid,pose,cells,margin):
        prior=self.prior()
        if prior is None:return False
        a,b,c,d=grid.config['robot']['footprint_xy_m'];a-=margin;b-=margin;c+=margin;d+=margin
        cs,sn=np.cos(pose[2]),np.sin(pose[2]);rotation=np.array([[cs,-sn],[sn,cs]])
        body=np.array([[a,b],[c,b],[c,d],[a,d]])@rotation.T+pose[:2]
        for cell in cells:
            index=tuple(cell)
            if hasattr(grid,'rgb_height_occupied') and grid.rgb_height_occupied[index]>0.:return False
            if grid.near_risk_at[index]>0. or grid.live_guard_at[index]>0.:return False
            center=grid.xy(cell);lo=center-grid.resolution*.5;hi=center+grid.resolution*.5
            polygon=body
            for normal,offset in (([1.,0.],lo[0]),([-1.,0.],-hi[0]),([0.,1.],lo[1]),([0.,-1.],-hi[1])):
                polygon=clip_polygon(polygon,np.array(normal),offset)
            if not self.current.polygon_free(polygon) or not prior.polygon_free(polygon):return False
        return True
