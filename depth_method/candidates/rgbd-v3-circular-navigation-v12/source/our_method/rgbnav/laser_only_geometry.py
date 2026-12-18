"""Depth-free C1 scan-to-local-map localization; no RGB, encoder or oracle."""
from collections import deque
import math
import numpy as np

from .geometry import base_from_camera
from .lidar_contracts import base_points,LidarGeometry
from .lidar_geometry import match_scan,transform_xy


class LaserOnlyGeometry:
    def __init__(self,config):
        self.config=config;self.depth_model=None;self.extrinsic=base_from_camera(config['camera']);self.reset()

    def reset(self):
        self.pose=np.eye(4);self.delta=np.eye(4);self.keyframes=deque(maxlen=15)
        self.last_key=None;self.last_time=None;self.last_dt=.1

    def step(self,observation):
        t=float(observation.time_s)
        if self.last_time is not None and t<=self.last_time:raise ValueError('Increasing scan timestamps required')
        dt=.1 if self.last_time is None else t-self.last_time;self.last_time=t
        points,self_returns=base_points(observation.lidar_points,self.config)
        if not 0.<=t-observation.lidar_time_s<=.15:raise ValueError('Fresh laser scan required')
        previous=self.pose.copy();ratio=min(2.,dt/max(self.last_dt,1e-6))
        extrapolated=self.delta.copy();angle=math.atan2(extrapolated[1,0],extrapolated[0,0])*ratio
        cs,sn=math.cos(angle),math.sin(angle);extrapolated[:2,:2]=[[cs,-sn],[sn,cs]]
        extrapolated[:2,3]*=ratio;predicted=self.pose@extrapolated
        initial=np.r_[predicted[:2,3],math.atan2(predicted[1,0],predicted[0,0])]
        if self.keyframes:
            reference=np.vstack(self.keyframes)
            _,index=np.unique(np.floor(reference/.035).astype(int),axis=0,return_index=True)
            result,info=match_scan(points[:,:2],reference[index],initial)
            tracked=bool(info['accepted'])
        else:
            result=np.zeros(3);tracked=len(points)>=120
            info=dict(accepted=False,reason='initial_scan_local_frame',inliers=len(points),rmse_m=0.,condition=1.)
        if tracked:
            cs,sn=np.cos(result[2]),np.sin(result[2]);self.pose=np.eye(4)
            self.pose[:2,:2]=[[cs,-sn],[sn,cs]];self.pose[:2,3]=result[:2]
            self.delta=np.linalg.inv(previous)@self.pose;self.last_dt=dt
            if self.last_key is None or np.linalg.norm(result[:2]-self.last_key[:2])>.12 or abs(math.atan2(
                    math.sin(result[2]-self.last_key[2]),math.cos(result[2]-self.last_key[2])))>.12:
                self.keyframes.append(transform_xy(points[:,:2],result));self.last_key=result.copy()
        else:self.delta=np.eye(4)
        info.update(self_returns_masked=self_returns,usable_points=len(points),
            pose_source='laser_only_scan_to_local_map',source_time_s=float(observation.lidar_time_s),
            oracle_pose_used=False,rgb_depth_used=False,rgb_used_for_pose=False)
        return LidarGeometry(map_from_base=self.pose.copy(),map_from_camera=self.pose@self.extrinsic,
            depth_m=np.full((self.config['camera']['height'],self.config['camera']['width']),np.nan,np.float32),
            tracked=tracked,inliers=info.get('inliers',0),source='laser_icp',
            lidar_points=observation.lidar_points,lidar_time_s=observation.lidar_time_s,lidar_diagnostics=info)
