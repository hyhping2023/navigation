"""Causal local laser scan matching initialized by RGB odometry; no oracle pose."""
from collections import deque
import math
import numpy as np
from scipy.spatial import cKDTree
from .geometry import RGBMetricPnP,base_from_camera
from .lidar_contracts import LidarGeometry,base_points


def transform_xy(points,pose):
    c,s=np.cos(pose[2]),np.sin(pose[2])
    return points@np.array([[c,s],[-s,c]])+pose[:2]


def match_scan(points,reference,prediction):
    """Robust point-to-plane SE2 alignment with degeneracy/correction gates."""
    if len(points)<60 or len(reference)<60:return prediction,dict(accepted=False,reason='insufficient_scan_support')
    tree=cKDTree(reference)
    _,indices=tree.query(reference,k=7)
    neighbors=reference[indices];centered=neighbors-neighbors.mean(1,keepdims=True)
    covariance=np.einsum('nki,nkj->nij',centered,centered)/7
    values,vectors=np.linalg.eigh(covariance);normals=vectors[:,:,0]
    linear=values[:,0]<np.maximum(values[:,1],1e-8)*.25
    pose=np.asarray(prediction,float).copy();condition=1e12
    for iteration in range(12):
        world=transform_xy(points,pose);distance,index=tree.query(world)
        valid=(distance<.20)&linear[index]
        if valid.sum()<60:return prediction,dict(accepted=False,reason='insufficient_correspondences')
        p=world[valid];q=reference[index[valid]];n=normals[index[valid]]
        residual=np.sum((p-q)*n,axis=1)
        keep=np.abs(residual)<max(.025,float(np.percentile(abs(residual),85)))
        p,q,n,residual=p[keep],q[keep],n[keep],residual[keep]
        rotated=p-pose[:2]
        matrix=np.column_stack([n,n[:,0]*-rotated[:,1]+n[:,1]*rotated[:,0]])
        weight=np.minimum(1.,.025/np.maximum(abs(residual),1e-8))
        hessian=matrix.T@(weight[:,None]*matrix)
        eigen=np.linalg.eigvalsh(hessian);condition=float(eigen[-1]/max(eigen[0],1e-8))
        if condition>1e5:return prediction,dict(accepted=False,reason='degenerate_geometry',condition=condition)
        delta=np.linalg.solve(hessian+np.eye(3)*.001,-matrix.T@(weight*residual))
        delta[:2]=np.clip(delta[:2],-.05,.05);delta[2]=np.clip(delta[2],-.04,.04)
        pose+=delta;pose[2]=math.atan2(math.sin(pose[2]),math.cos(pose[2]))
        if np.linalg.norm(delta)<1e-5:break
    world=transform_xy(points,pose);distance,index=tree.query(world)
    valid=(distance<.10)&linear[index]
    residual=np.sum((world[valid]-reference[index[valid]])*normals[index[valid]],axis=1)
    rmse=float(np.sqrt(np.mean(residual**2))) if len(residual) else 1.
    correction=pose-prediction;correction[2]=math.atan2(math.sin(correction[2]),math.cos(correction[2]))
    accepted=bool(valid.sum()>=60 and valid.mean()>=.45 and rmse<.04 and np.linalg.norm(correction[:2])<=.12 and abs(correction[2])<=.12)
    return (pose if accepted else prediction),dict(accepted=accepted,reason='scan_to_local_map' if accepted else 'residual_or_correction_gate',
        inliers=int(valid.sum()),rmse_m=rmse,condition=condition,correction_xy_m=float(np.linalg.norm(correction[:2])),correction_yaw_rad=float(correction[2]))


class RGBLaserGeometry:
    def __init__(self,config,depth_model):
        self.config,self.depth_model=config,depth_model
        self.rgb=RGBMetricPnP(config,depth_model);self.extrinsic=base_from_camera(config['camera']);self.reset()

    def reset(self):
        self.rgb.reset();self.pose=np.eye(4);self.previous_rgb=np.eye(4)
        self.keyframes=deque(maxlen=15);self.last_key=None

    def step(self,observation):
        rgb=self.rgb.step(observation)
        predicted=self.pose@np.linalg.inv(self.previous_rgb)@rgb.map_from_base
        self.previous_rgb=rgb.map_from_base.copy()
        initial=np.r_[predicted[:2,3],math.atan2(predicted[1,0],predicted[0,0])]
        points,self_returns=base_points(observation.lidar_points,self.config)
        fresh=observation.time_s-observation.lidar_time_s<=.15
        if self.keyframes:
            reference=np.vstack(self.keyframes)
            _,index=np.unique(np.floor(reference/.035).astype(int),axis=0,return_index=True)
            result,info=match_scan(points[:,:2],reference[index],initial)
        else:result,info=initial,dict(accepted=False,reason='initial_local_frame')
        tracked=bool(fresh and len(points)>=60 and (rgb.tracked or info['accepted']))
        if tracked:
            c,s=np.cos(result[2]),np.sin(result[2]);self.pose=np.eye(4)
            self.pose[:2,:2]=[[c,-s],[s,c]];self.pose[:2,3]=result[:2]
            if self.last_key is None or np.linalg.norm(result[:2]-self.last_key[:2])>.12 or abs(math.atan2(math.sin(result[2]-self.last_key[2]),math.cos(result[2]-self.last_key[2])))>.12:
                if self.last_key is None or info['accepted']:
                    self.keyframes.append(transform_xy(points[:,:2],result));self.last_key=result.copy()
        info.update(self_returns_masked=self_returns,usable_points=len(points),pose_source='RGB-predicted delta + local laser scan matching',
            source_time_s=float(observation.lidar_time_s),oracle_pose_used=False)
        return LidarGeometry(rgb.depth_m,self.pose@self.extrinsic,self.pose.copy(),tracked,
            info.get('inliers',rgb.inliers),'rgb_lidar_icp',observation.lidar_points,observation.lidar_time_s,info)
