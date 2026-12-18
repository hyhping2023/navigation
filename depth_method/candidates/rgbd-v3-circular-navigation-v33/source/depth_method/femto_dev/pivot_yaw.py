"""Measured RGB yaw for an explicitly constrained stationary base pivot.

The fixed camera orbits the base axis. Its epipolar geometry, including the
camera offset, supplies a scalar yaw constraint without estimating depth or
translation. This is not a general monocular odometry fallback.
"""
import math
import numpy as np
from scipy.optimize import least_squares


def rotation(yaw):
    c,s=math.cos(yaw),math.sin(yaw)
    return np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])


def fit_rgb_pivot_yaw(old,current,k,base_from_camera,*,yaw_limit,geometry,image_shape):
    old,current=np.asarray(old,float),np.asarray(current,float)
    minimum=geometry['min_inliers'];limit=geometry['max_reprojection_px']
    if (old.shape!=current.shape or old.ndim!=2 or old.shape[1]!=2 or
        len(old)<minimum or not np.isfinite(old).all() or not np.isfinite(current).all() or
        not np.isfinite(yaw_limit) or not 0<yaw_limit<math.pi/2):return None
    invk=np.linalg.inv(k);ext=np.asarray(base_from_camera);rbc=ext[:3,:3];offset=ext[:2,3]
    if np.linalg.norm(offset)<1e-6:return None
    p=np.column_stack((old,np.ones(len(old))));q=np.column_stack((current,np.ones(len(current))))
    azimuth=math.atan2(offset[1],offset[0]);basis=rotation(azimuth)
    a=p@invk.T@rbc.T@basis;b=q@invk.T@rbc.T@basis
    informative=(np.abs(a[:,2])>.02)&(np.abs(b[:,2])>.02)&(a[:,2]*b[:,2]>0)
    if informative.sum()<minimum:return None
    individual=2*np.arctan2(-(a[:,0]*b[:,2]-a[:,2]*b[:,0]),a[:,1]*b[:,2]+a[:,2]*b[:,1])
    individual=np.arctan2(np.sin(individual),np.cos(individual))
    candidates=individual[informative&(np.abs(individual)<=yaw_limit)]
    if len(candidates)<minimum:return None
    tangent=np.array([-offset[1],offset[0],0.])/np.linalg.norm(offset)

    def residual(yaw):
        t=rotation(yaw/2)@tangent
        cross=np.array([[0.,-t[2],t[1]],[t[2],0.,-t[0]],[-t[1],t[0],0.]])
        fundamental=invk.T@rbc.T@cross@rotation(yaw)@rbc@invk
        left=q@fundamental.T;right=p@fundamental
        denominator=np.sqrt((left[:,:2]**2).sum(1)+(right[:,:2]**2).sum(1))
        return (p*left).sum(1)/np.maximum(denominator,1e-12)

    grid=np.unique(np.r_[np.linspace(-yaw_limit,yaw_limit,max(3,int(np.ceil(2*yaw_limit/.02))+1)),np.median(candidates)])
    def cost(yaw):return float(np.mean(np.minimum(abs(residual(yaw)),limit)**2))
    starts=[]
    for angle in sorted(grid,key=cost):
        if all(abs(angle-s)>.02 for s in starts):starts.append(float(angle))
        if len(starts)==3:break
    solutions=[]
    for start in starts:
        result=least_squares(lambda x:residual(x[0])[informative],[start],bounds=(-yaw_limit,yaw_limit),
            loss='huber',f_scale=1.,max_nfev=30)
        yaw=float(result.x[0]);errors=abs(residual(yaw));selected=informative&(errors<limit)
        if selected.sum()<minimum or selected.mean()<geometry['min_inlier_ratio']:continue
        spreads=[np.prod(np.ptp(pixels[selected],axis=0))/np.prod(image_shape[:2]) for pixels in (old,current)]
        if min(spreads)<geometry['min_feature_spread_fraction']:continue
        derivative=(residual(yaw+1e-5)-residual(yaw-1e-5))/(2e-5)
        information=float((derivative[selected]**2).sum())
        if information<(limit/geometry['rotation_slack_rad'])**2:continue
        solutions.append(dict(yaw=yaw,inliers=int(selected.sum()),fraction=float(selected.mean()),
            median_epipolar_px=float(np.median(errors[selected])),information=information,
            cost=cost(yaw),spread_fraction=float(min(spreads))))
    if not solutions:return None
    solutions.sort(key=lambda item:item['cost']);best=solutions[0]
    if any(abs(item['yaw']-best['yaw'])>.02 and item['cost']<=best['cost']*1.05+1e-6 for item in solutions[1:]):return None
    return best['yaw'],best['inliers'],dict(best,model='fixed_camera_offset_stationary_base_pivot',
        camera_offset_xy_m=offset.tolist(),matched_bearings=len(old),metric_depth_inferred=False,
        translation_estimated=False,calibrated_uncertainty=False)
