"""Causal RGB motion stereo using estimated C1/RGB metric camera poses.

No sensor depth, simulator poses, CAD or reference endpoints enter these
functions. This prototype estimates the visible facade at its actual height,
rather than assuming it is coplanar with a single-height laser return.
"""
import cv2
import numpy as np


def triangulated_front_points(rgb_a,rgb_b,camera_a,camera_b,K,source_mask):
    baseline=float(np.linalg.norm(camera_b[:3,3]-camera_a[:3,3]))
    stats=dict(baseline_m=baseline)
    if baseline<.10:return np.empty((0,3)),dict(stats,reason='insufficient_metric_baseline')
    rows,cols=np.nonzero(source_mask)
    if not len(rows):return np.empty((0,3)),dict(stats,reason='missing_target_mask')
    left,right=int(cols.min()),int(cols.max());top,bottom=int(rows.min()),int(rows.max())
    width=right-left
    roi=np.zeros(source_mask.shape,np.uint8)
    roi[int(top+(bottom-top)*.45):,max(0,left-int(width*.2)):min(roi.shape[1],right+int(width*.2)+1)]=255
    a=cv2.cvtColor(rgb_a,cv2.COLOR_RGB2GRAY);b=cv2.cvtColor(rgb_b,cv2.COLOR_RGB2GRAY)
    initial=cv2.goodFeaturesToTrack(a,maxCorners=2000,qualityLevel=.003,minDistance=3,mask=roi,blockSize=5)
    if initial is None:return np.empty((0,3)),dict(stats,reason='no_front_features')
    following,valid,error=cv2.calcOpticalFlowPyrLK(a,b,initial,None,winSize=(31,31),maxLevel=4)
    returned,back_valid,back_error=cv2.calcOpticalFlowPyrLK(b,a,following,None,winSize=(31,31),maxLevel=4)
    initial=initial.reshape(-1,2);following=following.reshape(-1,2);returned=returned.reshape(-1,2)
    keep=valid.ravel().astype(bool)&back_valid.ravel().astype(bool)
    keep&=(np.linalg.norm(returned-initial,axis=1)<=1.)&(error.ravel()<25.)
    keep&=np.isfinite(following).all(1)&(following[:,0]>=0)&(following[:,0]<b.shape[1])&(following[:,1]>=0)&(following[:,1]<b.shape[0])
    aa=initial[keep];bb=following[keep]
    stats.update(source_features=len(initial),bidirectional_matches=len(aa))
    if len(aa)<12:return np.empty((0,3)),dict(stats,reason='insufficient_front_matches')
    return triangulate_matches(aa,bb,camera_a,camera_b,K,stats)


def triangulate_matches(aa,bb,camera_a,camera_b,K,stats=None):
    stats=dict(stats or {})
    if np.linalg.norm(camera_a[:3,3]-camera_b[:3,3])<.10:
        return np.empty((0,3)),dict(stats,reason='insufficient_metric_baseline')
    if len(aa)<12:return np.empty((0,3)),dict(stats,reason='insufficient_front_matches')
    projection_a=K@np.linalg.inv(camera_a)[:3];projection_b=K@np.linalg.inv(camera_b)[:3]
    homogeneous=cv2.triangulatePoints(projection_a,projection_b,aa.T.astype(float),bb.T.astype(float)).T
    world=homogeneous[:,:3]/homogeneous[:,3,None]
    optical_a=(world-camera_a[:3,3])@camera_a[:3,:3]
    optical_b=(world-camera_b[:3,3])@camera_b[:3,:3]
    projected_a=optical_a@K.T;projected_b=optical_b@K.T
    projected_a=projected_a[:,:2]/projected_a[:,2,None];projected_b=projected_b[:,:2]/projected_b[:,2,None]
    error_a=np.linalg.norm(projected_a-aa,axis=1);error_b=np.linalg.norm(projected_b-bb,axis=1)
    ray_a=world-camera_a[:3,3];ray_b=world-camera_b[:3,3]
    cosine=np.sum(ray_a*ray_b,axis=1)/np.maximum(np.linalg.norm(ray_a,axis=1)*np.linalg.norm(ray_b,axis=1),1e-9)
    angle=np.arccos(np.clip(cosine,-1.,1.))
    good=np.isfinite(world).all(1)&(optical_a[:,2]>.4)&(optical_a[:,2]<4.)&(optical_b[:,2]>.4)&(optical_b[:,2]<4.)
    good&=(error_a<1.5)&(error_b<1.5)&(angle>np.deg2rad(1.5))
    stats.update(triangulated_points=int(good.sum()),reason='measured_metric_motion_stereo',
        median_reprojection_px=float(np.median(np.maximum(error_a[good],error_b[good]))) if good.any() else None)
    return world[good],stats


def fit_vertical_front(points,seed,*,height_max=.8):
    points=np.asarray(points,float)
    if not len(points):return None
    expected=np.asarray(seed['normal_xy']);center=np.asarray(seed['center_xy'])
    selected=(points[:,2]>=.045)&(points[:,2]<=height_max)&(abs((points[:,:2]-center)@expected)<.6)
    points=points[selected]
    if len(points)<12:return None
    random=np.random.default_rng(23);best=np.zeros(len(points),bool)
    for _ in range(600):
        aa,bb=points[random.choice(len(points),2,replace=False),:2];delta=bb-aa
        length=np.linalg.norm(delta)
        if length<.15:continue
        normal=np.array([-delta[1],delta[0]])/length
        if normal@expected<0.:normal=-normal
        if normal@expected<np.cos(.25):continue
        inlier=abs((points[:,:2]-aa)@normal)<.02
        if inlier.sum()>best.sum():best=inlier
    if best.sum()<12:return None
    support=points[best];xy=support[:,:2];mean=xy.mean(0)
    _,vectors=np.linalg.eigh((xy-mean).T@(xy-mean)/len(xy));normal=vectors[:,0]
    if normal@expected<0.:normal=-normal
    offset=float(np.median(xy@normal));tangent=np.array([-normal[1],normal[0]])
    width=float(np.ptp(xy@tangent));height=float(np.ptp(support[:,2]));rmse=float(np.sqrt(np.mean((xy@normal-offset)**2)))
    if width<.18 or height<.12 or rmse>.02 or normal@expected<np.cos(.25):return None
    return dict(normal_xy=normal.tolist(),offset_m=offset,points=len(support),
        width_m=width,height_m=height,plane_rmse_m=rmse,
        original_seed_to_plane_m=float(offset-normal@center),
        source='RGB_triangulation_with_estimated_metric_camera_poses')
