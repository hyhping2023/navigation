"""Joint sparse RGB-D and dense point-to-plane SE(2) registration."""
import math
import numpy as np
from scipy.spatial import cKDTree


def fit_joint_rgbd(source_features,target_features,source_cloud,target_cloud,target_normals,seed,depth_weight=.25):
    if min(len(source_features),len(target_features))<40 or min(len(source_cloud),len(target_cloud))<80:return None
    rotation,translation,_,_=seed
    yaw=math.atan2(rotation[1,0],rotation[0,0]);translation=np.asarray(translation).copy()
    seed_yaw=yaw;seed_translation=translation.copy();tree=cKDTree(target_cloud)
    initial=source_features.copy();initial[:,:2]=source_features[:,:2]@rotation.T+translation
    selected=np.linalg.norm(initial-target_features,axis=1)<.035
    if selected.sum()<40:return None
    features=source_features[selected];targets=target_features[selected]
    for _ in range(12):
        c,s=math.cos(yaw),math.sin(yaw);rotation=np.array([[c,-s],[s,c]])
        rotated=source_cloud.copy();rotated[:,:2]=source_cloud[:,:2]@rotation.T
        predicted=rotated.copy();predicted[:,:2]+=translation
        distance,index=tree.query(predicted,workers=1);normal=target_normals[index]
        residual=((predicted-target_cloud[index])*normal).sum(axis=1)
        good=(distance<.10)&(abs(residual)<.03)
        if good.sum()<80:return None
        jd=np.column_stack((normal[:,0],normal[:,1],-normal[:,0]*rotated[:,1]+normal[:,1]*rotated[:,0]))[good]
        rd=residual[good]
        rotated_features=features[:,:2]@rotation.T
        rf=(rotated_features+translation-targets[:,:2]).ravel()
        jf=np.zeros((len(features),2,3));jf[:,0,0]=1.;jf[:,1,1]=1.
        jf[:,0,2]=-rotated_features[:,1];jf[:,1,2]=rotated_features[:,0];jf=jf.reshape(-1,3)
        wd=depth_weight*np.minimum(1.,.01/np.maximum(abs(rd),1e-9))/len(rd)
        wf=np.repeat(np.minimum(1.,.01/np.maximum(np.linalg.norm(rf.reshape(-1,2),axis=1),1e-9)),2)/len(features)
        h=(jf.T*wf)@jf+(jd.T*wd)@jd
        if np.linalg.eigvalsh(h)[0]<.002:return None
        update=-np.linalg.solve(h,jf.T@(wf*rf)+jd.T@(wd*rd))
        translation+=update[:2]*min(1.,.02/max(np.linalg.norm(update[:2]),1e-9));yaw+=float(np.clip(update[2],-.04,.04))
        if np.linalg.norm(update)<1e-6:break
    if np.linalg.norm(translation-seed_translation)>.015 or abs(yaw-seed_yaw)>.02:return None
    c,s=math.cos(yaw),math.sin(yaw);rotation=np.array([[c,-s],[s,c]])
    error=np.linalg.norm(features[:,:2]@rotation.T+translation-targets[:,:2],axis=1)
    if np.median(error)>.018 or np.median(abs(rd))>.015:return None
    return rotation,translation,int(len(features)),float(np.median(error))
