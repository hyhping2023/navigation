"""Lazy dense, disjoint depth verification after original multiscale failure."""
import math
import numpy as np
from rgbd_v3.localization import MeasuredPivotSLAM as ParentSLAM
from rgbd_v2.depth_samples import sparse_surface_samples
from femto_dev.three_stage import fit_depth_se2_clouds


def partitions(points,normals):
    """Disjoint 3-D voxel checkerboards, rather than repeating one fit twice."""
    key=np.floor(np.asarray(points)/.015).astype(np.int64)
    side=(key[:,0]+key[:,1]+key[:,2])%2
    return [(points[side==i],normals[side==i]) for i in (0,1)]


def checked_fit(source,sn,target,tn,joint):
    f=fit_depth_se2_clouds(source,target,tn)
    r=fit_depth_se2_clouds(target,source,sn) if f is not None else None
    d=dict(source_points=len(source),target_points=len(target),accepted=False)
    if f is None or r is None:return None,d
    cycle=float(np.linalg.norm(r[0]@f[1]+r[1]));rot=r[0]@f[0]
    yaw=abs(float(math.atan2(rot[1,0],rot[0,0])))
    d.update(cycle_translation_m=cycle,cycle_yaw_rad=yaw,maximum_residual_m=max(f[3],r[3]))
    if (max(f[3],r[3])>joint.get('maximum_dense_residual_m',.006) or
            cycle>joint.get('maximum_cycle_translation_m',.006) or yaw>.008):return None,d
    d['accepted']=True
    return f,d


class MeasuredPivotSLAM(ParentSLAM):
    def depth_motion_fit(self,depth):
        fitted=super().depth_motion_fit(depth)
        if fitted is not None:return fitted
        parent=dict(self.depth_motion_diagnostic)
        if 1 not in parent.get('qualified_strides',[]):return None
        source,sn=sparse_surface_samples(self.depth_reference,self.camera,self.extrinsic,1)
        target,tn=sparse_surface_samples(depth,self.camera,self.extrinsic,1)
        fits=[];checks=[];joint=self.settings['joint_depth']
        for index,((s,ns),(t,nt)) in enumerate(zip(partitions(source,sn),partitions(target,tn))):
            fit,detail=checked_fit(s,ns,t,nt,joint);detail['partition']=index;checks.append(detail)
            if fit is not None:fits.append(fit)
        self.depth_motion_diagnostic=dict(parent,dense_disjoint_partitions=checks,
            dense_partition_measurement_accepted=False)
        if len(fits)!=2:return None
        delta=float(np.linalg.norm(fits[0][1]-fits[1][1]));r=fits[0][0]@fits[1][0].T
        yaw=abs(float(math.atan2(r[1,0],r[0,0])))
        if delta>joint.get('maximum_sparse_dense_translation_m',.015) or yaw>.02:return None
        # Refit the complete measured cloud and require it to agree with both
        # disjoint fits under the same original acceptance thresholds.
        full,detail=checked_fit(source,sn,target,tn,joint)
        if full is None:return None
        for f in fits:
            r=full[0]@f[0].T
            if (np.linalg.norm(full[1]-f[1])>joint.get('maximum_sparse_dense_translation_m',.015) or
                    abs(math.atan2(r[1,0],r[0,0]))>.02):return None
        self.depth_motion_diagnostic.update(status='v4_disjoint_dense_depth_consensus',
            dense_partition_measurement_accepted=True,consensus_translation_m=delta,consensus_yaw_rad=yaw,
            complete_measurement=detail,independent_partition_count=2,rank_and_residual_thresholds_unchanged=True)
        return full
