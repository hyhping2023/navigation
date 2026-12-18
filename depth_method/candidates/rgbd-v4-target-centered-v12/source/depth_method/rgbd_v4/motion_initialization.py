"""Raw measured motion initializes ICP; the original geometry still decides."""
import math
import numpy as np
from femto_dev.three_stage import fit_depth_se2_clouds
from rgbd_v2.depth_samples import sparse_surface_samples
from rgbdnav.planning import wrap


def measured_pair(slam,source_depth,target_depth,start,end):
    measured=slam.fusion.delta(start,end)
    diagnostic=dict(status='sensor_interval_unavailable',reference_time_s=start,
        observation_time_s=end,pose_from_commands=False,geometry_required=True,
        thresholds_relaxed=False,attempts=[])
    if measured is None:return None,diagnostic
    diagnostic['raw_measurement']=dict(slam.fusion.last)
    angle=-float(measured[2]);c,s=math.cos(angle),math.sin(angle)
    rotation=np.array([[c,-s],[s,c]])
    seed=np.r_[-rotation@measured[:2],angle]
    inverse=np.r_[-rotation.T@seed[:2],-angle]
    joint=slam.settings['joint_depth'];qualified=[]
    p=slam.fusion.p
    for stride in (6,4,3,2,1):
        source,sn=sparse_surface_samples(source_depth,slam.camera,slam.extrinsic,stride)
        target,tn=sparse_surface_samples(target_depth,slam.camera,slam.extrinsic,stride)
        fitted=fit_depth_se2_clouds(source,target,tn,initial=seed)
        reverse=fit_depth_se2_clouds(target,source,sn,initial=inverse) if fitted is not None else None
        check=dict(stride=stride,source_points=len(source),target_points=len(target),
            forward_accepted=fitted is not None,reverse_accepted=reverse is not None,accepted=False)
        diagnostic['attempts'].append(check)
        if fitted is None or reverse is None:continue
        cycle=float(np.linalg.norm(reverse[0]@fitted[1]+reverse[1]))
        r=reverse[0]@fitted[0];yaw=abs(math.atan2(r[1,0],r[0,0]))
        delta=np.r_[-fitted[0].T@fitted[1],-math.atan2(fitted[0][1,0],fitted[0][0,0])]
        translation_error=float(np.linalg.norm(delta[:2]-measured[:2]))
        yaw_error=abs(wrap(delta[2]-measured[2]))
        check.update(cycle_translation_m=cycle,cycle_yaw_rad=yaw,
            residual_m=max(fitted[3],reverse[3]),
            translation_innovation_m=translation_error,yaw_innovation_rad=yaw_error)
        accepted=(check['residual_m']<=joint.get('maximum_dense_residual_m',.006) and
            cycle<=joint.get('maximum_cycle_translation_m',.006) and yaw<=.008 and
            translation_error<=p['sensor_translation_gate_m']+3*p['wheel_distance_noise_m'] and
            yaw_error<=p['sensor_yaw_gate_rad']+.01)
        check['accepted']=bool(accepted)
        if not accepted:continue
        for other_stride,other in qualified:
            translation=float(np.linalg.norm(fitted[1]-other[1]));r=fitted[0]@other[0].T
            angle=abs(math.atan2(r[1,0],r[0,0]))
            if translation<=joint.get('maximum_sparse_dense_translation_m',.015) and angle<=.02:
                diagnostic.update(status='raw_sensor_seeded_multiscale_depth_consensus',
                    consensus_strides=[other_stride,stride],consensus_translation_m=translation,
                    consensus_yaw_rad=angle,rank_and_residual_thresholds_unchanged=True)
                return fitted,diagnostic
        qualified.append((stride,fitted))
    diagnostic.update(status='no_sensor_seeded_depth_consensus',qualified_strides=[s for s,_ in qualified])
    return None,diagnostic
