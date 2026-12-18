"""Validate a measured docking edge without claiming the appliance's depth."""
import numpy as np


def support_consistency(samples,center,normal,time_s):
    center=np.asarray(center);normal=np.asarray(normal);tangent=np.array([-normal[1],normal[0]])
    unique={sample['source_time_s']:sample for sample in samples
        if 0.<=time_s-sample['source_time_s']<=20.
        and np.asarray(sample['normal_xy'])@normal>.985
        and abs((np.asarray(sample['center_xy'])-center)@normal)<=.05}
    values=list(unique.values())
    if len(values)<3:return dict(passed=False,unique_classified_sources=len(values))
    points=np.asarray([s['center_xy'] for s in values]);cameras=np.asarray([s['camera_xy'] for s in values])
    baseline=float(np.ptp(cameras@tangent));spread=float(np.linalg.norm(points[:,None]-points[None,:],axis=2).max())
    return dict(passed=baseline>=.15 and spread<=.08,unique_classified_sources=len(values),
        camera_tangential_baseline_m=baseline,measured_edge_center_spread_m=spread,
        scope='Stable RGB center-ray intersection with the observed C1 support; not appliance body depth')
