"""Research only: project a measured 3D basin-wall normal into the ground plane.

Uses the existing front-fitter seed/trial count and residual setting. A direction
guides a parking pose; it never provides free space or a collision certificate.
"""
import math
import numpy as np


def fit_basin_orientation(points, residual_tolerance_m, minimum_points, observer=(0.,0.)):
    points=np.asarray(points,float)
    if points.ndim!=2 or points.shape[1]!=3:return None
    points=points[np.isfinite(points).all(axis=1)]
    if len(points)<minimum_points:return None
    observer=np.asarray(observer,float)[:2]
    rng=np.random.default_rng(19);models=[]
    for ids in rng.integers(0,len(points),size=(120,3)):
        a,b,c=points[ids];normal=np.cross(b-a,c-a);length=np.linalg.norm(normal)
        if length<=1e-8:continue
        normal/=length
        selected=np.abs((points-a)@normal)<=residual_tolerance_m
        if int(selected.sum())<minimum_points:continue
        support=points[selected];center=support.mean(0)
        _,_,axes=np.linalg.svd(support-center,full_matrices=False)
        normal=axes[-1];horizontal=float(np.linalg.norm(normal[:2]))
        if horizontal<=1e-8:continue
        if normal[:2]@(observer-center[:2])<0:normal=-normal
        residual=np.abs((support-center)@normal)
        models.append(dict(normal=normal,point=center,
            yaw=math.atan2(-normal[1],-normal[0]),points=len(support),
            residual_m=float(np.median(residual)),score=len(support)*horizontal,
            horizontal_normal_fraction=horizontal,free_space_authority=False))
    return max(models,key=lambda m:m['score']) if models else None
