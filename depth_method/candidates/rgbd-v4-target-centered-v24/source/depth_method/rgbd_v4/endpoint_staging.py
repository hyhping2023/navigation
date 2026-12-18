"""Solve lateral staging from the actual calibrated final camera pose."""
import math
import numpy as np

def optical_point(target,xy,yaw,rgb_from_base):
    d=np.asarray(target)[:2]-xy;c,s=math.cos(yaw),math.sin(yaw)
    p=np.array([c*d[0]+s*d[1],-s*d[0]+c*d[1],target[2]])
    return rgb_from_base[:3,:3]@p+rgb_from_base[:3,3]

def centered_lateral(target,xy,yaw,tangent,rgb_from_base):
    p=optical_point(target,xy,yaw,rgb_from_base)
    c,s=math.cos(yaw),math.sin(yaw);x,y=tangent
    direction=np.array([-c*x-s*y,s*x-c*y,0.])
    slope=float(rgb_from_base[0,:3]@direction)
    if abs(slope)<1e-8:raise ValueError('Camera cannot resolve lateral staging')
    return -float(p[0])/slope
