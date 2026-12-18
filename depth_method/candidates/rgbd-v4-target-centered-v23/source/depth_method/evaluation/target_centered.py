"""Independent v4 endpoint evaluation. Simulator geometry never enters policy."""
import math
import numpy as np
from rgbdnav.contracts import base_from_optical,transform


def rectangle(lo,hi):
    return np.array([[lo[0],lo[1]],[hi[0],lo[1]],[hi[0],hi[1]],[lo[0],hi[1]]],float)


def polygon_distance(a,b):
    # Separating-axis test first; distance is zero for overlap or contact.
    separated=False
    for poly in (a,b):
        for e in np.roll(poly,-1,axis=0)-poly:
            axis=np.array([-e[1],e[0]]);x=a@axis;y=b@axis
            if x.max()<y.min() or y.max()<x.min():separated=True
    if not separated:return 0.
    best=math.inf
    for points,edges in ((a,b),(b,a)):
        for p in points:
            for u,v in zip(edges,np.roll(edges,-1,axis=0)):
                d=v-u;t=np.clip((p-u)@d/max(d@d,1e-15),0.,1.)
                best=min(best,float(np.linalg.norm(p-(u+t*d))))
    return best


def score(pose,category,target_bounds,workarea_bounds,config,outcome,contacts):
    p=config['development']['stage2_navigation']['v4'];pose=np.asarray(pose,float)
    target=np.asarray(target_bounds,float).mean(axis=0)
    c,s=math.cos(pose[2]),math.sin(pose[2]);rot=np.array([[c,-s],[s,c]])
    base=target.copy();base[:2]=(base[:2]-pose[:2])@rot
    camera=dict(config['camera'],pitch_down_deg=config['development']['rgb']['pitch_down_deg'])
    rgb=transform(base[None,:],np.linalg.inv(base_from_optical(camera)))[0]
    settings=config['development']['rgb'];w,h=settings['width'],settings['height']
    fx=w/(2*math.tan(math.radians(settings['hfov_deg']/2)))
    fy=h/(2*math.tan(math.radians(settings['vfov_deg']/2)))
    x=fx*rgb[0]/rgb[2]+w/2 if rgb[2]>0 else None
    y=fy*rgb[1]/rgb[2]+h/2 if rgb[2]>0 else None
    visible=bool(x is not None and 0<=x<w and 0<=y<h)
    error=None if x is None else float(x/w-.5)
    bodies=[]
    for box in config['robot']['collision_boxes_base']:
        center=np.asarray(box['center']);half=np.asarray(box['size'])/2
        bodies.append(rectangle(center-half,center+half)@rot.T+pose[:2])
    distance=min(polygon_distance(body,rectangle(*bounds)) for body in bodies for bounds in workarea_bounds)
    centered=bool(visible and abs(error)<=p['horizontal_center_tolerance'])
    near=p['minimum_gap_m']<=distance<=p['maximum_gap_m']
    success=bool(outcome=='arrived_rgbd_confirmed' and not contacts and centered and near)
    return dict(scoring_protocol='projected_3d_asset_bounds_audit_v1' if p.get('target_center_definition') else p['arrival_protocol'],audit_only=bool(p.get('target_center_definition')),category=category,success=success,
        independent_target_center_x_normalized=None if x is None else float(x/w),
        independent_center_error_normalized=error,target_visible=visible,centered=centered,
        physical_body_to_workarea_gap_m=float(distance),near=bool(near),
        surface_normal_tolerance_applied=False,lateral_tolerance_applied=False,
        GT_policy_input=False,evaluation_only=True,
        geometry_gap_scope='physical_robot_rectangles_to_target_workarea_XY_bounds')
