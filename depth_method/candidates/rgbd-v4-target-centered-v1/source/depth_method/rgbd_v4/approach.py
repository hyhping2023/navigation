"""Current depth controls stop distance; semantic range cannot clear a path."""
import math
import numpy as np
from rgbdnav.contracts import base_from_optical, transform
from rgbd_v3.frontal_handover import straight_path
from rgbd_v3.trajectory import path_clear


def front_bounds(config):
    boxes=config['robot']['collision_boxes_base']
    front=max(b['center'][0]+b['size'][0]/2 for b in boxes)
    half_width=max(abs(b['center'][1])+b['size'][1]/2 for b in boxes)
    return float(front),float(half_width)


def measured_gap(frame,adapter,config,target_live):
    p=config['development']['stage2_navigation']['v4'];front,half_width=front_bounds(config)
    _,cloud,*_=adapter.project(frame)
    points=transform(cloud,base_from_optical(config['camera']))
    bounds=np.asarray(config['development']['stage2_navigation']['depth_v2']['full_height_map']['body_bounds_m'])
    good=np.isfinite(points).all(axis=1)&(points[:,2]>=bounds[0,2])&(points[:,2]<=bounds[1,2])
    good&=(points[:,0]>front)&(abs(points[:,1])<=half_width+p['range_corridor_extra_m'])
    points=points[good]
    if len(points)<p['obstacle_minimum_points']:
        return dict(valid=False,reason='no_current_forward_obstacle_range',points=len(points),source_time_s=frame.time_s)
    # Reject isolated depth speckle by occupied 2 cm voxels with >=3 returns.
    cells=np.floor(points/.02).astype(np.int64);_,inverse,counts=np.unique(cells,axis=0,return_inverse=True,return_counts=True)
    points=points[counts[inverse]>=3]
    if len(points)<p['obstacle_minimum_points']:
        return dict(valid=False,reason='too_few_supported_obstacle_points',source_time_s=frame.time_s)
    # The nearest supported obstacle limits physical approach. Confirm its
    # association to this target's work area before calling it target arrival.
    x=float(np.quantile(points[:,0],.02));near=points[points[:,0]<=x+.04]
    target=np.asarray(target_live.get('point_base',[math.inf]*3),float)
    association=float(np.min(np.linalg.norm(near[:,:2]-target[:2],axis=1)))
    return dict(valid=True,front_gap_m=x-front,front_x_m=front,points=len(points),
        associated_with_target=bool(association<=p['target_support_neighborhood_m']),
        target_support_distance_m=association if math.isfinite(association) else None,source_time_s=float(frame.time_s),
        reason='current_supported_depth_inside_actual_body_height_and_forward_width')


def arrival(live,gap,settings):
    identity=bool(live.get('valid') and live.get('horizontal_complete') and
                  live.get('source_age_s',math.inf)<=settings['local_source_age_s'])
    centered=identity and abs(live.get('center_error',math.inf))<=settings['horizontal_center_tolerance']
    near=bool(gap.get('valid') and gap.get('associated_with_target') and
              settings['minimum_gap_m']<=gap.get('front_gap_m',math.inf)<=settings['maximum_gap_m'])
    return dict(eligible=bool(identity and centered and near),identity_current=identity,
                centered=bool(centered),near=near,surface_normal_checked=False,exact_lateral_pose_checked=False)


def straight_entry(checker,pose,length,maximum,margin=.015):
    if not math.isfinite(length) or not 0<=length<=maximum:return None
    end=np.asarray(pose,float).copy();end[:2]+=length*np.array([math.cos(pose[2]),math.sin(pose[2])])
    if length<.02:return None
    poses=straight_path(pose,end)
    return poses if path_clear(checker,poses,margin) else None


class Confirmation:
    def __init__(self,settings):self.p=settings;self.reset()
    def reset(self):self.since=None;self.sources=set()
    def update(self,stamp,stopped,assessment,live):
        if not stopped or not assessment['eligible']:
            self.reset();return False
        if self.since is None:self.since=stamp
        self.sources.add(live['source_sequence'])
        return bool(stamp-self.since>=self.p['confirmation_s']-1e-9 and
                    len(self.sources)>=self.p['minimum_confirmation_sources'])
