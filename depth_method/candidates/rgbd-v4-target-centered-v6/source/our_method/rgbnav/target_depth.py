"""SAM-gated metric target depth; never a navigation occupancy input."""
import time
import hashlib

import numpy as np
from scipy.ndimage import binary_erosion

from .geometry import camera_intrinsics


def support_center_from_target(object_xy,normal,offset,depth,config):
    """A plane behind the observed object supplies orientation, not its range."""
    point=np.asarray(object_xy,float);normal=np.asarray(normal,float)
    projected=point+(float(offset)-normal@point)*normal
    signed=float((point-projected)@normal)
    settings=config.get('target_depth',{})
    threshold=max(settings.get('background_plane_tolerance_m',0.),depth['uncertainty_m'] if depth is not None else 0.)
    guarded=bool(settings.get('guard_background_support') and depth is not None and signed>threshold)
    info=dict(depth_guard_active=guarded,depth_guard_offset_m=max(0.,signed),
        plane_projected_center_xy=projected.copy())
    if guarded:
        info['minimum_target_standoff_m']=min(config['axis_docking']['standoffs_m'])+depth['uncertainty_m']
    return (point.copy() if guarded else projected),info


def refine_target_tangent(point,normal,bearing_xy,proof,uncertainty,maximum_condition=200.):
    """Independent bearings refine lateral position; preserve depth's normal coordinate."""
    point=np.asarray(point,float);normal=np.asarray(normal,float)
    if (bearing_xy is None or proof is None or proof['baseline_m']<.25
            or proof['condition']>maximum_condition or proof['residual_median_m']>.03):return point.copy(),False
    delta=np.asarray(bearing_xy)-point
    if np.linalg.norm(delta)>max(.3,2.*uncertainty):return point.copy(),False
    tangent=np.array([-normal[1],normal[0]])
    return point+(delta@tangent)*tangent,True


def masked_depth_estimate(depth, mask, config):
    settings=config['target_depth'];mask=np.asarray(mask,bool)
    if depth.shape!=mask.shape:raise ValueError('Target depth and SAM mask must have identical calibrated resolution')
    inner=binary_erosion(mask,iterations=settings['erosion_pixels']) if settings['erosion_pixels'] else mask
    if inner.sum()<settings['minimum_pixels']:inner=mask
    valid=inner&np.isfinite(depth)&(depth>=settings['minimum_depth_m'])&(depth<=settings['maximum_depth_m'])
    fraction=float(valid.sum()/max(1,inner.sum()))
    if valid.sum()<settings['minimum_pixels'] or fraction<settings['minimum_valid_fraction']:
        return dict(accepted=False,reason='insufficient_valid_target_pixels',valid_fraction=fraction),None
    values=depth[valid];median=float(np.median(values));mad=float(np.median(abs(values-median)))
    if mad>max(settings['maximum_mad_m'],settings['maximum_relative_mad']*median):
        return dict(accepted=False,reason='target_depth_disagreement',median_z_m=median,mad_m=mad),None
    keep=valid&(abs(depth-median)<=max(.08,3.*1.4826*mad))
    v,u=np.nonzero(keep);z=float(np.median(depth[keep]));K=camera_intrinsics(config['camera'])
    center=np.array([float(np.median(u)),float(np.median(v))])
    xyz=np.r_[(center-K[:2,2])/np.diag(K)[:2]*z,z]
    sigma=max(settings['minimum_uncertainty_m'],1.4826*mad,settings['relative_uncertainty']*z)
    packet=dict(accepted=True,source='SAM_mask_MoGe2_metric_Z',camera_xyz=xyz.tolist(),
        center_uv=center.tolist(),median_z_m=z,mad_m=mad,uncertainty_m=sigma,
        valid_fraction=fraction,samples=int(keep.sum()),
        depth_quantiles_m=np.quantile(values,[.1,.5,.9]).tolist(),
        occupancy_input=False,localization_input=False)
    return packet,np.where(keep,depth,np.nan).astype(np.float32)


class TargetDepthPerception:
    """One inference on the original RGB only after a positive class mask.

    Visual-prompt tracks cannot request depth or create a metric landmark.
    BackgroundPerception retains the capture geometry for these detections.
    """
    def __init__(self,config,perception,depth):
        self.config,self.perception,self.depth=config,perception,depth
        self.receipt=dict(getattr(perception,'receipt',{}),target_depth=dict(
            trigger='accepted_current_SAM_class_mask',scope='target_localization_only',
            full_scene_depth_used_for_navigation=False,model=getattr(depth,'receipt',{})))
        self.depth_calls=0;self.last_call=None

    def reset_episode(self):
        self.depth_calls=0;self.last_call=None

    def _attach(self,rgb,detections):
        candidates=[d for d in detections if not d.get('tracking_only')
            and d['score']>=self.config['perception']['threshold']
            and np.count_nonzero(d['mask'])>=self.config['perception']['min_mask_pixels']]
        if not candidates:return detections
        started=time.perf_counter();depth=self.depth.predict(rgb);wall=time.perf_counter()-started
        self.depth_calls+=1;self.last_call=dict(depth_call=self.depth_calls,wall_s=wall,
            positive_class_masks=len(candidates),rgb_shape=list(rgb.shape),
            source_rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest())
        for detection in candidates:
            packet,selected=masked_depth_estimate(depth,detection['mask'],self.config)
            detection['target_depth']=dict(packet,**self.last_call,sam_score=float(detection['score']),
                class_mask_sha256=hashlib.sha256(np.asarray(detection['mask'],bool).tobytes()).hexdigest())
            if selected is not None:detection['target_depth_m']=selected
        return detections

    def detect(self,rgb,category):
        return self._attach(rgb,self.perception.detect(rgb,category))

    def detect_tracked(self,rgb,category,hint):
        return self._attach(rgb,self.perception.detect_tracked(rgb,category,hint))
