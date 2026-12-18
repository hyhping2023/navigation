"""Persistent instance region, separate from the latest camera measurement."""
import copy
import math
import numpy as np
from .target import TargetTrack,world_points,base_points
from rgbdnav.contracts import transform

def workarea_mask(mask,category):
    mask=np.asarray(mask,bool)
    if category!='board' or mask.ndim!=2 or not mask.any():return mask
    count=mask.sum(0);columns=count>=max(3,.60*count.max())
    indices=np.flatnonzero(columns)
    if not len(indices):return mask
    groups=np.split(indices,np.flatnonzero(np.diff(indices)>3)+1)
    group=max(groups,key=len)
    focused=mask.copy();focused[:,:group[0]]=False;focused[:,group[-1]+1:]=False
    return focused if focused.sum()>=.3*mask.sum() else mask

class RegionTrack(TargetTrack):
    def __init__(self,*args):
        super().__init__(*args)
        self.region=None;self.region_updates=0;self.identity_seen_s=None
        self.view_extent=None
        self.local_reference=None
        self.view_refresh_allowed_since_s=None;self.pending_view_measurement=None
        self.op=self.config['development']['stage2_navigation']['operable']

    def center(self):
        if self.region is None:return super().center()
        s=self.region;pose=self.odometry.source_pose(s['anchor'],s['pose'])
        return world_points(s['point'][None,:],pose)[0]

    def latest_center(self):
        return TargetTrack.center(self)

    def _accept_center_step(self,frame,pose,center,bounds,separation):
        if separation<=self.p['maximum_target_center_step_m']:
            self.pending_view_measurement=None
            return True
        since=self.view_refresh_allowed_since_s
        if not (self.op.get('stable_view_measurement_updates') and since is not None and
                frame.time_s>=since and bounds['horizontal_complete'] and
                separation<=self.p['instance_association_radius_m']):
            return super()._accept_center_step(frame,pose,center,bounds,separation)
        old=self.pending_view_measurement
        consistent=bool(old and frame.time_s-old['time_s']<=1.5 and
            np.linalg.norm(center[:2]-old['center'][:2])<=.04 and
            np.linalg.norm(np.asarray(pose)[:2]-old['pose'][:2])<=.01 and
            abs(math.remainder(pose[2]-old['pose'][2],2*math.pi))<=.01 and
            abs(bounds['center_x']-old['center_x'])<=.02)
        if consistent and frame.time_s-old['time_s']>=.2-1e-8:
            self.pending_view_measurement=None
            return True
        if not consistent:
            self.pending_view_measurement=dict(time_s=frame.time_s,center=np.array(center),
                pose=np.array(pose),center_x=bounds['center_x'])
        self.association_diagnostics=dict(sequence=frame.sequence,accepted=False,
            reason='same_instance_stopped_view_consensus_pending',distance_m=separation,
            persistent_region_relocked=False)
        return False

    def begin_local_reference(self,stamp):
        if self.fix is None or self.source is None or not self.fix['horizontal_complete']:
            raise ValueError('A measured complete horizontal centre is required before entry')
        self.local_reference=dict(started_s=float(stamp),source_time_s=self.fix['time_s'],sequence=self.fix['sequence'])

    def end_local_reference(self):
        self.local_reference=None

    def update_native(self,frame,pose,detections,**kwargs):
        if self.local_reference is not None:
            self.association_diagnostics=dict(sequence=frame.sequence,accepted=False,
                reason='committed_local_target_reference_preserved',reference=self.local_reference.copy())
            return False
        previous=self.center()
        detections=[dict(d,mask=workarea_mask(d.get('mask'),self.category)) for d in detections]
        accepted=super().update_native(frame,pose,detections,**kwargs)
        if not accepted:
            if self.association_diagnostics.get('reason')=='horizontal_crop_preserves_identity_center':
                self.identity_seen_s=frame.time_s
            return False
        self.identity_seen_s=frame.time_s
        if self.op.get('joint_staging_view'):
            from .staging_plan import capture_extent
            capture_extent(self,frame,pose)
        measurement=world_points(self.source['point'][None,:],
            self.odometry.source_pose(self.source['anchor'],self.source['pose']))[0]
        if self.region is None:
            self.region=copy.deepcopy(self.source)
            self.region.update(time_s=frame.time_s,sequence=frame.sequence,radius_m=self.op['region_radius_m'])
        elif np.linalg.norm(measurement[:2]-previous[:2])<=self.op['region_radius_m']:
            # Bounded robust correction within the SAME region, never a new lock.
            delta=measurement-previous;delta[:2]*=min(.1,self.op['region_update_limit_m']/max(np.linalg.norm(delta[:2]),1e-9))
            corrected=previous+delta
            source_pose=self.odometry.source_pose(self.region['anchor'],self.region['pose'])
            self.region['point']=base_points(corrected[None,:],source_pose)[0]
            self.region_updates+=1
        self.fix['center']=self.center();return True

    def live(self,pose,stamp):
        if self.fix is None:return dict(valid=False,reason='no_target')
        # Aim with the latest actual instance observation, while routing uses
        # the persistent region. A cropped mask never refreshes that source.
        stable=self.region;self.region=None
        try:result=super().live(pose,stamp)
        finally:self.region=stable
        result['region_center_world']=self.center().tolist()
        identity_age=math.inf if self.identity_seen_s is None else stamp-self.identity_seen_s
        if not result.get('valid') and result.get('pixel') is not None:
            u,v=result['pixel'];h,w=self.config['development']['rgb']['height'],self.config['development']['rgb']['width']
            if 0<=identity_age<=self.p['identity_source_age_s'] and 0<=u<w and 0<=v<h:
                result.update(valid=True,center_source='locked_region_reprojection_with_current_partial_identity',
                    original_full_center_time_s=self.fix['time_s'])
        result['identity_age_s']=identity_age
        return result

    def diagnostics(self):
        d=super().diagnostics()
        d.update(region_locked=self.region is not None,region_updates=self.region_updates,
            region_center=None if self.region is None else self.center().tolist(),
            region_radius_m=self.op['region_radius_m'],region_is_calibrated_error_bound=False,
            region_source_time_s=None if self.region is None else self.region['time_s'],
            latest_identity_time_s=self.identity_seen_s)
        d['local_entry_reference']=self.local_reference
        return d
