"""Stable route anchor, fresh same-instance aiming, and separate identity age."""
import copy
import math
from types import SimpleNamespace
import numpy as np
from rgbdnav.contracts import transform
from .workarea_view import WorkareaViewTrack
from .associated_surface import SurfaceMeasurement
from .target import TargetTrack,base_points,world_points


class BasinTrack(WorkareaViewTrack):
    def __init__(self,*args):
        super().__init__(*args)
        self.aim_source=None;self.aim_fix=None;self.identity_sequence=None
        self.current_complete=False;self.identity_measurement={}

    def update_native(self,frame,pose,detections,**kwargs):
        if frame.sequence<=self.last_sequence:return False
        complete=[];partial=[]
        for detection in detections:
            mask=np.asarray(detection.get('mask'),bool);score=float(detection.get('score',0.))
            if mask.shape!=frame.rgb.shape[:2] or not np.isfinite(score) or score<self.config['perception']['threshold'] or mask.sum()<self.config['perception']['min_mask_pixels']:continue
            bounds,working=self._prepare_observation(mask,frame,pose)
            if bounds['complete_view']:complete.append(dict(detection,mask=working))
            else:partial.append((detection,bounds))
        measurement=SurfaceMeasurement(self.config,self.category,self.adapter,self.odometry)
        if self.region is not None:measurement.source=copy.deepcopy(self.region)
        metric=bool(complete and measurement.update_native(frame,pose,complete,**kwargs))
        associated_partial=False;partial_points=0
        if not metric and self.region is not None and partial:
            _,cloud,_,_,_,uv,inside=self.adapter.project(frame)
            ids=np.flatnonzero(inside);pixels=np.rint(uv[inside]).astype(int)
            base=transform(cloud,self.extrinsic)
            reference=base_points(self.center()[None,:],pose)[0]
            for detection,bounds in partial:
                selected=base[ids[np.asarray(detection['mask'])[pixels[:,1],pixels[:,0]]]]
                close=np.isfinite(selected).all(axis=1)&(np.linalg.norm(selected[:,:2]-reference[:2],axis=1)<=self.p['instance_association_radius_m'])
                partial_points=max(partial_points,int(close.sum()))
            associated_partial=partial_points>=self.p['minimum_depth_points']
        if metric:
            self.aim_source=copy.deepcopy(measurement.source);self.aim_fix=copy.deepcopy(measurement.fix)
        committed=super().update_native(frame,pose,detections,**kwargs)
        if metric or associated_partial:
            # Fresh current evidence is not a new/stamped geometry reference.
            self.identity_seen_s=float(frame.time_s);self.identity_sequence=int(frame.sequence)
            self.current_complete=metric
        self.identity_measurement=dict(sequence=frame.sequence,time_s=frame.time_s,
            valid=bool(metric or associated_partial),complete=metric,partial=associated_partial,
            partial_associated_depth_points=partial_points,
            geometry_source_time_s=None if self.aim_fix is None else self.aim_fix['time_s'],
            geometry_timestamp_restamped=False)
        return committed

    def live(self,pose,stamp):
        if self.aim_source is None:return super().live(pose,stamp)
        source=self.aim_source;source_pose=self.odometry.source_pose(source['anchor'],source['pose'])
        center=world_points(source['point'][None,:],source_pose)[0]
        owner=SimpleNamespace(fix=self.aim_fix,p=self.p,config=self.config,adapter=self.adapter,
            rgb_from_base=self.rgb_from_base,center=lambda:center)
        result=TargetTrack.live(owner,pose,stamp)
        age=math.inf if self.identity_seen_s is None else stamp-self.identity_seen_s
        pixel=result.get('pixel');h,w=self.config['development']['rgb']['height'],self.config['development']['rgb']['width']
        visible=bool(pixel is not None and 0<=pixel[0]<w and 0<=pixel[1]<h)
        result.update(valid=bool(visible and 0<=age<=self.p['local_source_age_s'] and
            0<=result['source_age_s']<=self.op['local_entry_reference_max_s']),
            identity_age_s=age,identity_source_sequence=self.identity_sequence,
            current_complete=self.current_complete,
            region_center_world=None if self.region is None else self.center().tolist(),
            center_source='recent_complete_measurement_or_original_reference_with_current_partial_depth_identity',
            geometry_timestamp_restamped=False)
        return result

    def diagnostics(self):
        result=super().diagnostics()
        result.update(current_identity_measurement=self.identity_measurement,
            aim_source_sequence=None if self.aim_fix is None else self.aim_fix['sequence'],
            aim_source_time_s=None if self.aim_fix is None else self.aim_fix['time_s'],
            route_geometry_changes_only_at_stopped_checkpoints=True)
        return result
