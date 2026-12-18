"""Cropped detections are bearings; complete stopped pairs commit geometry.

Measurements may arrive continuously, but a committed region changes only at a
stopped observation window. Reuse the existing two-view consistency tolerances.
"""
import copy
import math
import numpy as np
from .target import TargetTrack, mask_bounds, world_points
from .task_region import RegionTrack, workarea_mask


class CompleteMeasurement(TargetTrack):
    def _accept_center_step(self,frame,pose,center,bounds,separation):
        # The original 40 cm instance association still applies to an already
        # complete reference; temporal confirmation is owned by the consumer.
        return True


class ViewRegionTrack(RegionTrack):
    def __init__(self,*args):
        super().__init__(*args)
        self.latest_observation=None
        self.geometry_revision=0
        self.confirmed_window_s=None

    def _make_measurement(self):
        return CompleteMeasurement(self.config,self.category,self.adapter,self.odometry)

    def _measure_native(self,candidate,frame,pose,detections,**kwargs):
        return candidate.update_native(frame,pose,detections,**kwargs)

    def _observe_measurement(self,candidate,frame):
        pass

    def _reject(self,frame,reason,**extra):
        self.association_diagnostics=dict(sequence=frame.sequence,accepted=False,reason=reason,**extra)
        return False

    def _prepare_observation(self,mask,frame,pose):
        h,w=frame.rgb.shape[:2];border=self.op['staging_view_border_fraction']
        bounds=mask_bounds(mask)
        # Check the original mask before board/handle cropping can hide an
        # actual image boundary. Use the existing staging border fraction.
        bounds['crop']['left']=bounds['bounds'][0]<=w*border
        bounds['crop']['right']=bounds['bounds'][2]>=w-1-w*border
        bounds['crop']['top']=bounds['bounds'][1]<=h*border
        bounds['crop']['bottom']=bounds['bounds'][3]>=h-1-h*border
        bounds['horizontal_complete']=not(bounds['crop']['left'] or bounds['crop']['right'])
        bounds['complete_view']=not any(bounds['crop'].values())
        return bounds,workarea_mask(mask,self.category)

    def update_native(self,frame,pose,detections,**kwargs):
        if frame.sequence<=self.last_sequence:return False
        self.last_sequence=frame.sequence
        if self.local_reference is not None:
            return self._reject(frame,'committed_local_target_reference_preserved')
        if self.latest_observation is not None:
            self.latest_observation['metric_ready']=False
        options=[];complete=[]
        h,w=frame.rgb.shape[:2]
        border=self.op['staging_view_border_fraction']
        for detection in detections:
            mask=np.asarray(detection.get('mask'),bool)
            score=float(detection.get('score',0.))
            if (mask.shape!=(h,w) or not math.isfinite(score) or
                score<self.config['perception']['threshold'] or
                mask.sum()<self.config['perception']['min_mask_pixels']):continue
            bounds,working=self._prepare_observation(mask,frame,pose)
            options.append((score,bounds))
            if bounds['complete_view']:
                complete.append(dict(detection,mask=working))
        if not options:
            self.pending_view_measurement=None
            return self._reject(frame,'no_current_target_detection')
        score,bounds=max(options,key=lambda item:item[0])
        self.latest_observation=dict(**bounds,sequence=frame.sequence,time_s=frame.time_s,
            anchor=int(kwargs.get('anchor',self.odometry.anchor_id)),
            pose=np.asarray(kwargs.get('source_pose',pose)).copy(),score=score,
            range_estimated=False,free_space_authority=False,metric_ready=False)
        if not complete:
            self.pending_view_measurement=None
            return self._reject(frame,'cropped_target_bearing_only',**bounds)
        candidate=self._make_measurement()
        # A legacy cropped source has no metric association authority. This also
        # makes archived-prefix probes exercise the actual repair, not a larger
        # association radius. Verified complete references retain the old gate.
        old_complete=bool(self.fix is not None and self.fix.get('horizontal_complete') and
            not any(self.fix.get('crop',{}).values()))
        if old_complete and candidate.fix is None:
            candidate.source=copy.deepcopy(self.region if self.region is not None else self.source)
        if not self._measure_native(candidate,frame,pose,complete,**kwargs):
            self.pending_view_measurement=None
            self.association_diagnostics=candidate.association_diagnostics.copy()
            self.rejections.extend(candidate.rejections)
            self.rejections=self.rejections[-32:]
            return False
        measured_bounds=candidate.association_diagnostics
        # Keep provenance from the measurement actually selected by the depth /
        # instance score, rather than an unrelated highest RGB score.
        matched=[b for _,b in options if b['complete_view'] and
                 b['bounds']==measured_bounds['bounds']]
        if matched:self.latest_observation.update(matched[0])
        self.latest_observation.update({k:measured_bounds[k] for k in
            ('center_x','center_y','bounds','crop','horizontal_complete')})
        self.latest_observation['complete_view']=True
        # Only a measurement accepted by the existing depth/identity checks
        # warrants a stop for consensus. A complete RGB mask alone does not.
        self.latest_observation['metric_ready']=True
        self._observe_measurement(candidate,frame)
        since=self.view_refresh_allowed_since_s
        if since is None or frame.time_s<since:
            self.pending_view_measurement=None
            return self._reject(frame,'complete_view_waiting_for_stop')
        if self.confirmed_window_s==since:
            return self._reject(frame,'stopped_window_geometry_already_committed')
        old=self.pending_view_measurement
        center=candidate.center()
        old_center=None if old is None else world_points(old['point'][None,:],
            self.odometry.source_pose(old['anchor'],old['source_pose']))[0]
        old_pose=None if old is None else self.odometry.source_pose(old['anchor'],old['source_pose'])
        consistent=bool(old and old['window_s']==since and 0<frame.time_s-old['time_s']<=1.5 and
            np.linalg.norm(center[:2]-old_center[:2])<=.04 and
            np.linalg.norm(np.asarray(pose)[:2]-old_pose[:2])<=.01 and
            abs(math.remainder(pose[2]-old_pose[2],2*math.pi))<=.01 and
            abs(candidate.fix['mask_center']-old['center_x'])<=.02)
        if not consistent:
            self.pending_view_measurement=dict(window_s=since,time_s=frame.time_s,
                sequence=frame.sequence,anchor=candidate.source['anchor'],
                source_pose=candidate.source['pose'].copy(),point=candidate.source['point'].copy(),
                center_x=candidate.fix['mask_center'])
        if not consistent or frame.time_s-old['time_s']<.2-1e-8:
            return self._reject(frame,'same_instance_stopped_view_consensus_pending')
        previous=self.center()
        changed=previous is None or not old_complete or np.linalg.norm(center[:2]-previous[:2])>self.op['region_update_limit_m']
        self.source=copy.deepcopy(candidate.source);self.fix=copy.deepcopy(candidate.fix)
        self.mask_center=candidate.mask_center;self.complete_anchor=True
        self.identity_seen_s=frame.time_s;self.confirmed_window_s=since
        self.pending_view_measurement=None
        if changed:
            self.region=copy.deepcopy(self.source)
            self.region.update(time_s=frame.time_s,sequence=frame.sequence,radius_m=self.op['region_radius_m'])
            self.geometry_revision+=1
            if previous is not None:self.region_updates+=1
        self.association_diagnostics=dict(candidate.association_diagnostics,
            reason='stopped_complete_pair_committed',geometry_changed=bool(changed),
            confirmation_sequences=[old['sequence'],frame.sequence],
            confirmation_times_s=[old['time_s'],frame.time_s],observation_window_s=since)
        from .staging_plan import capture_extent
        capture_extent(self,frame,pose)
        return True

    def bearing_yaw(self):
        observation=self.latest_observation
        if observation is None:return None
        w=self.config['development']['rgb']['width']
        ray=np.linalg.solve(self.adapter.kr,[observation['center_x']*w,observation['center_y']+.5,1.])
        base=np.linalg.inv(self.rgb_from_base)[:3,:3]@ray
        pose=self.odometry.source_pose(observation['anchor'],observation['pose'])
        return math.remainder(pose[2]+math.atan2(base[1],base[0]),2*math.pi)

    def diagnostics(self):
        result=super().diagnostics()
        observation=self.latest_observation
        result.update(geometry_revision=self.geometry_revision,confirmed_window_s=self.confirmed_window_s,
            latest_view=None if observation is None else {k:v for k,v in observation.items() if k not in ('pose','anchor')},
            pending_complete_sequence=None if self.pending_view_measurement is None else self.pending_view_measurement['sequence'])
        return result
