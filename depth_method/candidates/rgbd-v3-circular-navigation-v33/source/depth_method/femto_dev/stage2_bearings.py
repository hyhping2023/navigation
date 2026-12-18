"""Cropped RGB target bearings are view requests, never 3D target fixes."""
import math
import numpy as np
from rgbdnav.planning import wrap
from rgbdnav.contracts import base_from_optical


class TargetBearingMemory:
    def __init__(self,config,adapter,slam):
        self.config,self.adapter,self.slam=config,adapter,slam
        self.settings=config['development']['stage2_navigation'].get('target_bearing_views',{})
        self.observations=[];self.last_sequence=-1;self.last_attempted_sequence=-1
        self.next_attempt_s=-math.inf

    def observe(self,frame,pose,detections):
        if not self.settings.get('enabled',False) or frame.sequence<=self.last_sequence:return
        self.last_sequence=frame.sequence
        options=[]
        base_from_rgb=base_from_optical(self.config['camera'])@np.linalg.inv(self.adapter.rgb_from_depth)
        k=self.adapter.kr
        for detection in detections:
            mask=np.asarray(detection['mask'],bool)
            if (mask.shape!=frame.rgb.shape[:2] or mask.sum()<self.config['perception']['min_mask_pixels'] or
                    detection['score']<self.config['perception']['threshold']):continue
            y,x=np.nonzero(mask)
            pixel=np.array([x.mean()+.5,y.mean()+.5,1.])
            ray=base_from_rgb[:3,:3]@np.linalg.solve(k,pixel)
            if ray[0]<=0:continue
            relative=math.atan2(ray[1],ray[0])
            options.append(dict(sequence=frame.sequence,time_s=frame.time_s,
                source_pose=np.asarray(pose).tolist(),anchor_id=self.slam.anchor_id,
                yaw=wrap(pose[2]+relative),score=float(detection['score']),
                cropped_left=bool(mask[:,0].any()),cropped_right=bool(mask[:,-1].any()),
                target_confirmed=False,translation_authority=False,free_space_authority=False))
        if options:self.observations.append(max(options,key=lambda h:h['score']))
        self.observations=self.observations[-8:]

    def current_yaw(self,hint):
        corrected=self.slam.source_pose(hint['anchor_id'],np.asarray(hint['source_pose']))
        return wrap(hint['yaw']+corrected[2]-hint['source_pose'][2])

    def recent(self,stamp):
        return [h for h in self.observations if 0<=stamp-h['time_s']<=self.settings.get('maximum_age_s',1.2)]

    def request(self,stamp,pose):
        recent=self.recent(stamp)
        if stamp<self.next_attempt_s or len(recent)<self.settings.get('minimum_observations',2):return None
        hint=recent[-1]
        if hint['sequence']<=self.last_attempted_sequence or hint['cropped_left']==hint['cropped_right']:return None
        yaw=self.current_yaw(hint)
        associated=[h for h in recent if abs(wrap(self.current_yaw(h)-yaw))<=self.settings.get('association_yaw_rad',.25)]
        if len(associated)<self.settings.get('minimum_observations',2):return None
        error=wrap(yaw-pose[2])
        sign=1. if hint['cropped_left'] else -1.
        if error*sign<=0:return None
        delta=float(np.clip(error+sign*self.settings.get('cropped_edge_extra_rad',.08),
            -self.settings.get('maximum_turn_rad',.65),self.settings.get('maximum_turn_rad',.65)))
        return dict(goal=np.array([*pose[:2],wrap(pose[2]+delta)]),source_sequence=hint['sequence'],
            source_time_s=hint['time_s'],purpose='inspect_current_cropped_target',
            target_confirmed=False,translation_authority=False,free_space_authority=False)

    def attempted(self,request,stamp):
        self.last_attempted_sequence=request['source_sequence']
        self.next_attempt_s=stamp+self.settings.get('retry_s',1.)

    def diagnostics(self):
        return dict(observations=self.observations,last_attempted_sequence=self.last_attempted_sequence,
                    target_confirmed=False,translation_authority=False,free_space_authority=False)
