"""Persistent target with timestamped image bearing for final visual alignment."""
import math
from collections import deque
import numpy as np
from .landmarks import LandmarkMemory


class BearingLandmark(LandmarkMemory):
    def reset(self):
        super().reset();self.visual_bearing_map=None
        self.visual_center_uv=None;self.center_samples=deque(maxlen=5)
        self.visual_last_seen=-1e6;self.visual_mask=None
        self.visual_camera_xy=None;self.visual_ray_xy=None;self.visual_camera=None
        self.visual_horizontal_complete=False;self.visual_match_kind=None
        self.semantic_mask=None;self.semantic_camera=None;self.semantic_source_time=-1e6
        self.visual_tracking_metrics=None;self.visual_tracking_support=None
        self.pursuit_hint=None

    def pursuit(self,time_s):
        settings=self.config.get('target_pursuit',{})
        hint=self.pursuit_hint
        return hint if (settings.get('enabled') and hint is not None
            and 0.<=time_s-hint['last_seen_s']<=settings.get('memory_s',45.)) else None

    def update_pursuit(self,detections,geometry,time_s):
        settings=self.config.get('target_pursuit',{})
        if not settings.get('enabled') or not geometry.tracked:return
        from .geometry import masked_points
        # An unassociated new object cannot replace a confirmed instance.
        if self.confirmed(time_s) and max(self.last_seen,self.visual_last_seen)!=time_s:return
        candidates=[d for d in detections if not d.get('tracking_only')
            and d['score']>=self.config['perception']['threshold']
            and np.count_nonzero(d['mask'])>=self.config['perception']['min_mask_pixels']]
        if not candidates:return
        detection=max(candidates,key=lambda d:d['score']);mask=detection['mask']
        rows,cols=np.nonzero(mask);u,v=float(cols.mean()),float(rows.mean())
        ray=geometry.map_from_camera[:3,:3]@np.array([(u-self.K[0,2])/self.K[0,0],(v-self.K[1,2])/self.K[1,1],1.])
        points=masked_points(geometry.depth_m,mask,self.K,geometry.map_from_camera,.15,4.,stride=4)
        metric=len(points)>=6
        point=np.median(points,axis=0) if metric else geometry.map_from_camera[:3,3]+2.*ray/max(np.linalg.norm(ray[:2]),1e-6)
        previous=self.pursuit(time_s)
        position_time=float(time_s)
        if previous is not None and not metric:
            delta=previous['center_xyz'][:2]-geometry.map_from_camera[:2,3]
            expected=math.atan2(delta[1],delta[0]);observed=math.atan2(ray[1],ray[0])
            if abs(math.atan2(math.sin(observed-expected),math.cos(observed-expected)))>.25:return
            point=previous['center_xyz'].copy();metric=previous['metric_position']
            position_time=previous['position_source_time_s']
        if previous is not None and metric and previous['metric_position']:
            if np.linalg.norm(point[:2]-previous['center_xyz'][:2])>settings.get('association_distance_m',.8):return
            point=.65*previous['center_xyz']+.35*point
        self.pursuit_hint=dict(center_xyz=point,last_seen_s=float(time_s),score=float(detection['score']),
            metric_position=bool(metric),camera_xy=geometry.map_from_camera[:2,3].copy(),
            position_source_time_s=position_time,
            bearing_map_rad=float(math.atan2(ray[1],ray[0])),
            source=('SAM_fresh_bearing_retained_provisional_position' if position_time<time_s else
                'SAM_and_provisional_RGB_depth' if metric else 'SAM_bearing_only_not_metric_target'))
        if self.visual_last_seen!=time_s:
            self.record_visual(mask,geometry,time_s,'unconfirmed_semantic_pursuit_RGB')

    def record_visual(self, mask, geometry, time_s, kind):
        rows,columns=np.nonzero(mask)
        if not len(rows):return None
        u,v=float(columns.mean()),float(rows.mean())
        ray=np.array([(u-self.K[0,2])/self.K[0,0],(v-self.K[1,2])/self.K[1,1],1.])
        direction=geometry.map_from_camera[:3,:3]@ray
        self.visual_bearing_map=math.atan2(direction[1],direction[0])
        self.visual_center_uv=[u,v];self.visual_last_seen=float(time_s);self.visual_mask=mask.copy()
        self.visual_camera=geometry.map_from_camera.copy()
        self.visual_camera_xy=geometry.map_from_camera[:2,3].copy()
        self.visual_ray_xy=direction[:2].copy()
        self.visual_horizontal_complete=bool(columns.min()>3 and columns.max()<mask.shape[1]-4)
        self.visual_match_kind=kind
        self.visual_tracking_metrics=None;self.visual_tracking_support=None
        if kind=='causal_visual_prompt_track':
            self.visual_horizontal_complete=False # A visible part is not full object extent.
        elif self.visual_horizontal_complete:
            self.semantic_mask=mask.copy();self.semantic_camera=geometry.map_from_camera.copy()
            self.semantic_source_time=float(time_s)
        return u,v,ray

    def visual_snapshot(self):
        """Keep an asynchronous mask with its capture pose, never the live pose.

        The ordinary diagnostic ``mask`` remains an overlay for the current
        image only. These separate source fields preserve accepted historical
        evidence for replay, including full masks later followed by clipping.
        """
        if self.visual_mask is None or self.visual_camera is None:
            return {'source_visual_valid':np.array(False)}
        arrays=dict(source_visual_valid=np.array(True),
            source_visual_mask=self.visual_mask.copy(),
            source_visual_time_s=np.array(self.visual_last_seen),
            source_visual_camera=self.visual_camera.copy())
        if self.visual_tracking_support is not None:
            arrays.update(source_tracking_support_mask=self.visual_tracking_support.copy(),
                source_tracking_seed_mask=self.semantic_mask.copy(),
                source_tracking_seed_camera=self.semantic_camera.copy(),
                source_tracking_seed_time_s=np.array(self.semantic_source_time))
        return arrays

    def tracking_hint(self,geometry,time_s,front):
        from .visual_tracking import projected_tracking_hint
        return projected_tracking_hint(self.semantic_mask,self.semantic_camera,self.semantic_source_time,
            geometry.map_from_camera,self.K,front,time_s,confirmed=self.confirmed(time_s),
            maximum_age=self.config.get('axis_docking',{}).get('tracking_seed_memory_s',60.))

    def accepted_for_station(self,time_s):
        return bool(self.last_seen==time_s or (self.confirmed(time_s) and self.visual_last_seen==time_s))

    def update(self,detections,geometry,time_s):
        # Visual-prompt masks carry an existing semantic identity; they cannot
        # create or move a 3D landmark or become a new semantic tracking seed.
        super().update([d for d in detections if not d.get('tracking_only')],geometry,time_s)
        if self.last_seen==time_s and self.last_mask is not None:
            rows,columns=np.nonzero(self.last_mask)
            if len(rows):
                # The segmentation centroid defines the visual aim point.
                # Depth only estimates its position; it never changes the aim
                # to the center of a floor waypoint or semantic-map maximum.
                u,v,ray=self.record_visual(self.last_mask,geometry,time_s,'depth_associated_RGB')
                central=(abs(columns-u)<=max(10.,np.ptp(columns)*.1))&(abs(rows-v)<=max(10.,np.ptp(rows)*.1))
                depths=geometry.depth_m[rows,columns]
                valid=np.isfinite(depths)&(depths>.15)&(depths<4.)
                samples=depths[valid&central] if (valid&central).sum()>=20 else depths[valid]
                if len(samples)>=20:
                    point=geometry.map_from_camera@np.r_[ray*np.median(samples),1.]
                    if self.center is None or np.linalg.norm(point[:2]-self.center[:2])<=self.config['landmarks']['association_gate_m']:
                        self.center_samples.append((float(time_s),point[:3]))
        elif self.config.get('axis_docking',{}).get('enabled') and geometry.tracked and self.confirmed(time_s):
            # Near-range predicted depth may be invalid. Associate fresh RGB
            # only to an already-confirmed projected landmark; do not invent
            # a new metric observation or move its persistent 3D center.
            optical=geometry.map_from_camera[:3,:3].T@(self.center-geometry.map_from_camera[:3,3])
            candidates=[]
            if optical[2]>.15:
                expected=self.K[0,0]*optical[0]/optical[2]+self.K[0,2]
                expected_angle=math.atan((expected-self.K[0,2])/self.K[0,0])
                for detection in detections:
                    rows,cols=np.nonzero(detection['mask'])
                    if len(rows)<self.config['perception']['min_mask_pixels'] or detection['score']<self.config['perception']['threshold']:continue
                    if detection.get('tracking_only'):
                        from .visual_tracking import valid_visual_track
                        if (valid_visual_track(detection,allow_extent_growth=self.config.get('visual_tracking_extent',{}).get('enabled',False))
                                and 0.<=time_s-detection.get('semantic_source_time_s',-1e6)<=detection.get('maximum_seed_age_s',60.)):
                            candidates.append((detection['score'],detection))
                        continue
                    if not cols.min()<=expected<=cols.max():continue
                    angle=math.atan((float(cols.mean())-self.K[0,2])/self.K[0,0])
                    error=abs(angle-expected_angle)
                    if error<=.18:candidates.append((detection['score']-error,detection))
            if candidates:
                chosen=max(candidates,key=lambda item:item[0])[1]
                self.record_visual(chosen['mask'],geometry,time_s,
                    'causal_visual_prompt_track' if chosen.get('tracking_only') else 'projected_confirmed_landmark_RGB_only')
                if chosen.get('tracking_only') and self.config.get('visual_tracking_extent',{}).get('enabled',False):
                    names=('score','tracking_support_overlap','tracking_seed_coverage','tracking_support_iou',
                        'tracking_area_ratio','tracking_association_rule','semantic_source_time_s')
                    self.visual_tracking_metrics={k:chosen[k] for k in names if k in chosen}
                    self.visual_tracking_support=chosen.get('tracking_support_mask')
        self.update_pursuit(detections,geometry,time_s)

    def fine_center(self,time_s):
        samples=[p for t,p in self.center_samples if time_s-t<=1.1]
        if len(samples)<2 or time_s-self.last_seen>=self.config['landmarks']['freshness_s']:return None
        if np.max(np.std(np.asarray(samples)[:,:2],axis=0))>.18:return None
        return np.median(samples,axis=0)

    def bearing_error(self,pose,time_s):
        if self.visual_bearing_map is not None and time_s-max(self.visual_last_seen,self.last_seen)<self.config["landmarks"]["freshness_s"]:
            angle=self.visual_bearing_map-pose[2]
        else:angle=math.atan2(self.center[1]-pose[1],self.center[0]-pose[0])-pose[2]
        return math.atan2(math.sin(angle),math.cos(angle))

    def diagnostics(self,time_s):
        result=super().diagnostics(time_s);result["visual_bearing_map_rad"]=self.visual_bearing_map
        center=self.fine_center(time_s)
        result.update(segmentation_centroid_uv=self.visual_center_uv,
            visual_last_seen_s=self.visual_last_seen,visual_association=self.visual_match_kind,
            visual_horizontal_complete=self.visual_horizontal_complete,
            semantic_tracking_seed_time_s=self.semantic_source_time if self.semantic_mask is not None else None,
            visual_tracking_metrics=self.visual_tracking_metrics,
            fine_center_xyz=center.tolist() if center is not None else None,
            center_source="segmentation_centroid_and_estimated_depth",
            center_samples=len(self.center_samples))
        hint=self.pursuit(time_s)
        result['semantic_pursuit']=({k:v.tolist() if hasattr(v,'tolist') else v for k,v in hint.items()}
            if hint is not None else None)
        return result
