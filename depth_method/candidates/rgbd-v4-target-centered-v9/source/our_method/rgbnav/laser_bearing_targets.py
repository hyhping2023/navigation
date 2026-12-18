"""Depth-free RGB identity/bearing with C1 support and multiview ray geometry.

A laser return supplies a support-range hypothesis, not the depth of an
appliance above the scan plane. Independent RGB bearings can refine object XY.
Current-image visual tracks preserve identity and cannot move the landmark.
"""
from collections import deque
import math
import numpy as np

from .front_targets import FrontLandmark
from .lidar_contracts import base_points
from .visual_tracking import valid_visual_track


def bearing_intersection(views):
    if len(views)<3:return None
    origins=np.asarray([v['origin'] for v in views]);rays=np.asarray([v['direction'] for v in views])
    if np.linalg.norm(origins[:,None]-origins[None,:],axis=2).max()<.10:return None
    projectors=np.eye(2)[None]-rays[:,:,None]*rays[:,None,:]
    weights=np.ones(len(views));point=None
    for _ in range(3):
        H=np.sum(weights[:,None,None]*projectors,axis=0)
        eigen=np.linalg.eigvalsh(H)
        if eigen[0]<=eigen[-1]*.002:return None
        b=np.sum(weights[:,None]*np.einsum('nij,nj->ni',projectors,origins),axis=0)
        point=np.linalg.solve(H,b)
        residual=np.linalg.norm(np.einsum('nij,nj->ni',projectors,point-origins),axis=1)
        weights=np.minimum(1.,.04/np.maximum(residual,1e-8))
    forward=np.sum((point-origins)*rays,axis=1)
    if (not np.isfinite(point).all() or (forward<.20).any() or (forward>8.).any()
            or np.median(residual)>.06 or np.quantile(residual,.95)>.15):return None
    return point,dict(independent_views=len(views),baseline_m=float(np.linalg.norm(origins[:,None]-origins[None,:],axis=2).max()),
        residual_median_m=float(np.median(residual)),condition=float(eigen[-1]/eigen[0]))


class LaserBearingLandmark(FrontLandmark):
    def reset(self):
        super().reset();self.bearing_views=deque(maxlen=12)
        self.position_kind=None;self.bearing_geometry=None
        self.support_planes=deque(maxlen=8)
        self.support_views=deque(maxlen=48);self.verified_support_anchor=None
        self.target_depth_views=deque(maxlen=8);self.target_depth_verified=False
        self.last_target_depth=None;self.last_target_depth_map=None;self.last_target_depth_mask=None
        self.qualified_bearing_position=None

    @property
    def object_position_verified(self):
        return (self.position_kind=='RGB_bearings_with_laser_localization'
            or self.position_kind=='SAM_mask_depth_with_C1_localization' and self.target_depth_verified)

    def depth_observation(self,detection,geometry,t):
        packet=detection.get('target_depth')
        if (not self.config.get('target_depth',{}).get('enabled') or packet is None
                or not packet.get('accepted') or not self.visual_horizontal_complete):return None
        xyz=np.asarray(packet['camera_xyz'],float)
        if xyz.shape!=(3,) or not np.isfinite(xyz).all() or xyz[2]<=0.:return None
        point=geometry.map_from_camera[:3,:3]@xyz+geometry.map_from_camera[:3,3]
        self.target_depth_views.append((float(t),point.copy()))
        settings=self.config['target_depth']
        views=[(stamp,p) for stamp,p in self.target_depth_views if 0.<=t-stamp<=settings['confirmation_memory_s']]
        points=np.asarray([p for stamp,p in views])
        spread=float(np.linalg.norm(points[:,None,:2]-points[None,:,:2],axis=2).max())
        consistent=(len(views)>=settings['confirmation_observations']
            and views[-1][0]-views[0][0]>=settings['confirmation_span_s']-1e-8
            and spread<=settings['confirmation_spread_m'])
        self.target_depth_verified=bool(consistent)
        self.last_target_depth=dict(packet,source_time_s=float(t),point_map_xyz=point.tolist(),
            source_camera=geometry.map_from_camera.tolist(),consistent_observations=len(views),
            observation_spread_m=spread,position_confirmed=bool(consistent))
        self.last_target_depth_map=detection.get('target_depth_m')
        self.last_target_depth_mask=np.asarray(detection['mask'],bool).copy()
        return point

    def depth_map_estimate(self,t):
        d=self.last_target_depth
        return d if d is not None and 0.<=t-d['source_time_s']<=20. else None

    def visual_snapshot(self):
        result=super().visual_snapshot()
        if self.last_target_depth is not None:
            d=self.last_target_depth
            result.update(target_depth_source_time_s=np.array(d['source_time_s']),
                target_depth_source_camera=np.asarray(d['source_camera']),
                target_depth_point_xyz=np.asarray(d['point_map_xyz']),
                target_depth_source_mask=self.last_target_depth_mask.copy())
            if self.last_target_depth_map is not None:result['target_depth_m']=self.last_target_depth_map.copy()
        return result

    def confirmed(self,t):return bool(self.confirmed_at is not None and self.landmark is not None and self.invalidated_reason is None)

    def bearing_hint(self,t):
        if self.pursuit(t) is None or self.visual_ray_xy is None:return None
        if self.semantic_mask is not None and 0.<=t-self.semantic_source_time<=45.:
            vv,uu=np.nonzero(self.semantic_mask)
            optical=np.array([(uu.mean()-self.K[0,2])/self.K[0,0],(vv.mean()-self.K[1,2])/self.K[1,1],1.])
            return self.semantic_camera[:2,3].copy(),(self.semantic_camera[:3,:3]@optical)[:2]
        return self.visual_camera_xy.copy(),self.visual_ray_xy.copy()

    def support_range(self,geometry,direction,mask):
        points,_=base_points(geometry.lidar_points,self.config)
        if not len(points):return None
        base=geometry.map_from_base;world=points[:,:2]@base[:2,:2].T+base[:2,3]
        delta=world-geometry.map_from_camera[:2,3];forward=delta@direction
        side=direction[0]*delta[:,1]-direction[1]*delta[:,0]
        _,columns=np.nonzero(mask)
        half=min(.15,max(.035,float(np.ptp(columns))/self.K[0,0]*.25))
        valid=(forward>.20)&(forward<6.)&(abs(np.arctan2(side,forward))<half)
        values=forward[valid]
        if len(values)<3:return None
        # The nearer visible support wins over a farther wall through a gap.
        selected=values[values<=np.quantile(values,.35)+.06]
        return float(np.median(selected)) if len(selected)>=2 else None

    def accept_track(self,detection,geometry,t):
        if (not self.confirmed(t) or not valid_visual_track(detection,
                allow_extent_growth=self.config.get('visual_tracking_extent',{}).get('enabled',False))
                or detection.get('semantic_source_time_s')!=self.semantic_source_time
                or not 0.<=t-self.semantic_source_time<=self.config['axis_docking']['tracking_seed_memory_s']):return False
        self.record_visual(detection['mask'],geometry,t,'causal_visual_prompt_track')
        self.visual_tracking_metrics={k:detection[k] for k in ('score','tracking_support_overlap',
            'tracking_seed_coverage','tracking_support_iou','tracking_area_ratio','tracking_association_rule','semantic_source_time_s') if k in detection}
        self.visual_tracking_support=detection.get('tracking_support_mask')
        return True

    def update(self,detections,geometry,t):
        if not geometry.tracked:return
        candidates=[];camera=geometry.map_from_camera;origin=camera[:2,3]
        for detection in detections:
            rows,cols=np.nonzero(detection['mask'])
            if len(rows)<self.config['perception']['min_mask_pixels'] or detection['score']<self.config['perception']['threshold']:continue
            if detection.get('tracking_only'):
                if self.accept_track(detection,geometry,t):return
                continue
            ray=camera[:3,:3]@np.array([(cols.mean()-self.K[0,2])/self.K[0,0],
                (rows.mean()-self.K[1,2])/self.K[1,1],1.])
            if np.linalg.norm(ray[:2])<1e-6:continue
            direction=ray[:2]/np.linalg.norm(ray[:2]);error=0.
            # A foreground scan-height return is only a range hypothesis. It
            # cannot veto later bearings of an appliance above/behind it.
            if self.center is not None and self.object_position_verified:
                expected=self.center[:2]-origin
                error=abs(math.atan2(direction[0]*expected[1]-direction[1]*expected[0],direction@expected))
                if error>.35:self.rejected_associations+=1;continue
            candidates.append((detection['score']-.4*error,detection,ray,direction))
        if not candidates:return
        _,detection,ray,direction=max(candidates,key=lambda item:item[0])
        if t<=self.last_seen:raise ValueError('Increasing classified source timestamps required')
        self.record_visual(detection['mask'],geometry,t,'classified_RGB_bearing_and_C1_support')
        if self.visual_horizontal_complete:
            independent=not self.bearing_views or np.linalg.norm(origin-self.bearing_views[-1]['origin'])>=.035
            if independent:self.bearing_views.append(dict(time_s=float(t),origin=origin.copy(),direction=direction.copy()))
        views=[v for v in self.bearing_views if 0.<=t-v['time_s']<=30.]
        intersection=bearing_intersection(views)
        if intersection is not None:
            xy,proof=intersection
            if (proof['baseline_m']>=.25 and proof['condition']<=self.config.get('target_depth',{}).get('bearing_tangent_max_condition',200.)
                    and proof['residual_median_m']<=.03 and views[-1]['time_s']-views[0]['time_s']>=.8):
                self.qualified_bearing_position=dict(xy=xy.copy(),proof=proof,time_s=views[-1]['time_s'])
        depth_point=self.depth_observation(detection,geometry,t)
        distance=(self.support_range(geometry,direction,detection['mask']) if
            0.<=t-geometry.lidar_time_s<=.15 else None)
        kind='C1_support_range_hypothesis' if distance is not None else 'bearing_only_provisional_range'
        if depth_point is not None:
            xy=depth_point[:2];distance=float((xy-origin)@direction)
            kind='SAM_mask_depth_with_C1_localization'
        elif intersection is not None:
            xy,candidate_geometry=intersection;distance=float((xy-origin)@direction)
            kind='RGB_bearings_with_laser_localization'
        elif self.landmark is not None:
            # A current view may update the bearing while keeping a previous
            # object range; changing scan-height support is not new object XY.
            distance=max(.25,float((self.landmark[:2]-origin)@direction));xy=origin+distance*direction
        else:
            distance=2. if distance is None else distance;xy=origin+distance*direction
        height=float(camera[2,3]+distance*ray[2]/max(np.linalg.norm(ray[:2]),1e-8))
        point=np.r_[xy,height]
        if depth_point is not None:point=depth_point.copy()
        elif self.position_kind=='SAM_mask_depth_with_C1_localization' and self.landmark is not None:
            point=self.landmark.copy();kind=self.position_kind
        if self.observations and t-self.observations[-1][0]>self.config['perception']['max_age_s']:
            self.observations.clear()
        self.observations.append((float(t),point.copy()))
        self.last_seen=float(t);self.last_score=float(detection['score']);self.last_mask=detection['mask']
        recent=[(stamp,p) for stamp,p in self.observations if t-stamp<=self.config['perception']['max_age_s']]
        enough=(len(recent)>=self.config['perception']['confirmation_observations']
            and recent[-1][0]-recent[0][0]>=self.config['perception']['confirmation_span_s']-1e-8)
        if self.config.get('laser_targeting',{}).get('geometric_identity') and intersection is not None:
            proof=intersection[1]
            enough|=(proof['baseline_m']>=.25 and proof['condition']<=200.
                and proof['residual_median_m']<=.03 and views[-1]['time_s']-views[0]['time_s']>=.8)
        installed=False
        if enough or self.confirmed(t):
            first_metric=(intersection is not None or depth_point is not None) and not self.object_position_verified
            if self.landmark is None:
                self.landmark=point.copy();self.confirmed_at=float(t);installed=True
            elif first_metric:
                # Independent ray geometry replaces a provisional support
                # range even when their separation exceeds the normal gate.
                self.landmark=point.copy();installed=True
            elif np.linalg.norm(point[:2]-self.landmark[:2])<=.8:
                self.landmark=.7*self.landmark+.3*point;installed=True
            if installed:
                self.last_fused_observation_s=float(t)
                if intersection is not None:self.bearing_geometry=intersection[1]
        if installed:
            # Keep the provenance of the installed position; a current view
            # without usable parallax does not erase an earlier metric fix.
            if intersection is not None or depth_point is not None or not self.object_position_verified:self.position_kind=kind
        elif self.landmark is None and intersection is None:self.position_kind=kind
        kind=self.position_kind or kind
        self.pursuit_hint=dict(center_xyz=self.center.copy(),last_seen_s=float(t),score=self.last_score,
            metric_position=kind!='bearing_only_provisional_range',camera_xy=origin.copy(),position_source_time_s=float(t),
            bearing_map_rad=float(math.atan2(direction[1],direction[0])),source=kind,
            support_range_is_not_object_depth=kind!='SAM_mask_depth_with_C1_localization')

    def diagnostics(self,t):
        result=super().diagnostics(t)
        result.update(center_source=self.position_kind,rgb_depth_used=False,
            bearing_geometry=self.bearing_geometry,semantic_identity_confirmed=self.confirmed(t),
            object_position_verified=self.object_position_verified,
            range_is_object_depth=False)
        if self.config.get('target_depth',{}).get('enabled'):
            result.update(rgb_depth_used=self.last_target_depth is not None,
                target_depth=self.last_target_depth,
                range_is_object_depth=self.position_kind=='SAM_mask_depth_with_C1_localization')
        return result

    def support_front(self,geometry,t):
        """Current scan plane intersected by an existing classified RGB ray.

        This is an approachable support edge, not an object's inferred facade.
        No image-depth array, CAD surface or reference endpoint is read.
        """
        if (not self.confirmed(t) or self.visual_ray_xy is None or self.visual_camera_xy is None
                or not 0.<=t-self.visual_last_seen<=60. or not geometry.tracked
                or not 0.<=t-geometry.lidar_time_s<=.15):return None
        points,_=base_points(geometry.lidar_points,self.config)
        base=geometry.map_from_base;world=points[:,:2]@base[:2,:2].T+base[:2,3]
        ray=np.asarray(self.visual_ray_xy);camera=np.asarray(self.visual_camera_xy)
        if not self.visual_horizontal_complete and self.semantic_mask is not None:
            vv,uu=np.nonzero(self.semantic_mask)
            optical=np.array([(uu.mean()-self.K[0,2])/self.K[0,0],(vv.mean()-self.K[1,2])/self.K[1,1],1.])
            ray=(self.semantic_camera[:3,:3]@optical)[:2];camera=self.semantic_camera[:2,3]
        direction=ray/max(np.linalg.norm(ray),1e-8);delta=world-camera
        along=delta@direction;side=direction[0]*delta[:,1]-direction[1]*delta[:,0]
        selection=(along>.20)&(along<6.)&(abs(side)<.30)
        depth_hint=self.depth_map_estimate(t)
        if depth_hint is not None:
            expected=float((np.asarray(depth_hint['point_map_xyz'][:2])-camera)@direction)
            uncertainty=float(depth_hint['uncertainty_m'])
            selection&=(along>=expected-.65-uncertainty)&(along<=expected+.35+uncertainty)
        elif self.object_position_verified:
            expected=float((self.center[:2]-camera)@direction)
            # The support edge may precede an appliance on its countertop,
            # but an unrelated near island must not become its docking plane.
            selection&=(along>=expected-.65)&(along<=expected+.35)
        if selection.sum()<10:return None
        ranges=along[selection];nearest=float(np.quantile(ranges,.30))
        patch=world[selection&(abs(along-nearest)<.15)]
        if len(patch)<10:return None
        for _ in range(3):
            mean=patch.mean(0);centered=patch-mean
            values,vectors=np.linalg.eigh(centered.T@centered/len(patch));normal=vectors[:,0]
            residual=abs(centered@normal);patch=patch[residual<.03]
            if len(patch)<10:return None
        if normal@(camera-mean)<0.:normal=-normal
        tangent=np.array([-normal[1],normal[0]])
        if np.ptp(patch@tangent)<.10 or abs(normal@direction)<.4:return None
        offset=float(np.median(patch@normal));rmse=float(np.sqrt(np.mean((patch@normal-offset)**2)))
        if rmse>.025:return None
        parameter=float((offset-normal@camera)/(normal@ray))
        if not .1<parameter<10.:return None
        center=camera+parameter*ray
        if np.linalg.norm(center-np.median(patch,axis=0))>.40:return None
        self.support_planes.append(dict(time_s=float(t),center_xy=center.copy(),normal_xy=normal.copy(),camera_xy=camera.copy()))
        previous=[v for v in self.support_planes if v['time_s']<t
            and abs(v['normal_xy']@normal)>.98 and np.linalg.norm(v['center_xy']-center)<.12]
        ready_geometry=bool(previous)
        origins=np.array([v['camera_xy'] for v in self.support_planes])
        baseline=float(np.linalg.norm(origins[:,None]-origins[None,:],axis=2).max())
        support_verified=False;support_proof=None
        if self.config.get('laser_targeting',{}).get('allow_verified_support_goal') and self.semantic_mask is not None:
            from .support_consistency import support_consistency
            source=float(self.semantic_source_time)
            if not self.support_views or source!=self.support_views[-1]['source_time_s']:
                self.support_views.append(dict(source_time_s=source,center_xy=center.copy(),normal_xy=normal.copy(),camera_xy=camera.copy()))
            support_proof=support_consistency(self.support_views,center,normal,t)
            if support_proof['passed']:
                self.verified_support_anchor=dict(center_xy=center.copy(),normal_xy=normal.copy())
            anchor=self.verified_support_anchor
            support_verified=bool(anchor is not None and anchor['normal_xy']@normal>.985
                and np.linalg.norm(anchor['center_xy']-center)<=.15)
        ray_center=center.copy()
        center_source='classified_RGB_ray_intersected_with_current_C1_support'
        depth_guard={}
        tangent_refined=False
        if (self.object_position_verified
                and self.config.get('laser_targeting',{}).get('project_verified_object_center')):
            # Preserve the raw ray/scan intersection in the support proof.
            # Planning uses the independently triangulated world object's
            # tangential coordinate on this currently observed support plane.
            object_xy=self.center[:2]
            qualified=self.qualified_bearing_position
            if (self.config.get('target_depth',{}).get('refine_target_tangent') and depth_hint is not None
                    and qualified is not None and 0.<=t-qualified['time_s']<=10.):
                from .target_depth import refine_target_tangent
                object_xy,tangent_refined=refine_target_tangent(object_xy,normal,qualified['xy'],
                    qualified['proof'],depth_hint['uncertainty_m'],
                    self.config['target_depth'].get('bearing_tangent_max_condition',200.))
            from .target_depth import support_center_from_target
            projected,depth_guard=support_center_from_target(object_xy,normal,offset,depth_hint,self.config)
            if np.linalg.norm(projected-np.median(patch,axis=0))>.40:return None
            center=projected
            center_source=('SAM_depth_center_with_C1_orientation_only' if depth_guard['depth_guard_active']
                else 'verified_RGB_position_projected_to_C1_support')
            if depth_guard['depth_guard_active']:support_verified=False
        return dict(center_xy=center,normal_xy=normal,heading_rad=float(math.atan2(-normal[1],-normal[0])),
            source='C1_support_plane_with_RGB_bearing',center_source=center_source,ray_support_center_xy=ray_center,
            center_tangent_refined_with_independent_bearings=tangent_refined,
            geometry_ready=ready_geometry,center_complete=bool(self.semantic_mask is not None),
            ready=bool(ready_geometry and t-self.visual_last_seen<.6),last_seen_s=float(self.visual_last_seen),
            observation_times_s=[float(stamp) for stamp,p in self.observations],range_sensor_time_s=float(geometry.lidar_time_s),
            view_baseline_m=baseline,laser_plane_points=len(patch),laser_plane_rmse_m=rmse,
            laser_plane_span_m=float(np.ptp(patch@tangent)),laser_plane_offset_m=offset,laser_normal_offset_m=0.,
            support_is_not_object_depth=True,object_position_verified=self.object_position_verified,
            support_position_verified=support_verified,support_position_proof=support_proof,
            object_center_xy=self.center[:2].copy(),**depth_guard)
