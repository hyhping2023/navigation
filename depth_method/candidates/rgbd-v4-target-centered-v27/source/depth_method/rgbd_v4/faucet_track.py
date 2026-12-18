"""A measured faucet anchors one sink; body depth owns its surface evidence.

The initial full workarea/faucet pair calibrates their measured displacement.
A faucet does not create a sink, a front normal, a depth return or free space.
"""
import copy,math
import numpy as np
from rgbdnav.contracts import transform
from .target import world_points,base_points
from .workarea_view import WorkareaViewTrack
from .view_refresh_track import ViewRegionTrack
from .associated_surface import associated_points


class FaucetRegionTrack(WorkareaViewTrack):
    def __init__(self,*args):
        super().__init__(*args)
        self.faucet_calibration=None;self.faucet_observation=None
        self.faucet_diagnostic=dict(valid=False,reason='no_complete_sink_pair')
        self._body_observation=None

    def _landmarks(self,frame):
        source=getattr(self,'identity_landmarks',None)
        return source[2] if source is not None and source[:2]==(frame.sequence,frame.time_s) else []

    def _measure_faucets(self,frame,pose):
        _,cloud,_,_,_,uv,inside=self.adapter.project(frame)
        ids=np.flatnonzero(inside);pixels=np.rint(uv[inside]).astype(int)
        points=transform(cloud,self.extrinsic);result=[]
        for item in self._landmarks(frame):
            mask=np.asarray(item.get('mask'),bool);score=float(item.get('score',0.))
            if mask.shape!=frame.rgb.shape[:2] or not math.isfinite(score) or score<self.config['perception']['threshold'] or mask.sum()<20:continue
            bounds,_=ViewRegionTrack._prepare_observation(self,mask,frame,pose)
            selected=ids[mask[pixels[:,1],pixels[:,0]]];sample=points[selected]
            sample=sample[np.isfinite(sample).all(axis=1)]
            metric=len(sample)>=self.p['minimum_depth_points']
            point=None if not metric else np.median(sample,axis=0)
            result.append(dict(bounds=bounds,mask=mask,score=score,point=point,points=len(sample),
                world=None if point is None else world_points(point[None,:],pose)[0]))
        return result

    def _bind(self,frame,pose,detections,items):
        # Bootstrap only from the SAME current complete paired body measurement.
        if self.fix is None or self.fix['sequence']!=frame.sequence or self.surface_source is None:return
        paired=[d for d in detections if (d.get('identity_evidence') or {}).get('method')=='sink_faucet_basin_pair_v1']
        matches=[item for item in items if item['point'] is not None and item['bounds']['complete_view'] and any(
            np.array_equal(item['mask'],d.get('identity_part_mask')) for d in paired)]
        if len(matches)!=1:return
        item=matches[0];delta=item['world']-self.latest_center()
        if not (np.linalg.norm(delta[:2])<=.6 and .08<=delta[2]<=.65):return
        self.faucet_calibration=dict(anchor=int(self.odometry.anchor_id),pose=np.array(pose),
            faucet_point=item['point'].copy(),workarea_point=base_points(self.latest_center()[None,:],pose)[0],
            sequence=frame.sequence,time_s=frame.time_s,surface=copy.deepcopy(self.surface_source))
        self.faucet_diagnostic=dict(valid=True,reason='complete_pair_calibrated',sequence=frame.sequence,
            calibration_sequence=frame.sequence,depth_points=item['points'])

    def _select_faucet(self,frame,pose,items):
        saved=self.faucet_calibration
        if saved is None:return None
        corrected=self.odometry.source_pose(saved['anchor'],saved['pose'])
        expected=world_points(saved['faucet_point'][None,:],corrected)[0]
        matches=[i for i in items if i['world'] is not None and
            np.linalg.norm(i['world'][:2]-expected[:2])<=self.p['instance_association_radius_m'] and
            abs(i['world'][2]-expected[2])<=self.op['region_update_limit_m']]
        self.faucet_diagnostic=dict(valid=len(matches)==1,reason='associated_current_faucet' if len(matches)==1 else 'missing_or_ambiguous_faucet',
            sequence=frame.sequence,calibration_sequence=saved['sequence'],metric_matches=len(matches),free_space_authority=False)
        return matches[0] if len(matches)==1 else None

    def _refresh_surface(self,frame,pose,detections):
        # Current body masks and actual depth must corroborate measured body
        # seeds. Always anchor to a complete body; do not chain cropped seeds.
        saved=self.faucet_calibration;reference=saved['surface']
        measurement=self._make_measurement();measurement.source=copy.deepcopy(self.region or self.source)
        paired=[d for d in detections if (d.get('identity_evidence') or {}).get('method')=='sink_faucet_basin_pair_v1' and
            WorkareaViewTrack._prepare_observation(self,np.asarray(d['mask'],bool),frame,pose)[0]['complete_view']]
        if paired and measurement.update_native(frame,pose,paired):
            reference=measurement.surface_source
            saved['surface']=copy.deepcopy(reference)
            self.surface_source=copy.deepcopy(reference)
            return
        _,cloud,_,_,_,uv,inside=self.adapter.project(frame)
        ids=np.flatnonzero(inside);pixels=np.rint(uv[inside]).astype(int)
        masks=[np.asarray(d.get('mask'),bool) for d in detections if np.shape(d.get('mask'))==frame.rgb.shape[:2] and
            math.isfinite(float(d.get('score',0))) and d.get('score',0)>=self.config['perception']['threshold']]
        if not masks:return
        support=np.logical_or.reduce(masks);points=transform(cloud,self.extrinsic)[ids[support[pixels[:,1],pixels[:,0]]]]
        corrected=self.odometry.source_pose(reference['anchor'],reference['pose'])
        seeds=base_points(world_points(reference['points'],corrected),pose)
        selected=associated_points(points,seeds,self.op['region_update_limit_m'])
        if len(selected)<self.p['minimum_depth_points']:return
        resolution=self.op['edge_max_residual_m'];_,keep=np.unique(np.floor(selected/resolution).astype(np.int64),axis=0,return_index=True)
        self.surface_source=dict(anchor=int(self.odometry.anchor_id),pose=np.array(pose),points=selected[keep].copy(),
            sequence=frame.sequence,time_s=frame.time_s,category=self.category,
            source_kind='current_body_mask_depth_associated_with_complete_body_and_current_faucet',
            complete_body_sequence=reference['sequence'],complete_body_time_s=reference['time_s'],
            faucet_sequence=frame.sequence)

    def update_native(self,frame,pose,detections,**kwargs):
        if self.category!='sink':return super().update_native(frame,pose,detections,**kwargs)
        if frame.sequence<=self.last_sequence:return False
        items=self._measure_faucets(frame,pose)
        if self.faucet_calibration is None:
            accepted=super().update_native(frame,pose,detections,**kwargs)
            if accepted:self._bind(frame,pose,detections,items)
            return accepted
        self.last_sequence=frame.sequence
        item=self._select_faucet(frame,pose,items)
        self.faucet_observation=None
        if item is None:
            if self.latest_observation is not None:self.latest_observation['metric_ready']=False
            self.pending_view_measurement=None
            return self._reject(frame,'no_current_associated_faucet')
        saved=self.faucet_calibration;corrected=self.odometry.source_pose(saved['anchor'],saved['pose'])
        # Reproject the original measured displacement, not an asset offset.
        pair=world_points(np.array([saved['faucet_point'],saved['workarea_point']]),corrected)
        center=item['world']+pair[1]-pair[0]
        if np.linalg.norm(center[:2]-self.center()[:2])>self.p['instance_association_radius_m']:
            return self._reject(frame,'faucet_workarea_association_jump')
        bounds=item['bounds'];self.faucet_observation=dict(**bounds,sequence=frame.sequence,time_s=frame.time_s,
            anchor=int(self.odometry.anchor_id),pose=np.array(pose),score=item['score'],metric_ready=True,
            free_space_authority=False,range_estimated=False,completeness_basis='associated_faucet_anchor',
            workarea_complete=False,raw_bounds=bounds['bounds'],raw_crop=bounds['crop'],raw_complete_view=bounds['complete_view'])
        self.latest_observation=self.faucet_observation
        self._refresh_surface(frame,pose,detections)
        if not bounds['complete_view']:
            self.pending_view_measurement=None;return self._reject(frame,'cropped_faucet_bearing_only')
        self.identity_seen_s=frame.time_s
        if self.local_reference is not None:
            return self._reject(frame,'committed_local_target_reference_preserved',surface_evidence_refreshed=self.surface_source['sequence']==frame.sequence)
        optical=transform(base_points(center[None,:],pose),self.rgb_from_base)[0]
        if optical[2]<=0:return self._reject(frame,'workarea_behind_camera')
        pixel=(self.adapter.kr@optical)[:2]/optical[2]-.5;cx=float((pixel[0]+.5)/frame.rgb.shape[1])
        since=self.view_refresh_allowed_since_s
        if since is None or frame.time_s<since:
            self.pending_view_measurement=None;return self._reject(frame,'complete_faucet_waiting_for_stop')
        if self.confirmed_window_s==since:return self._reject(frame,'stopped_window_geometry_already_committed')
        old=self.pending_view_measurement
        old_pose=None if old is None else self.odometry.source_pose(old['anchor'],old['source_pose'])
        old_center=None if old is None else world_points(old['point'][None,:],old_pose)[0]
        consistent=bool(old and old['window_s']==since and 0<frame.time_s-old['time_s']<=1.5 and
            np.linalg.norm(center[:2]-old_center[:2])<=.04 and np.linalg.norm(np.asarray(pose)[:2]-old_pose[:2])<=.01 and
            abs(math.remainder(pose[2]-old_pose[2],2*math.pi))<=.01 and abs(cx-old['center_x'])<=.02)
        point=base_points(center[None,:],pose)[0]
        if not consistent:self.pending_view_measurement=dict(window_s=since,time_s=frame.time_s,sequence=frame.sequence,
            anchor=int(self.odometry.anchor_id),source_pose=np.array(pose),point=point,center_x=cx)
        if not consistent or frame.time_s-old['time_s']<.2-1e-8:return self._reject(frame,'same_instance_stopped_faucet_consensus_pending')
        changed=np.linalg.norm(center[:2]-self.center()[:2])>self.op['region_update_limit_m']
        self.source=dict(anchor=int(self.odometry.anchor_id),pose=np.array(pose),point=point)
        self.fix=dict(self.fix,sequence=frame.sequence,time_s=frame.time_s,center=center,source_point_base=point,
            mask_center=cx,horizontal_complete=True,cropped=False,crop=bounds['crop'].copy(),depth_points=item['points'],
            source_kind='current_faucet_depth_with_measured_workarea_offset',workarea_calibration_sequence=saved['sequence'],
            workarea_calibration_time_s=saved['time_s'],workarea_extent_reobserved=False)
        self.mask_center=cx;self.complete_anchor=True;self.confirmed_window_s=since;self.pending_view_measurement=None
        if changed:
            self.region=copy.deepcopy(self.source);self.region.update(time_s=frame.time_s,sequence=frame.sequence,radius_m=self.op['region_radius_m'])
            self.geometry_revision+=1;self.region_updates+=1
        self.association_diagnostics=dict(sequence=frame.sequence,accepted=True,reason='stopped_faucet_pair_committed',
            confirmation_sequences=[old['sequence'],frame.sequence],confirmation_times_s=[old['time_s'],frame.time_s],
            observation_window_s=since,geometry_changed=bool(changed),calibration_sequence=saved['sequence'],
            free_space_authority=False,workarea_extent_reobserved=False)
        return True

    def bearing_yaw(self):
        return super().bearing_yaw()

    def diagnostics(self):
        result=super().diagnostics();cal=self.faucet_calibration
        result['faucet_anchor']=dict(self.faucet_diagnostic,calibration=None if cal is None else dict(
            sequence=cal['sequence'],time_s=cal['time_s'],anchor=cal['anchor'],pose=cal['pose'].tolist(),
            faucet_point=cal['faucet_point'].tolist(),workarea_point=cal['workarea_point'].tolist(),
            complete_body_sequence=cal['surface']['sequence']))
        return result
