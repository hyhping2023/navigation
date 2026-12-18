"""Front evidence belongs to the accepted semantic instance's measured surface.

The semantic source retains its real timestamp and graph anchor. Current depth
must corroborate that surface; neither the source nor association clears space.
No unassociated nearby-plane fallback is allowed.
"""
import copy
import numpy as np
from scipy.spatial import cKDTree
from femto_dev.navigation import depth_surface_samples
from rgbdnav.contracts import base_from_optical
from .target import base_points, world_points
from .task_region import workarea_mask
from .view_refresh_track import ViewRegionTrack, CompleteMeasurement
from .edge_reference import fit_front_edges
from .surface_edge import SurfaceEdgeReference


class SurfaceMeasurement(CompleteMeasurement):
    def retain_mask_support(self,points,frame):
        self.whole_mask_surface=dict(points=np.asarray(points).copy(),
            sequence=int(frame.sequence),time_s=float(frame.time_s))

    def retain_support(self, points, frame):
        # Retain measured samples, not the image bounding rectangle or a plane
        # hallucinated from the mask. Voxel thinning preserves source samples.
        resolution=self.config['development']['stage2_navigation']['operable']['edge_max_residual_m']
        _, ids=np.unique(np.floor(points/resolution).astype(np.int64),axis=0,return_index=True)
        self.surface_source=dict(anchor=self.source['anchor'],pose=self.source['pose'].copy(),
            points=np.asarray(points)[ids].copy(),sequence=frame.sequence,time_s=frame.time_s,
            category=self.category,source_kind='accepted_same_frame_mask_depth_samples')


class SurfaceRegionTrack(ViewRegionTrack):
    def __init__(self,*args):
        super().__init__(*args)
        self.surface_source=None

    def _make_measurement(self):
        return SurfaceMeasurement(self.config,self.category,self.adapter,self.odometry)

    def _observe_measurement(self,candidate,frame):
        self.surface_source=copy.deepcopy(candidate.surface_source)

    def update_native(self,frame,pose,detections,**kwargs):
        if self.local_reference is None:
            return super().update_native(frame,pose,detections,**kwargs)
        # Local entry holds the target point, but may refresh the *associated
        # surface evidence*. A rejected/new identity cannot change that point.
        if frame.sequence<=self.last_sequence:return False
        self.last_sequence=frame.sequence
        measurement=self._make_measurement()
        measurement.source=copy.deepcopy(self.source)
        selected=[]
        h,w=frame.rgb.shape[:2];border=self.op['staging_view_border_fraction']
        for detection in detections:
            mask=np.asarray(detection.get('mask'),bool)
            if mask.shape!=(h,w) or not mask.any():continue
            bounds,working=self._prepare_observation(mask,frame,pose)
            if not bounds['complete_view']:continue
            selected.append(dict(detection,mask=working))
        accepted=measurement.update_native(frame,pose,selected,**kwargs)
        if accepted:self._observe_measurement(measurement,frame)
        self.association_diagnostics=dict(sequence=frame.sequence,accepted=False,
            reason='committed_local_target_reference_preserved',surface_evidence_refreshed=bool(accepted))
        return False

    def diagnostics(self):
        result=super().diagnostics();source=self.surface_source
        result['surface_source']=None if source is None else dict(sequence=source['sequence'],
            time_s=source['time_s'],category=source['category'],points=len(source['points']),
            source_kind=source['source_kind'],free_space_authority=False)
        return result


def associated_points(points,seeds,tolerance):
    points=np.asarray(points,float);seeds=np.asarray(seeds,float)
    if not len(points) or not len(seeds):return points[:0]
    distance=cKDTree(seeds).query(points,k=1,distance_upper_bound=tolerance)[0]
    return points[np.isfinite(distance)]


class AssociatedSurfaceEdge(SurfaceEdgeReference):
    def __init__(self,config,adapter,slam,track):
        super().__init__(config,adapter,slam)
        self.track=track;self.association={}

    def models(self,frame,pose,target,previous_normal):
        source=self.track.surface_source
        if source is None or source['category']!=self.track.category:
            self.association=dict(valid=False,reason='no_target_surface_source');return []
        age=frame.time_s-source['time_s']
        max_age=(self.p['local_entry_reference_max_s'] if self.track.local_reference is not None else
                 self.config['development']['stage2_navigation']['v4']['identity_source_age_s'])
        if not 0<=age<=max_age:
            self.association=dict(valid=False,reason='target_surface_source_expired',source_age_s=age);return []
        depth=self.adapter.project(frame)[0]
        points,_=depth_surface_samples(depth,self.config['camera'],base_from_optical(self.config['camera']),stride=1)
        corrected=self.slam.source_pose(source['anchor'],source['pose'])
        seeds=base_points(world_points(source['points'],corrected),pose)
        selected=associated_points(points,seeds,self.p['region_update_limit_m'])
        self.association=dict(valid=bool(len(selected)>=40),reason='current_depth_on_target_surface',
            semantic_sequence=source['sequence'],semantic_time_s=source['time_s'],semantic_age_s=age,
            current_sequence=frame.sequence,current_time_s=frame.time_s,
            source_points=len(seeds),associated_points=len(selected),category=source['category'],
            geometry_revision=self.track.geometry_revision,semantic_time_restamped=False,
            free_space_authority=False)
        region=base_points(np.asarray(target)[None,:],pose)[0]
        models=fit_front_edges(selected,region,[0.,0.],self.p,previous_normal)
        for model in models:model['surface_association']=self.association.copy()
        return models

    def diagnostics(self,pose,stamp):
        result=super().diagnostics(pose,stamp)
        result['surface_association']=self.association.copy() if self.record is None else self.record.get('surface_association',{}).copy()
        return result
