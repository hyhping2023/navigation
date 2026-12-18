"""A complete basin identity may continue through current registered depth.

Semantic and geometry sources retain their original timestamps. The additional
witness is explicitly a new depth observation, never a new semantic detection.
"""
import math
import numpy as np
from rgbdnav.contracts import transform
from .basin_front_track import BasinFrontTrack
from .associated_surface import associated_points
from .target import world_points,base_points


class BasinDepthTrack(BasinFrontTrack):
    def __init__(self,*args):
        super().__init__(*args);self.current_depth_continuity={}

    def install_front_reference(self,model,source):
        result=super().install_front_reference(model,source)
        if result is not None:
            points=np.asarray(source['points'])
            self.front_reference['surface_samples']=points[
                np.isfinite(points).all(axis=1)&
                (np.abs((points-model['point'])@model['normal'])<=self.op['edge_max_residual_m'])].copy()
        return result

    def live_with_depth(self,frame,pose):
        result=super().live(pose,frame.time_s)
        semantic=dict(source_sequence=result.get('identity_source_sequence'),age_s=result.get('identity_age_s'),
            evidence='actual_current_same_instance_semantic_RGBD',valid=bool(result.get('valid')))
        result['semantic_identity']=semantic
        result['identity_source_kind']='actual_current_same_instance_semantic_RGBD'
        self.current_depth_continuity=dict(sequence=frame.sequence,time_s=frame.time_s,
            valid=False,reason='not_required_with_current_semantic_identity',geometry_timestamp_restamped=False)
        if result.get('valid'):return result
        ref=self.front_reference
        if ref is None:return result
        rgb=self.config['development']['rgb'];pixel=result.get('pixel')
        visible=bool(pixel is not None and 0<=pixel[0]<rgb['width'] and 0<=pixel[1]<rgb['height'])
        depth_age=frame.time_s-frame.depth_time_s
        if (not visible or not 0<=result.get('source_age_s',math.inf)<=self.p['transit_memory_s'] or
            not 0<=depth_age<=self.config['camera']['max_sync_error_s']+1e-9):
            self.current_depth_continuity['reason']='reference_or_current_registered_depth_not_available';return result
        source_pose=self.odometry.source_pose(ref['anchor'],ref['pose'])
        seeds=base_points(world_points(ref.get('surface_samples',np.empty((0,3))),source_pose),pose)
        if len(seeds)<self.p['minimum_depth_points']:
            self.current_depth_continuity['reason']='no_measured_basin_surface_samples';return result
        _,cloud,_,_,_,_,_=self.adapter.project(frame)
        points=transform(cloud,self.extrinsic);points=points[np.isfinite(points).all(axis=1)]
        matched=associated_points(points,seeds,self.op['region_update_limit_m'])
        valid=len(matched)>=self.p['minimum_depth_points']
        witness=dict(valid=valid,sequence=int(frame.sequence),time_s=float(frame.depth_time_s),
            semantic_source_sequence=semantic['source_sequence'],semantic_source_age_s=semantic['age_s'],
            geometry_source_sequence=ref['sequence'],geometry_source_time_s=ref['time_s'],
            matched_depth_points=len(matched),minimum_depth_points=self.p['minimum_depth_points'],
            measured_source_samples=len(seeds),maximum_3d_distance_m=self.op['region_update_limit_m'],
            reason='current_registered_depth_matches_original_measured_basin_surface',
            geometry_timestamp_restamped=False,semantic_timestamp_restamped=False,free_space_authority=False)
        self.current_depth_continuity=witness;result['current_depth_continuity']=witness
        if valid:
            result.update(valid=True,identity_source_kind='current_registered_depth_on_original_basin_surface',
                identity_source_sequence=int(frame.sequence),identity_source_time_s=float(frame.depth_time_s),
                identity_age_s=float(depth_age),current_complete=False)
        return result

    def diagnostics(self):
        result=super().diagnostics();result['current_depth_continuity']=self.current_depth_continuity.copy();return result
