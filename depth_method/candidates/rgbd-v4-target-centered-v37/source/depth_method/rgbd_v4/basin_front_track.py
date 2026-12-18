"""One measured basin-front centre for parking and final approach.

The stopped complete observation supplies the geometry. Subsequent RGB-D
observations confirm the same instance, without moving or restamping this point.
"""
import copy
import math
from types import SimpleNamespace
import numpy as np
from rgbdnav.contracts import transform
from .basin_mission_track import BasinMissionTrack
from .target import TargetTrack,world_points,mask_bounds


def front_extent_center(points,cluster,model,tolerance,minimum_points,minimum_span):
    points=np.asarray(points,float);cluster=np.asarray(cluster,float)
    normal=np.asarray(model['normal'],float);origin=np.asarray(model['point'],float)
    if points.ndim!=2 or cluster.ndim!=2 or points.shape[1]!=3 or cluster.shape[1]!=3:return None
    points=points[np.isfinite(points).all(axis=1)];cluster=cluster[np.isfinite(cluster).all(axis=1)]
    support=cluster[np.abs((cluster-origin)@normal)<=tolerance]
    tangent=np.array([-normal[1],normal[0]]);length=np.linalg.norm(tangent)
    if len(support)<minimum_points or length<=1e-12:return None
    tangent/=length;low,high=float(support[:,2].min()),float(support[:,2].max())
    observed=points[(np.abs((points-origin)@normal)<=tolerance)&(points[:,2]>=low)&(points[:,2]<=high)]
    if len(observed)<minimum_points:return None
    lo,hi=np.quantile(observed[:,:2]@tangent,[.03,.97]);span=float(hi-lo)
    if span<minimum_span:return None
    center=origin.copy();center[:2]+=((lo+hi)/2-origin[:2]@tangent)*tangent
    return dict(point=center,span_m=span,depth_points=len(observed),sampled_height_bounds_m=[low,high])


class BasinFrontTrack(BasinMissionTrack):
    def __init__(self,*args):
        self.front_reference=None;self.whole_mask_surface=None
        super().__init__(*args)

    def update_native(self,frame,pose,detections,**kwargs):
        result=super().update_native(frame,pose,detections,**kwargs)
        if self.front_reference is not None or self.aim_fix is None or self.aim_fix['sequence']!=frame.sequence:return result
        # Select the exact accepted mask, rather than merging nearby objects.
        selected=[]
        for detection in detections:
            mask=np.asarray(detection.get('mask'),bool)
            if mask.shape!=frame.rgb.shape[:2] or not mask.any():continue
            bounds,working=self._prepare_observation(mask,frame,pose)
            b=mask_bounds(working)
            if (bounds['complete_view'] and b is not None and
                abs(b['center_x']-self.aim_fix['mask_center'])<1e-12 and
                float(detection.get('score',0.))==self.aim_fix['score']):selected.append(working)
        if len(selected)!=1:return result
        _,cloud,_,_,_,uv,inside=self.adapter.project(frame)
        ids=np.flatnonzero(inside);pixels=np.rint(uv[inside]).astype(int)
        points=transform(cloud,self.extrinsic)[ids[selected[0][pixels[:,1],pixels[:,0]]]]
        points=points[np.isfinite(points).all(axis=1)]
        self.whole_mask_surface=dict(points=points.copy(),sequence=int(frame.sequence),time_s=float(frame.time_s))
        return result

    def install_front_reference(self,model,source):
        whole=self.whole_mask_surface
        if (whole is None or self.aim_fix is None or
            whole['sequence']!=source['sequence'] or source['sequence']!=self.aim_fix['sequence']):return None
        reference=front_extent_center(whole['points'],source['points'],model,self.op['edge_max_residual_m'],
            self.p['minimum_depth_points'],self.op['edge_min_span_m'])
        if reference is None:return None
        source_pose=self.odometry.source_pose(source['anchor'],source['pose'])
        reference.update(anchor=source['anchor'],pose=source['pose'].copy(),sequence=source['sequence'],time_s=source['time_s'])
        reference['fix']=copy.deepcopy(self.aim_fix)
        reference['fix'].update(source_point_base=reference['point'].copy(),
            center=world_points(reference['point'][None,:],source_pose)[0],
            source_kind='same_frame_masked_depth_front_plane_extent_midpoint')
        reference['raw_ray_point_base']=self.aim_source['point'].copy()
        self.front_reference=reference
        return dict(source_sequence=source['sequence'],source_time_s=source['time_s'],
            point_base=reference['point'].tolist(),raw_ray_point_base=reference['raw_ray_point_base'].tolist(),
            span_m=reference['span_m'],depth_points=reference['depth_points'],
            sampled_height_bounds_m=reference['sampled_height_bounds_m'],
            center_definition='same_frame_masked_depth_front_plane_extent_midpoint',
            geometry_timestamp_restamped=False,free_space_authority=False)

    def center(self):
        r=self.front_reference
        if r is None:return super().center()
        return world_points(r['point'][None,:],self.odometry.source_pose(r['anchor'],r['pose']))[0]

    def live(self,pose,stamp):
        r=self.front_reference
        if r is None:return super().live(pose,stamp)
        owner=SimpleNamespace(fix=r['fix'],p=self.p,config=self.config,adapter=self.adapter,
            rgb_from_base=self.rgb_from_base,center=self.center)
        result=TargetTrack.live(owner,pose,stamp)
        pixel=result.get('pixel');rgb=self.config['development']['rgb']
        visible=bool(pixel is not None and 0<=pixel[0]<rgb['width'] and 0<=pixel[1]<rgb['height'])
        identity_age=math.inf if self.identity_seen_s is None else stamp-self.identity_seen_s
        result.update(valid=bool(visible and 0<=identity_age<=self.p['local_source_age_s'] and
            0<=result.get('source_age_s',math.inf)<=self.p['transit_memory_s']),
            identity_age_s=identity_age,identity_source_sequence=self.identity_sequence,
            current_complete=self.current_complete,center_source=r['fix']['source_kind'],
            geometry_reference_scope='same_target_mission_memory',geometry_reference_max_age_s=self.p['transit_memory_s'],
            geometry_timestamp_restamped=False,region_center_world=self.center().tolist())
        return result

    def diagnostics(self):
        result=super().diagnostics();r=self.front_reference
        result['front_reference']=None if r is None else dict(sequence=r['sequence'],time_s=r['time_s'],
            center_definition=r['fix']['source_kind'],point_base=r['point'].tolist(),
            raw_ray_point_base=r['raw_ray_point_base'].tolist(),span_m=r['span_m'],depth_points=r['depth_points'],
            geometry_timestamp_restamped=False,free_space_authority=False)
        return result
