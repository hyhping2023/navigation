"""Source-anchored close-view target extent, without semantic or map authority."""
import math
import numpy as np
from rgbdnav.contracts import transform,base_from_optical,pose_matrix
from rgbdnav.planning import wrap
from .stage2_slam import compose,inverse,move_points


class CurrentTargetExtent:
    def __init__(self,config,adapter,slam):
        self.config,self.adapter,self.slam=config,adapter,slam
        self.geometry=config['development']['stage2_navigation']['target_geometry']
        self.settings=self.geometry['close_view_extent']
        self.source=None;self.pending=[];self.last={};self.last_sequence=-1

    def _point(self,source,key):
        corrected=self.slam.source_pose(source['anchor_id'],source['source_pose'])
        delta=compose(corrected,inverse(source['source_pose']))
        return move_points(np.asarray(source[key])[None,:],delta)[0]

    def observe(self,frame,pose,fix,category,complete,detections,support,pose_budget):
        p=self.settings
        if category not in p['categories']:return False
        self.last=dict(sequence=frame.sequence,time_s=frame.time_s,accepted=False,
            free_space_authority=False,semantic_confirmation_refreshed=False)
        def reject(reason):self.last['reason']=reason;return False
        if frame.sequence<=self.last_sequence:return reject('repeated_or_old_source')
        self.last_sequence=frame.sequence
        if (not complete or fix is None or not fix.get('finite_surface_validated',False) or
                fix['sequence']!=frame.sequence or fix['time_s']!=frame.time_s):
            return reject('no_current_confirmed_identity')
        support_age=self.config['development']['stage2_navigation']['current_support_geometry']['maximum_age_s']
        if (support is None or support.get('geometry_kind')!='observed_outer_support' or
                not 0<=frame.time_s-support['time_s']<=support_age):return reject('no_current_outer_support')
        n=np.asarray(support['normal']);t=np.array([-n[1],n[0]])
        if abs(wrap(math.atan2(-n[1],-n[0])-pose[2]))>p['maximum_heading_error_rad']:
            return reject('oblique_view')
        if len(detections)!=1:return reject('ambiguous_or_missing_target')
        detection=detections[0];mask=np.asarray(detection['mask'],bool)
        if (mask.shape!=frame.rgb.shape[:2] or mask.sum()<self.config['perception']['min_mask_pixels'] or
                detection['score']<self.config['perception']['threshold']):return reject('invalid_mask')
        if mask[:,0].any() or mask[:,-1].any():return reject('cropped_lateral_edge')
        _,cloud,_,_,_,uv,inside=self.adapter.project(frame)
        ids=np.flatnonzero(inside);pixels=np.rint(uv[inside]).astype(int)
        points=transform(cloud,pose_matrix(pose)@base_from_optical(self.config['camera']))
        points=points[ids[mask[pixels[:,1],pixels[:,0]]]]
        low,high=fix['surface_source_height_range_m']
        height=self.config['development']['stage2_navigation']['current_support_geometry']['height_tolerance_m']
        points=points[(points[:,2]>=low-height)&(points[:,2]<=high+height)]
        if len(points)<20:return reject('insufficient_target_depth')
        # Only measured basin points behind the associated front are eligible.
        shift=(points[:,:2]-np.asarray(support['surface'])[:2])@n
        distance=self.config['docking']['max_target_surface_xy_m']
        points=points[(shift<=.05)&(shift>=-distance)]
        if len(points)<20:return reject('unassociated_target_depth')
        xyz=np.column_stack([points[:,:2]@t,points[:,:2]@n,points[:,2]])
        _,ids=np.unique(np.floor((xyz-np.median(xyz,axis=0))/self.geometry['voxel_m']).astype(np.int64),
            axis=0,return_index=True)
        if len(ids)<20:return reject('insufficient_spatial_extent')
        lower,upper=np.quantile(xyz[ids,0],self.geometry['tangent_quantiles'])
        old_n=np.asarray(fix['normal']);old_t=np.array([-old_n[1],old_n[0]])
        old_surface=np.asarray(fix['surface'])[:2]
        endpoints=np.array([old_surface+old_t*(v-old_surface@old_t)
            for v in fix['finite_edge_tangent_interval_m']])
        width=float(upper-lower);old_width=float(np.ptp(endpoints@t))
        if not p['minimum_width_ratio']*old_width<=width<=self.geometry['maximum_tangent_span_m']:
            return reject('partial_or_excessive_extent')
        center=np.median(points,axis=0);center[:2]+=t*((lower+upper)/2-center[:2]@t)
        baseline=np.asarray(fix['center'])
        if np.linalg.norm(center[:2]-baseline[:2])>distance:return reject('different_target')
        sample=dict(center=center,baseline=baseline.copy(),normal=n.copy(),anchor_id=self.slam.anchor_id,
            source_pose=np.asarray(pose).copy(),time_s=frame.time_s,sequence=frame.sequence,
            pose_budget=pose_budget,observed_width_m=width,spatial_samples=len(ids),
            semantic_geometry_sequence=fix.get('geometry_source_sequence',fix['sequence']),
            support_sequence=support['sequence'])
        self.pending=[s for s in self.pending if
            0<=frame.time_s-s['time_s']<=p['maximum_age_s'] and
            0<=pose_budget-s['pose_budget']<=p['maximum_relative_pose_budget_m'] and
            abs(float((self._point(s,'center')[:2]-center[:2])@t))<=p['maximum_center_disagreement_m'] and
            s['sequence']!=frame.sequence]
        self.pending.append(sample);self.pending=self.pending[-p['minimum_observations']:]
        self.last.update(reason='pending_consistent_extent',sources=[s['sequence'] for s in self.pending],
            measured_correction_m=float((center[:2]-baseline[:2])@t),observed_width_m=width)
        if (len(self.pending)<p['minimum_observations'] or
                self.pending[-1]['time_s']-self.pending[0]['time_s']<p['minimum_span_s']-1e-8):return False
        # Keep the latest actual observation and its own anchor/time. Identity
        # confirmations and side-cropped masks cannot extend this reference.
        sample['confirmation_sources']=[dict(sequence=s['sequence'],time_s=s['time_s']) for s in self.pending]
        self.source=sample;self.last.update(accepted=True,reason='measured_extent_confirmed')
        return True

    def planning_center(self,fix,now,pose_budget,normal):
        s=self.source;p=self.settings
        reference=self.config['development']['stage2_navigation'].get('depth_v2',{}).get('staged_approach',{}).get('qualified_goal_reference',{})
        maximum_age=reference['maximum_original_age_s'] if reference.get('enabled',False) else p['maximum_age_s']
        if (s is None or not 0<=now-s['time_s']<=maximum_age or
                not 0<=pose_budget-s['pose_budget']<=p['maximum_relative_pose_budget_m']):return None
        center=self._point(s,'center');baseline=self._point(s,'baseline')
        current=np.asarray(fix['center'])
        projection=self.config['development']['stage2_navigation'].get('depth_v2',{}).get('staged_approach',{}).get('source_normal_extent_projection',{})
        source_normal=projection.get('enabled',False)
        if source_normal:
            # The basin median and semantic baseline differ along the normal.
            # Reprojecting an unchanged source with each new front fit turns
            # that depth separation into an artificial lateral centre shift.
            # Keep the source's measured tangent; only SLAM reexpresses it.
            corrected=self.slam.source_pose(s['anchor_id'],s['source_pose'])
            delta=compose(corrected,inverse(s['source_pose']))
            c,sn=math.cos(delta[2]),math.sin(delta[2])
            normal=np.array([[c,-sn],[sn,c]])@np.asarray(s['normal'])
        t=np.array([-normal[1],normal[0]])
        if np.linalg.norm(current[:2]-baseline[:2])>.3:return None
        correction=float(np.clip((center[:2]-current[:2])@t,
            -self.geometry['maximum_correction_m'],self.geometry['maximum_correction_m']))
        result=current.copy();result[:2]+=t*correction
        return dict(center=result.tolist(),sequence=s['sequence'],time_s=s['time_s'],
            observation_age_s=now-s['time_s'],tangent_correction_m=correction,
            observed_width_m=s['observed_width_m'],confirmation_sources=s['confirmation_sources'],
            semantic_geometry_sequence=s['semantic_geometry_sequence'],support_sequence=s['support_sequence'],
            free_space_authority=False,semantic_confirmation_refreshed=False,
            **(dict(center_projection_uses_source_normal=True,
                center_projection_normal_source_sequence=s['sequence'],
                center_projection_normal_xy=np.asarray(normal).tolist()) if source_normal else {}))
