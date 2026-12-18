"""Current measured support range, separate from retained semantic identity.

The old, observed finite edge associates the new visible patch. A patch may
refresh a known plane without seeing the target centre. No surface supplies
free-space evidence, a new object confirmation or a motion certificate.
"""
import math
import numpy as np
from rgbdnav.targets import vertical_plane
from rgbdnav.contracts import transform,base_from_optical,pose_matrix
from .three_stage import inside_boxes
from .stage2_slam import compose,inverse,move_points


def associate_support_patch(points,fix,pose,config,settings):
    points=np.asarray(points)
    if len(points)<config['docking']['min_surface_points']:return None
    expected=np.asarray(fix['normal']);surface=np.asarray(fix['surface'])
    tangent=np.array([-expected[1],expected[0]])
    low,high=fix['finite_edge_tangent_interval_m'];height=fix['surface_source_height_range_m']
    good=(abs((points[:,:2]-surface[:2])@expected)<=settings['maximum_plane_shift_m'])
    good&=(points[:,:2]@tangent>=low-settings['edge_overlap_tolerance_m'])
    good&=(points[:,:2]@tangent<=high+settings['edge_overlap_tolerance_m'])
    good&=(points[:,2]>=height[0]-settings['height_tolerance_m'])
    good&=(points[:,2]<=height[1]+settings['height_tolerance_m'])
    working=points[good]
    if len(working)>settings['maximum_points']:
        working=working[np.linspace(0,len(working)-1,settings['maximum_points'],dtype=int)]
    options=[]
    for _ in range(config['development']['stage2_navigation']['maximum_surface_hypotheses']):
        fitted=vertical_plane(working,config['docking'])
        if fitted is None:break
        anchor,normal,quality=fitted
        if normal@(pose[:2]-anchor[:2])<0:normal=-normal
        measured=working[abs((working[:,:2]-anchor[:2])@normal)<=config['docking']['plane_tolerance_m']]
        if len(measured):
            values=measured[:,:2]@tangent
            overlap=min(high,float(np.quantile(values,.98)))-max(low,float(np.quantile(values,.02)))
            span=float(np.quantile(measured[:,2],.98)-np.quantile(measured[:,2],.02))
            normal_ok=normal@expected>=math.cos(settings['maximum_normal_change_rad'])
            shift=abs(float((anchor[:2]-surface[:2])@expected))
            if (normal_ok and overlap>=settings['minimum_overlap_m'] and
                    span>=settings['minimum_vertical_span_m'] and shift<=settings['maximum_plane_shift_m']):
                options.append(dict(surface=anchor,normal=normal,quality=quality,
                    visible_patch_overlap_m=overlap,visible_patch_vertical_span_m=span,
                    measured_points=len(measured),plane_shift_m=shift))
        working=working[abs((working[:,:2]-anchor[:2])@normal)>config['docking']['plane_tolerance_m']*1.5]
    return max(options,key=lambda item:item['quality']-.1*item['plane_shift_m'],default=None)


class CurrentSupportGeometry:
    def __init__(self,config,adapter,slam):
        self.config,self.adapter,self.slam=config,adapter,slam
        self.settings=config['development']['stage2_navigation'].get('current_support_geometry',{})
        self.source=None;self.pending_source=None;self.category=None;self.precision_reference=None
        self.now=-math.inf;self.budget=0.;self.last_attempt=-math.inf
        self.extent=None
        if config['development']['stage2_navigation'].get('target_geometry',{}).get('close_view_extent',{}).get('enabled',False):
            from .stage2_target_extent import CurrentTargetExtent
            self.extent=CurrentTargetExtent(config,adapter,slam)

    def _continuity(self,measured,old,frame,pose_budget,maximum_age):
        corrected=self.slam.source_pose(old['anchor_id'],old['source_pose'])
        delta=compose(corrected,inverse(old['source_pose']))
        previous=move_points(old['surface'][None,:],delta)[0]
        shift=float((measured['surface'][:2]-previous[:2])@measured['normal'])
        c,s=math.cos(delta[2]),math.sin(delta[2])
        normal=np.array([[c,-s],[s,c]])@old['normal']
        consistent=(abs(shift)<=.025 and normal@measured['normal']>=math.cos(.08) and
            0<frame.time_s-old['time_s']<=maximum_age and frame.sequence!=old['sequence'] and
            0<=pose_budget-old['pose_budget']<=self.settings['maximum_relative_pose_budget_m'])
        return shift,consistent

    def update(self,frame,pose,fix,category,complete,pose_budget):
        self.now=frame.time_s;self.budget=pose_budget;self.category=category
        p=self.settings
        if (not p.get('enabled',False) or category not in p['categories'] or not complete or fix is None or
                not fix.get('finite_surface_validated',False)):
            return False
        if not 0<=frame.time_s-fix['time_s']<=self.config['development']['stage2_navigation']['docking']['target_memory_s']:
            return False
        front=max(b['center'][0]+b['size'][0]/2 for b in self.config['robot']['collision_boxes_base'])
        if np.linalg.norm(np.asarray(fix['surface'])[:2]-pose[:2])-front>p['activation_distance_m']:return False
        if frame.time_s-self.last_attempt<p['period_s']-1e-8:return False
        self.last_attempt=frame.time_s
        _,cloud,_,_,_,_,_=self.adapter.project(frame)
        base=transform(cloud,base_from_optical(self.config['camera']))
        base=base[~inside_boxes(base,self.config['robot']['collision_boxes_base'])]
        points=transform(base,pose_matrix(pose))
        staged=self.config['development']['stage2_navigation'].get('depth_v2',{}).get('staged_approach',{})
        outer=staged.get('enabled',False) and category in staged['outer_surface']['categories']
        if outer:
            from rgbd_v2.staged_approach import outer_support_patch
            correspondence=staged.get('qualified_outer_correspondence',{})
            reference=self.precision_reference
            context=(reference.outer_correspondence_context(self.slam,frame.time_s,pose_budget)
                if correspondence.get('enabled',False) and category in correspondence['categories'] and reference is not None else None)
            if context is not None:
                from rgbd_v2.outer_correspondence import corresponding_outer_patch
                measured=corresponding_outer_patch(points,fix,pose,self.config,context)
                # Unmatched inner/back surfaces cannot renew the known front.
                # All actual points still enter the collision map unchanged.
                if measured is None:return False
            else:measured=outer_support_patch(points,fix,pose,self.config,p)
        else:
            measured=associate_support_patch(points,fix,pose,self.config,p)
        if measured is None:return False
        consistency=1
        if outer and self.source is not None and self.source.get('geometry_kind')=='observed_outer_support':
            # Losing sight of the counter cannot make a newly seen inner door
            # become its outer edge. Retain the original source age; when stale
            # it supplies no current range authority and refinement observes.
            old=self.source
            continuity_age=(staged.get('retained_outer_geometry_s',p['maximum_age_s'])
                if old.get('consistent_observations',1)>=staged.get('minimum_retained_surface_observations',3)
                else p['maximum_age_s'])
            shift,consistent=self._continuity(measured,old,frame,pose_budget,continuity_age)
            if shift<-.04:return False
            if consistent:
                consistency=old.get('consistent_observations',1)+1
                self.pending_source=None
            stable=staged.get('stable_outer_reference',{})
            if (stable.get('enabled',False) and category in stable['categories'] and not consistent and
                    old.get('consistent_observations',1)>=stable['minimum_observations']):
                pending=self.pending_source
                follows=(pending is not None and
                    self._continuity(measured,pending,frame,pose_budget,p['maximum_age_s'])[1])
                count=pending['consistent_observations']+1 if follows else 1
                first=pending['first_time_s'] if follows else frame.time_s
                candidate=dict(measured,anchor_id=self.slam.anchor_id,source_pose=np.asarray(pose).copy(),
                    time_s=frame.time_s,sequence=frame.sequence,pose_budget=pose_budget,
                    consistent_observations=count,first_time_s=first)
                self.pending_source=candidate
                if count<stable['minimum_observations'] or frame.time_s-first<stable['minimum_span_s']-1e-8:
                    return False
                self.source=candidate;self.pending_source=None
                return True
        self.source=dict(measured,anchor_id=self.slam.anchor_id,source_pose=np.asarray(pose).copy(),
            time_s=frame.time_s,sequence=frame.sequence,pose_budget=pose_budget,
            consistent_observations=consistency)
        return True

    def association_geometry(self,fix):
        # Range association is independent of the target's refined tangent
        # centre. Otherwise an expired centre would prevent its own reacquisition.
        return self.planning_geometry(fix,include_extent=False)

    def planning_geometry(self,fix,include_extent=True):
        p=self.settings;s=self.source
        staged=self.config['development']['stage2_navigation'].get('depth_v2',{}).get('staged_approach',{})
        retention=bool(s is not None and s.get('geometry_kind')=='observed_outer_support' and
            staged.get('retained_outer_geometry_s',0)>0 and
            s.get('consistent_observations',0)>=staged.get('minimum_retained_surface_observations',3))
        maximum_age=staged['retained_outer_geometry_s'] if retention else p.get('maximum_age_s',0.)
        reference=staged.get('qualified_goal_reference',{})
        if retention and reference.get('enabled',False) and self.category in reference['categories']:
            maximum_age=reference['maximum_original_age_s']
        if (s is None or not p.get('enabled',False) or not 0<=self.now-s['time_s']<=maximum_age or
                self.budget-s['pose_budget']>p['maximum_relative_pose_budget_m']):return None
        if not 0<=self.now-fix['time_s']<=self.config['development']['stage2_navigation']['docking']['target_memory_s']:return None
        # The bridge repairs retained/stale geometry; a current complete
        # semantic surface keeps its original geometry and confirmation.
        semantic_geometry_time=fix.get('geometry_source_time_s',fix['time_s'])
        outer=s.get('geometry_kind')=='observed_outer_support'
        if not outer and 0<=self.now-semantic_geometry_time<=p['maximum_age_s']:return None
        corrected=self.slam.source_pose(s['anchor_id'],s['source_pose'])
        delta=compose(corrected,inverse(s['source_pose']))
        surface=move_points(s['surface'][None,:],delta)[0]
        c,sn=math.cos(delta[2]),math.sin(delta[2])
        normal=np.array([[c,-sn],[sn,c]])@s['normal']
        if normal@np.asarray(fix['normal'])<math.cos(p['maximum_normal_change_rad']):return None
        center=np.asarray(fix['center'])
        extent=(None if self.extent is None or not include_extent else
            self.extent.planning_center(fix,self.now,self.budget,normal))
        refinement=staged.get('refined_target_approach',{})
        if (include_extent and refinement.get('block_raw_center_fallback',False) and
                self.extent is not None and self.extent.source is not None and extent is None):return None
        if extent is not None:center=np.asarray(extent['center'])
        projected=surface.copy();projected[:2]=center[:2]-normal*(normal@(center[:2]-surface[:2]))
        result=dict(surface=projected,normal=normal,time_s=s['time_s'],sequence=s['sequence'],
            geometry_kind=s.get('geometry_kind','retained_support_patch'),
            outward_shift_m=s.get('outward_shift_m',0.),
            observation_age_s=float(self.now-s['time_s']),
            retained_measured_geometry=bool(self.now-s['time_s']>p['maximum_age_s']),
            consistent_observations=s.get('consistent_observations',1),
            semantic_center_geometry_sequence=fix.get('geometry_source_sequence',fix['sequence']),
            visible_patch_overlap_m=s['visible_patch_overlap_m'],measured_points=s['measured_points'],
            target_extent=extent,
            semantic_confirmation_refreshed=False,free_space_authority=False)
        for name in ['qualified_outer_correspondence','correspondence_reference_sequence',
                'correspondence_reference_time_s','correspondence_plane_shift_m','correspondence_original_age_s']:
            if name in s:result[name]=s[name]
        return result
