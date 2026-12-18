"""RGB-D support-plane association constrained to measured finite extents."""
import math
from copy import deepcopy
import numpy as np
from .navigation import NativeTargetTracker
from rgbdnav.contracts import base_from_optical, pose_matrix, transform
from rgbdnav.targets import vertical_plane
from . import object_identity


def support_fit_settings(settings,complete_anchor):
    support=settings.get('support_surface_experiment',{})
    if support.get('enabled',False) and support.get('initial_anchor_only',False) and complete_anchor:
        # The established object/face identity still has its original spatial,
        # normal and fresh-depth checks. A partial close view may refresh it.
        result=dict(settings);result['support_surface_experiment']=dict(support,minimum_vertical_span_m=0.)
        return result
    return settings


def observed_extent_center(points,normal,center,settings):
    """Balance spatial samples before estimating a target's tangent centre.

    Pixel-density medians are biased toward a nearer visible edge. This is a
    semantic geometry estimate from measured target points, never free space.
    """
    points=np.asarray(points);center=np.asarray(center).copy()
    tangent=np.array([-normal[1],normal[0]])
    selected=points[abs(points[:,2]-center[2])<=settings.get('height_band_m',.04)]
    if len(selected)<20:return center,dict(method='median',reason='insufficient_surface_points')
    coordinates=np.column_stack((selected[:,:2]@tangent,selected[:,:2]@normal,selected[:,2]))
    origin=np.median(coordinates,axis=0)
    _,ids=np.unique(np.floor((coordinates-origin)/settings.get('voxel_m',.01)).astype(int),axis=0,return_index=True)
    if len(ids)<20:return center,dict(method='median',reason='insufficient_spatial_samples')
    low,high=np.quantile(coordinates[ids,0],settings.get('tangent_quantiles',[.02,.98]))
    correction=float((low+high)/2-center[:2]@tangent)
    if not .05<=high-low<=settings.get('maximum_tangent_span_m',1.) or abs(correction)>settings.get('maximum_correction_m',.10):
        return center,dict(method='median',reason='ambiguous_observed_extent')
    center[:2]+=tangent*correction
    return center,dict(method='spatially_balanced_observed_extent',tangent_correction_m=correction,
        tangent_interval_m=[float(low),float(high)],measured_points=len(points),spatial_samples=len(ids),
        object_completeness_guaranteed=False,free_space_authority=False)


def finite_surface(points, center, pose, category, docking, settings, fitted=None,diagnostics=None):
    def reject(reason):
        if diagnostics is not None:diagnostics.append(reason)
        return None
    points=np.asarray(points)
    if category=='board':
        # A lower brace/leg plane is not a measured operating tabletop edge.
        points=points[(points[:,2]>=center[2]-settings['board_edge_below_target_m']) &
                      (points[:,2]<=center[2]+.04)]
    plane=vertical_plane(points,docking) if fitted is None else fitted
    if plane is None:
        return reject('vertical_plane_unavailable')
    anchor,normal,quality=plane
    if np.linalg.norm(anchor[:2]-center[:2])>docking['max_target_surface_xy_m']:
        return reject('surface_too_far_from_target')
    if normal@(pose[:2]-anchor[:2])<0:
        normal=-normal
    distance=(points[:,:2]-anchor[:2])@normal
    inliers=points[abs(distance)<=docking['plane_tolerance_m']]
    support=settings.get('support_surface_experiment',{})
    if (support.get('enabled',False) and category=='board' and
            (len(inliers)==0 or np.ptp(inliers[:,2])<support.get('minimum_vertical_span_m',0.))):
        return reject('insufficient_vertical_support_span')
    if not len(inliers):return reject('no_plane_inliers')
    tangent=np.array([-normal[1],normal[0]])
    values=inliers[:,:2]@tangent
    low,high=np.quantile(values,[.02,.98])
    along=float(center[:2]@tangent)
    if high-low<settings['minimum_edge_extent_m']:
        return reject('insufficient_edge_extent')
    if not low-settings['edge_extent_tolerance_m']<=along<=high+settings['edge_extent_tolerance_m']:
        return reject('target_outside_finite_edge')
    # The classified object must be on or behind the observed outward surface.
    if normal@(center[:2]-anchor[:2])>settings['target_outside_support_tolerance_m']:
        return reject('target_in_front_of_support')
    projected=anchor.copy();projected[:2]=center[:2]-normal*(normal@(center[:2]-anchor[:2]))
    return dict(surface=projected,normal=normal,quality=quality,
                finite_edge_tangent_interval_m=[float(low),float(high)],
                surface_source_height_range_m=[float(inliers[:,2].min()),float(inliers[:,2].max())],
                finite_surface_validated=True)


class FiniteSurfaceTracker(NativeTargetTracker):
    def __init__(self,config,category,adapter):
        super().__init__(config,category,adapter)
        self.rejected_surface_candidates=0
        self.endpoint_obstacle_count=None
        self.rejected_identity_candidates=0
        self.last_identity_rejection=None
        self.association_diagnostics=None
        self.identity_landmarks=None

    def _reconfirm_known_faucet(self,frame,world,ids,pixels,record):
        """Associate a current component with a known sink and fresh outer edge.

        The initial basin/faucet pair is mandatory. The component never creates
        an object, renews its surface geometry, or supplies collision evidence.
        """
        s=self.config['development']['stage2_navigation'];fix=self.fix
        enabled=s.get('semantic_experiment',{}).get('sink_parts',{}).get('retain_known_faucet',False)
        source=self.identity_landmarks
        if (not enabled or self.category!='sink' or not self.complete_anchor or fix is None or
                not fix.get('known_sink_pair_source') or not fix.get('finite_surface_validated') or
                not 0<=frame.time_s-fix['time_s']<s['docking']['target_memory_s'] or source is None or
                source[0]!=frame.sequence or source[1]!=frame.time_s):return False
        observer=getattr(self,'current_support',None)
        refined=s.get('depth_v2',{}).get('staged_approach',{}).get('refined_target_approach',{})
        support=(None if observer is None else observer.association_geometry(fix)
            if refined.get('enabled',False) else observer.planning_geometry(fix))
        if support is None or support.get('geometry_kind')!='observed_outer_support':return False
        age=frame.time_s-support['time_s']
        retained=s.get('depth_v2',{}).get('staged_approach',{}).get('identity_with_retained_outer',{})
        qualified_retained=(retained.get('enabled',False) and
            support.get('retained_measured_geometry',False) and
            support.get('consistent_observations',0)>=retained['minimum_support_observations'] and
            0<=age<=retained['maximum_source_age_s'])
        if not (0<=age<=s['current_support_geometry']['maximum_age_s'] or qualified_retained):return False
        n=np.asarray(support['normal']);t=np.array([-n[1],n[0]]);surface=np.asarray(support['surface'])
        old_n=np.asarray(fix['normal']);old_t=np.array([-old_n[1],old_n[0]]);old_surface=np.asarray(fix['surface'])
        endpoints=np.asarray([old_surface[:2]+old_t*(v-old_surface[:2]@old_t)
            for v in fix['finite_edge_tangent_interval_m']])
        low,high=sorted((endpoints@t).tolist());edge=s['edge_extent_tolerance_m'];matches=[]
        for item in source[2]:
            mask=np.asarray(item['mask'],bool)
            if (item.get('label')!='faucet' or mask.shape!=frame.rgb.shape[:2] or mask.sum()<20 or
                    item['score']<self.config['perception']['threshold']):continue
            selected=ids[mask[pixels[:,1],pixels[:,0]]]
            if len(selected)<6:continue
            points=world[selected];center=np.median(points,axis=0);delta=center[:2]-surface[:2]
            along=points[:,:2]@t
            good=((np.linalg.norm(points[:,:2]-surface[:2],axis=1)<=self.config['docking']['max_target_surface_xy_m'])&
                ((points[:,:2]-surface[:2])@n<=s['target_outside_support_tolerance_m'])&
                (along>=low-edge)&(along<=high+edge))
            if (good.sum()<6 or good.mean()<.5 or np.linalg.norm(delta)>self.config['docking']['max_target_surface_xy_m'] or
                    delta@n>s['target_outside_support_tolerance_m'] or not low-edge<=center[:2]@t<=high+edge or
                    not .08<=center[2]-fix['center'][2]<=.65):continue
            matches.append((item,mask,dict(method='known_sink_current_faucet_and_outer_support_v1',
                prior_pair_source=deepcopy(fix['known_sink_pair_source']),
                semantic_source_sequence=frame.sequence,semantic_source_time_s=frame.time_s,
                support_source_sequence=support['sequence'],support_source_time_s=support['time_s'],
                measured_points=len(points),matched_points=int(good.sum()),visible_center=center.tolist(),
                geometry_refreshed=False,free_space_authority=False,
                support_observation_age_s=age,qualified_retained_support=bool(qualified_retained),
                support_consistent_observations=support.get('consistent_observations',1))))
        if len(matches)!=1:
            key='known_faucet_ambiguous' if len(matches)>1 else 'known_faucet_not_associated'
            record['reasons'][key]=record['reasons'].get(key,0)+1
            return False
        item,mask,evidence=matches[0];selected=deepcopy(fix)
        selected.update(sequence=frame.sequence,time_s=frame.time_s,score=float(item['score']),
            mask_center=float(np.nonzero(mask)[1].mean()/mask.shape[1]),
            geometry_reused=True,geometry_source_sequence=fix.get('geometry_source_sequence',fix['sequence']),
            geometry_source_time_s=fix.get('geometry_source_time_s',fix['time_s']),
            identity_only_current_depth=True,identity_current_depth=evidence,
            identity_evidence=evidence,surface_hypothesis_count=0)
        self.fix=selected;self.mask_center=selected['mask_center']
        self.observations.append((frame.sequence,frame.time_s));self.observations=self.observations[-10:]
        record.update(accepted=True,identity_confirmed=True,identity_refreshed_from_current_component=True,
            geometric_surface_refreshed=False,identity_current_depth=evidence)
        return True

    def _reconfirm_current_depth(self,candidates,frame,record):
        """Refresh an established object's identity, never its approach plane.

        A close view can expose a basin's curved/interior surface. Its current
        semantic depth still has to associate with the original finite face,
        using the same target-to-support distance and edge/height tolerances.
        This cannot establish an identity or supply a fresh docking surface.
        """
        s=self.config['development']['stage2_navigation']
        option=s.get('target_identity',{}).get('current_depth_reconfirmation',{})
        object_option=s.get('target_identity',{}).get('object_depth_reference',{})
        object_mode=object_option.get('enabled',False) and self.category in object_option['categories']
        if (not option.get('enabled',False) or (self.category not in option['categories'] and not object_mode) or
                not self.complete_anchor or self.fix is None or not self.fix.get('finite_surface_validated') or
                not 0<=frame.time_s-self.fix['time_s']<s['docking']['target_memory_s'] or
                frame.sequence<=self.fix['sequence'] or frame.time_s<=self.fix['time_s']):return False
        fix=self.fix;n=np.asarray(fix['normal']);t=np.array([-n[1],n[0]])
        surface=np.asarray(fix['surface']);low,high=fix['finite_edge_tangent_interval_m']
        zl,zh=fix['surface_source_height_range_m'];edge=s['edge_extent_tolerance_m']
        height=s['current_support_geometry']['height_tolerance_m'];distance=self.config['docking']['max_target_surface_xy_m']
        matched=[]
        for candidate in candidates:
            points=candidate['points'];center=np.median(points,axis=0)
            delta=points[:,:2]-surface[:2];along=points[:,:2]@t;signed=delta@n
            good=((np.linalg.norm(delta,axis=1)<=distance)&(signed<=s['target_outside_support_tolerance_m'])&
                (along>=low-edge)&(along<=high+edge))
            if object_mode:
                object_good=object_identity.match(points,fix,frame,object_option)
                if object_good is None:continue
                good &= object_good
            else:
                good &= (points[:,2]>=zl-height)&(points[:,2]<=zh+height)
            count=int(good.sum());fraction=float(np.mean(good))
            if count<20 or fraction<.5:continue
            if (np.linalg.norm(center[:2]-surface[:2])>distance or
                    n@(center[:2]-surface[:2])>s['target_outside_support_tolerance_m'] or
                    not low-edge<=center[:2]@t<=high+edge or
                    (not object_mode and not zl-height<=center[2]<=zh+height)):continue
            span=float(np.quantile(along[good],.98)-np.quantile(along[good],.02))
            if span<s['minimum_edge_extent_m']:continue
            matched.append((candidate,dict(measured_points=len(points),matched_points=count,
                matched_fraction=fraction,tangent_span_m=span,visible_center=center.tolist(),
                semantic_source_sequence=frame.sequence,semantic_source_time_s=frame.time_s,
                identity_reference_kind='measured_object_extent' if object_mode else 'retained_finite_support',
                object_reference_source_sequence=(fix['object_depth_reference']['source_sequence'] if object_mode else None),
                object_reference_source_time_s=(fix['object_depth_reference']['source_time_s'] if object_mode else None),
                geometry_refreshed=False,free_space_authority=False)))
        if len(matched)!=1:
            key='current_depth_identity_ambiguous' if len(matched)>1 else 'current_depth_identity_not_associated'
            record['reasons'][key]=record['reasons'].get(key,0)+1
            return False
        candidate,evidence=matched[0];detection=candidate['detection'];mask=candidate['mask']
        selected=deepcopy(fix)
        selected.update(sequence=frame.sequence,time_s=frame.time_s,score=float(detection['score']),
            mask_center=float(np.nonzero(mask)[1].mean()/mask.shape[1]),cropped=candidate['cropped'],
            geometry_reused=True,geometry_source_sequence=fix.get('geometry_source_sequence',fix['sequence']),
            geometry_source_time_s=fix.get('geometry_source_time_s',fix['time_s']),
            identity_only_current_depth=True,identity_current_depth=evidence,
            identity_evidence=detection.get('identity_evidence'),surface_hypothesis_count=0)
        self.observations.append((frame.sequence,frame.time_s));self.observations=self.observations[-10:]
        self.fix=selected;self.mask_center=selected['mask_center']
        record.update(accepted=True,identity_confirmed=True,identity_refreshed_from_current_depth=True,
            geometric_surface_refreshed=False,identity_current_depth=evidence)
        return True

    def _select_surface_option(self,options,frame):
        identity=self.config['development']['stage2_navigation'].get('target_identity',{})
        memory=self.config['development']['stage2_navigation']['docking']['target_memory_s']
        locked=(identity.get('retain_confirmed_identity',False) and self.complete_anchor and
                self.fix is not None and 0<=frame.time_s-self.fix['time_s']<memory)
        support=self.config['development']['stage2_navigation'].get('support_surface_experiment',{})
        if (locked and not identity.get('independent_of_endpoint',False) and
                support.get('enabled',False) and support.get('defer_occupied_surface_anchor',False) and
                self.category=='board' and self.endpoint_obstacle_count is not None):
            front=max(b['center'][0]+b['size'][0]/2 for b in self.config['robot']['collision_boxes_base'])
            normal=self.fix['normal'];xy=self.fix['surface'][:2]+normal*(front+
                self.config['development']['station_standoff_from_measured_surface_m'][self.category])
            current_count=self.endpoint_obstacle_count(np.array([*xy,math.atan2(-normal[1],-normal[0])]))
            if current_count:
                # Release the approach face, retaining the measured object
                # association. A new face still needs normal confirmation.
                options=[o for o in options if np.linalg.norm(o['center'][:2]-self.fix['center'][:2])<=.3]
                self.complete_anchor=False;self.observations=[];locked=False
        if locked:
            associated=[option for option in options if
                np.linalg.norm(option['center'][:2]-self.fix['center'][:2])<=.3 and
                option['normal']@self.fix['normal']>=math.cos(math.radians(25))]
            rejected=len(options)-len(associated)
            self.rejected_identity_candidates+=rejected
            if rejected:
                self.last_identity_rejection=dict(sequence=int(frame.sequence),time_s=float(frame.time_s),
                    rejected_candidates=rejected,retained_source_sequence=int(self.fix['sequence']),
                    retained_source_time_s=float(self.fix['time_s']),confirmation_refreshed=False)
            options=associated
        if not options:
            # Preserve the measured identity, original age and confirmation
            # frames. A high-quality plane on another object is not this track.
            return None
        def ranking(option):
            distance=self.config['robot']['footprint_xy_m'][2]+self.config['development']['station_standoff_from_measured_surface_m'][self.category]
            goal=np.array([*(option['surface'][:2]+option['normal']*distance),
                           math.atan2(-option['normal'][1],-option['normal'][0])])
            count=self.endpoint_obstacle_count(goal) if self.endpoint_obstacle_count else 0
            option['endpoint_occupied_voxels_at_observation']=count
            return (count==0,option['score']*option['quality'])
        return max(options,key=ranking)

    def update_native(self,frame,pose,detections):
        if frame.sequence<=self.last_sequence:
            raise ValueError('Repeated target frame')
        self.last_sequence=frame.sequence
        _,cloud,_,_,_,uv,inside=self.adapter.project(frame)
        ids=np.flatnonzero(inside);pixels=np.rint(uv[inside]).astype(int)
        world=transform(cloud,pose_matrix(pose)@base_from_optical(self.config['camera']))
        options=[];identity_candidates=[];settings=self.config['development']['stage2_navigation']
        priority=settings.get('depth_v2',{}).get('staged_approach',{}).get('qualified_identity_priority',{})
        reference=getattr(self,'precision_reference',None)
        identity_only=bool(priority.get('enabled',False) and self.category in priority['categories'] and
            reference is not None and reference.ever_qualified and self.complete_anchor and self.fix is not None)
        diagnostics=settings.get('target_association_diagnostics',False)
        record=dict(sequence=int(frame.sequence),time_s=float(frame.time_s),category=self.category,
            detections=len(detections),reasons={},depth_associations=[],surface_hypotheses=0,
            accepted=False,free_space_authority=False)
        if diagnostics:self.association_diagnostics=record
        def reject(reason):
            record['reasons'][reason]=record['reasons'].get(reason,0)+1
        if not detections:reject('no_target_detection')
        fit_settings=support_fit_settings(settings,self.complete_anchor)
        for detection in detections:
            mask=np.asarray(detection['mask'],bool)
            if mask.shape!=frame.rgb.shape[:2] or mask.sum()<self.config['perception']['min_mask_pixels'] or detection['score']<self.config['perception']['threshold']:
                reject('invalid_mask_or_below_threshold')
                continue
            selected=ids[mask[pixels[:,1],pixels[:,0]]]
            crop=dict(top=bool(mask[0].any()),bottom=bool(mask[-1].any()),
                left=bool(mask[:,0].any()),right=bool(mask[:,-1].any()))
            record['depth_associations'].append(dict(mask_pixels=int(mask.sum()),
                depth_points=len(selected),crop=crop,surfaces=len(detection.get('surfaces',[]))))
            if len(selected)<20:
                reject('insufficient_target_depth')
                continue
            center=np.median(world[selected],axis=0)
            identity=detection.get('identity_evidence')
            if identity is not None:
                part=np.asarray(detection.get('identity_part_mask',[]),bool)
                enabled=settings.get('semantic_experiment',{}).get('sink_parts',{}).get('enabled',False)
                if (self.category!='sink' or not enabled or identity.get('method')!='sink_faucet_basin_pair_v1'
                        or part.shape!=mask.shape):
                    reject('unverified_composed_target');continue
                part_ids=ids[part[pixels[:,1],pixels[:,0]]]
                if len(part_ids)<6:
                    reject('insufficient_faucet_depth');continue
                part_center=np.median(world[part_ids],axis=0)
                horizontal=float(np.linalg.norm(part_center[:2]-center[:2]));height=float(part_center[2]-center[2])
                record['depth_associations'][-1]['identity_parts']=dict(identity,
                    faucet_depth_points=len(part_ids),horizontal_separation_m=horizontal,height_difference_m=height)
                if not (horizontal<=.6 and .08<=height<=.65):
                    reject('sink_parts_depth_mismatch');continue
            cropped=any(crop.values())
            if settings.get('target_identity',{}).get('current_depth_reconfirmation',{}).get('enabled',False):
                identity_candidates.append(dict(points=world[selected],detection=detection,mask=mask,cropped=cropped))
            if identity_only:
                # Metric geometry is already independently qualified from the
                # outer cloud and basin extent. A new interior/curved semantic
                # plane must not replace its coordinate frame in one image.
                continue
            # A tall refrigerator may extend above a fixed camera. Its top
            # is not needed for a measured horizontal facade/approach pose.
            # Both lateral edges and the bottom must remain in the image;
            # all existing finite-surface and multi-source checks still apply.
            top_only=(crop['top'] and not any(crop[k] for k in ('bottom','left','right')) and
                self.category in settings.get('target_identity',{}).get('initial_top_crop_categories',[]))
            if not detection.get('surfaces'):reject('no_support_detection')
            for surface in detection.get('surfaces',[]):
                support=np.asarray(surface['mask'],bool)
                if support.shape!=mask.shape or surface['score']<self.config['perception']['threshold']:
                    reject('invalid_support_mask_or_score')
                    continue
                take=ids[support[pixels[:,1],pixels[:,0]]]
                working=world[take]
                if self.category=='board':
                    working=working[(working[:,2]>=center[2]-settings['board_edge_below_target_m']) &
                                    (working[:,2]<=center[2]+.04)]
                # One table instance may expose more than one face. Keep
                # measured alternatives rather than extrapolate a blocked face.
                for _ in range(settings['maximum_surface_hypotheses']):
                    fitted=vertical_plane(working,self.config['docking'])
                    if fitted is None:
                        reject('vertical_plane_unavailable')
                        break
                    geometry=settings.get('target_geometry',{})
                    option_center=center
                    target_geometry=None
                    if geometry.get('enabled',False) and self.category in geometry.get('extent_center_categories',['board']) and not cropped:
                        option_center,target_geometry=observed_extent_center(world[selected],fitted[1],center,geometry)
                    reasons=[]
                    result=finite_surface(working,option_center,pose,self.category,self.config['docking'],fit_settings,fitted,reasons)
                    if result is None:
                        self.rejected_surface_candidates+=1
                        for reason in reasons:reject(reason)
                    else:
                        option=dict(result,center=option_center,score=float(detection['score']),
                            mask_center=float(np.nonzero(mask)[1].mean()/mask.shape[1]),cropped=cropped,
                            initial_crop_acceptable=bool(not cropped or top_only),crop_edges=crop)
                        reference=settings.get('target_identity',{}).get('object_depth_reference',{})
                        if reference.get('enabled',False) and self.category in reference['categories'] and not cropped:
                            option['object_depth_reference']=object_identity.capture(world[selected],option,frame,reference)
                        if identity is not None:option['identity_evidence']=identity
                        if geometry.get('enabled',False):option['target_geometry']=target_geometry
                        options.append(option)
                    anchor,normal,_=fitted
                    working=working[abs((working[:,:2]-anchor[:2])@normal)>self.config['docking']['plane_tolerance_m']*1.5]
        if identity_only:
            record.update(qualified_identity_priority=True,
                preserved_geometry_source_sequence=self.fix.get('geometry_source_sequence',self.fix['sequence']),
                semantic_plane_fitting_skipped=True)
            if not self._reconfirm_current_depth(identity_candidates,frame,record):
                if not self._reconfirm_known_faucet(frame,world,ids,pixels,record):
                    reject('qualified_identity_not_associated')
            return
        if not options:
            if not self._reconfirm_current_depth(identity_candidates,frame,record):
                self._reconfirm_known_faucet(frame,world,ids,pixels,record)
            return
        record['surface_hypotheses']=len(options)
        selected=self._select_surface_option(options,frame)
        if selected is None:
            reject('identity_association_failed')
            if not self._reconfirm_current_depth(identity_candidates,frame,record):
                self._reconfirm_known_faucet(frame,world,ids,pixels,record)
            return
        selected['surface_hypothesis_count']=len(options)
        if settings.get('target_identity',{}).get('current_depth_reconfirmation',{}).get('enabled',False):
            selected.update(identity_only_current_depth=False,identity_current_depth=None,
                identity_evidence=selected.get('identity_evidence'))
        if not selected['initial_crop_acceptable'] and not self.complete_anchor:
            reject('initial_target_crop_not_accepted')
            return
        if self.fix is not None:
            associated=(np.linalg.norm(selected['center'][:2]-self.fix['center'][:2])<=.3 and
                        selected['normal']@self.fix['normal']>=math.cos(math.radians(25)))
            if not associated:
                if selected['cropped']:
                    reject('cropped_target_cannot_switch_identity')
                    return
                self.observations=[];self.complete_anchor=False
            elif selected['cropped']:
                for name in ['center','surface','normal','finite_edge_tangent_interval_m','surface_source_height_range_m']:
                    selected[name]=self.fix[name].copy()
                if 'object_depth_reference' in self.fix:
                    selected['object_depth_reference']=deepcopy(self.fix['object_depth_reference'])
                if settings.get('target_geometry',{}).get('enabled',False):
                    selected.update(geometry_reused=True,
                        geometry_source_sequence=self.fix.get('geometry_source_sequence',self.fix['sequence']),
                        geometry_source_time_s=self.fix.get('geometry_source_time_s',self.fix['time_s']))
            if associated and self.fix.get('known_sink_pair_source'):
                selected['known_sink_pair_source']=deepcopy(self.fix['known_sink_pair_source'])
        if (self.category=='sink' and settings.get('semantic_experiment',{}).get('sink_parts',{}).get('retain_known_faucet',False)
                and (selected.get('identity_evidence') or {}).get('method')=='sink_faucet_basin_pair_v1'):
            selected['known_sink_pair_source']=dict(sequence=frame.sequence,time_s=frame.time_s,
                evidence=deepcopy(selected['identity_evidence']))
        if settings.get('target_geometry',{}).get('enabled',False) and not selected.get('geometry_reused',False):
            selected.update(geometry_reused=False,geometry_source_sequence=frame.sequence,geometry_source_time_s=frame.time_s)
        self.observations.append((frame.sequence,frame.time_s));self.observations=self.observations[-10:]
        self.fix=dict(selected,time_s=frame.time_s,sequence=frame.sequence)
        self.mask_center=selected['mask_center']
        support=settings.get('support_surface_experiment',{})
        independent=settings.get('target_identity',{}).get('independent_of_endpoint',False)
        blocked_anchor=(not independent and support.get('enabled',False) and support.get('defer_occupied_surface_anchor',False) and
                        self.category=='board' and selected.get('endpoint_occupied_voxels_at_observation',0)>0)
        if blocked_anchor:self.complete_anchor=False
        if selected['initial_crop_acceptable'] and self.confirmed(frame.time_s) and not blocked_anchor:
            self.complete_anchor=True
        record.update(accepted=True,identity_confirmed=bool(self.complete_anchor),
            accepted_top_crop=bool(selected['cropped'] and selected['initial_crop_acceptable']))
