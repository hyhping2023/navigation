"""Opt-in bridge. Shadow results carry no motion authority or free-map writes."""
import hashlib
import json
import math
from time import perf_counter
from collections import OrderedDict
from dataclasses import replace
import numpy as np
from femto_dev.stage2_body import LayeredBodyChecker
from .body_model import BodyModel,vertical_padding_from_config
from .contracts import Query,State,Version
from .layered_map import Snapshot,LayeredMap


class DepthV2Checker(LayeredBodyChecker):
    def __init__(self,grid,settings,extra_xy=0.,base_index=None):
        super().__init__(grid)
        self.v2=settings;self.mode=settings['backend_mode']
        if self.mode not in ('off','shadow','layered_search','full'):
            raise ValueError('Unknown depth-v2 backend mode')
        if not settings.get('require_full_padded_height',True):
            raise ValueError('Depth v2 cannot clip away required body height')
        self.physical_boxes=grid.config['robot']['collision_boxes_base']
        self.extra_xy=float(extra_xy);self.base_index=base_index
        if not np.isfinite(self.extra_xy) or self.extra_xy<0:raise ValueError('Invalid sweep envelope')
        self.boxes=[dict(b, size=[b['size'][0]+2*self.extra_xy,b['size'][1]+2*self.extra_xy,b['size'][2]])
                    for b in self.physical_boxes]
        self.body=BodyModel(self.boxes,grid.config['robot']['obstacle_margin_m'],vertical_padding_from_config(grid.config))
        self.optimization=settings.get('navigation_optimization',{})
        self.layers=LayeredMap(self.body,settings.get('heading_bins',64),
            incremental_slices=self.optimization.get('incremental_slice_heading_fields',False),
            eager_heading_masks=self.optimization.get('eager_heading_masks',True))
        self.sync_key=None;self.shadow_disagreements=0;self.shadow_checks=0
        self.build_wall_s=0.;self.query_wall_s=0.;self.legacy_wall_s=0.
        self.fast_certificates=0;self.exact_fallbacks=0
        self.last_v2_query=None
        self.expanded=OrderedDict();self.continuous_motions=0;self.continuous_leases=0
        self.calibration=hashlib.sha256(json.dumps(grid.camera,sort_keys=True).encode()).hexdigest()
        self.traversability=settings.get('traversability',{})
        self.refinement_enabled=bool(self.traversability.get('enabled',False))
        if self.refinement_enabled:
            from .traversability import RequiredVolumeAssessment
            self.required=RequiredVolumeAssessment(self)
            from .volume_cover import DirectVolumeCover
            self.direct_cover=DirectVolumeCover(self) if settings.get('direct_required_volume_cover',False) else None

    def sync(self):
        g=self.grid
        if not math.isfinite(g.time):return
        key=(g.geometry_epoch,g.revision,getattr(g,'evidence_revision',0),g.time,g.pose_budget,self.body.signature)
        if key==self.sync_key:return
        began=perf_counter()
        if self.base_index is not None:
            self.base_index.sync()
            base=self.base_index.layers.snapshot
            if base is None:return
            self.layers.update(replace(base,version=replace(base.version,body=self.body.signature)))
            self.sync_key=key;self.build_wall_s+=perf_counter()-began;return
        # This index uses only already materialized full-voxel proofs. Lazy
        # historical/clipped proofs remain on-demand exact fallbacks. Pending
        # is not falsely declared physically unobserved or newly free.
        free=g.free_voxels()
        recent=g.free_at.astype(float)+g.p['free_age_s']
        policy=g.dev
        # .0016 bounds the existing nominal budget growth for v<=.12,w<=.4;
        # stationary startup .6rad/s contributes only .0006 per second.
        rate=.12*.01+.4*.001
        static=np.minimum(g.free_at.astype(float)+policy['static_memory_max_s'],
                          g.time+(g.source_budget.astype(float)+policy['static_pose_budget_m']-g.pose_budget)/rate)
        static=np.where(g.seen>=policy['static_min_observations'],static,-np.inf)
        deadline=np.where(free,np.maximum(recent,static),-np.inf)
        pending=(~(free|g.occupied) if getattr(g,'lazy_history_active',False) and not self.refinement_enabled
                 else np.zeros_like(free))
        version=Version(g.geometry_epoch,g.revision,self.calibration,self.body.signature,
                        evidence=getattr(g,'evidence_revision',0))
        snapshot=Snapshot.create(g.occupied,free,(*g.origin,g.p['z_min_m']),
                                  (g.resolution,g.resolution,g.z_resolution),g.time,
                                  max(g.time,float(deadline.max())),version,pending,deadline)
        if getattr(g,'ray_free',None) is not None:
            coverage=g.ray_free.project(g,self.body)
            horizon=max([g.time]+[float(p['free_until'].max()) for p in coverage])
            snapshot=replace(snapshot,height_free=coverage,valid_until_s=max(snapshot.valid_until_s,horizon))
        if getattr(g,'height_slices',None) is not None:
            projections=tuple(g.height_slices.project(*self.body.z_bounds(b),g.occupied) for b in self.body.boxes)
            snapshot=replace(snapshot,height_slices=projections)
        self.layers.update(snapshot);self.sync_key=key
        self.build_wall_s+=perf_counter()-began

    def assess(self,pose,refine=True,evaluation_time_s=None,evaluation_budget_m=None):
        if self.mode=='off':return super().assess(pose,refine,evaluation_time_s,evaluation_budget_m)
        if (not refine and self.mode=='full' and self.refinement_enabled and
                self.optimization.get('occupancy_only_unexpanded_endpoints',False)):
            return self.occupancy_screen(pose)
        verified=self._verified_start_report(pose,evaluation_time_s,evaluation_budget_m)
        if verified is not None:
            self.last_report=verified;self.last_reason=verified['reason'];return verified
        if refine and self.mode=='full' and getattr(self,'direct_cover',None) is not None:
            blocker=self.required.reject_if_occupied(pose,evaluation_time_s,evaluation_budget_m)
            if blocker is None and self._indices(pose)[0] is not None:
                quick=self._ray_layer_report(pose,evaluation_time_s,evaluation_budget_m)
                if quick is not None:return quick
                covered=self.direct_cover.assess(pose,evaluation_time_s,evaluation_budget_m)
                if covered['valid']:
                    self.last_report=covered;self.last_reason=covered['reason'];return covered
        if self.refinement_enabled and (evaluation_time_s is not None and
                (not math.isfinite(evaluation_time_s) or evaluation_time_s<self.grid.time) or
                evaluation_budget_m is not None and
                (not math.isfinite(evaluation_budget_m) or evaluation_budget_m<self.grid.pose_budget-1e-12)):
            raise ValueError('Invalid current/future evidence horizon')
        self.sync();began=perf_counter()
        query=self.layers.check_body(pose,evaluation_time_s)
        self.query_wall_s+=perf_counter()-began;self.last_v2_query=query
        if self.mode=='shadow':
            began=perf_counter();report=super().assess(pose,refine,evaluation_time_s,evaluation_budget_m)
            self.legacy_wall_s+=perf_counter()-began;self.shadow_checks+=1
            self.shadow_disagreements+=int(query.valid!=report['valid'])
            return report
        height_audit=self.body.audit_height(self.grid.p['z_min_m'],
            self.grid.p['z_min_m']+len(self.grid.z)*self.grid.z_resolution)
        if not height_audit['full_padded_volume_covered']:
            query=Query(State.OUT_OF_MAP,'v2_full_padded_height_out_of_map')
            self.last_v2_query=query
        if query.state==State.OUT_OF_MAP:
            report=query.report();report['map_revision']=self.grid.revision
        elif query.valid and (evaluation_budget_m is None or
                evaluation_budget_m<=self.grid.pose_budget+
                max(0.,(self.grid.time if evaluation_time_s is None else evaluation_time_s)-self.grid.time)*(.12*.01+.4*.001)+1e-12):
            self.fast_certificates+=1;report=query.report()
        else:
            # Only original complete-volume proofs can resolve a pending
            # or conservative coarse rejection. Original occupied veto stays.
            self.exact_fallbacks+=1
            if self.refinement_enabled:
                report=self.required.assess(pose,refine,evaluation_time_s,evaluation_budget_m)
                self.sync()
                self.last_v2_query=Query(State(report['v2_state']),report['reason'],version=self.layers.snapshot.version)
            else:
                report=super().assess(pose,refine,evaluation_time_s,evaluation_budget_m)
        self.last_report=report;self.last_reason=report['reason']
        if self.refinement_enabled:report['query_pose_se2']=np.asarray(pose,float).tolist()
        return report

    def diagnostic(self,report=None,limit=96):
        report=self.last_report if report is None else report
        result=super().diagnostic(report,limit)
        if report is not None:
            for key in ('v2_state','evidence_revision','required_volume_audit','first_blocker',
                        'refinement_counts','proof_cache','query_wall_s','coarse_overlap_only_count',
                        'assessment_complete','assessment_mode','occupied_parts_checked',
                        'occupied_parts_total','unchecked_parts_not_classified'):
                if key in report:result[key]=report[key]
        return result

    def assess_execution(self,pose,refine=True,evaluation_time_s=None,evaluation_budget_m=None):
        """An incomplete negative answer cannot become an observation-gap map."""
        verified=self._verified_start_report(pose,evaluation_time_s,evaluation_budget_m)
        if verified is not None:
            self.last_report=verified;self.last_reason=verified['reason'];return verified
        if self.mode=='full' and getattr(self,'direct_cover',None) is not None:
            report=self.required.reject_if_occupied(pose,evaluation_time_s,evaluation_budget_m)
            if report is None and self._indices(pose)[0] is not None:
                quick=self._ray_layer_report(pose,evaluation_time_s,evaluation_budget_m)
                if quick is not None:return quick
                report=self.direct_cover.assess(pose,evaluation_time_s,evaluation_budget_m)
            if report is not None:
                self.last_report=report;self.last_reason=report['reason'];return report
        if (self.mode=='full' and self.refinement_enabled and
                self.optimization.get('reject_before_free_proofs',False)):
            report=self.required.reject_if_occupied(pose,evaluation_time_s,evaluation_budget_m)
            if report is not None:
                self.last_report=report;self.last_reason=report['reason']
                return report
        return self.assess(pose,refine,evaluation_time_s,evaluation_budget_m)

    def _ray_layer_report(self,pose,stamp,budget):
        if self.mode!='full' or getattr(self.grid,'ray_free',None) is None:return None
        g=self.grid
        stamp=g.time if stamp is None else float(stamp)
        budget=g.pose_budget if budget is None else float(budget)
        if not np.isfinite([stamp,budget]).all() or stamp<g.time or budget<g.pose_budget-1e-12:
            raise ValueError('Current or future evidence horizon required')
        if budget>g.pose_budget+max(0.,stamp-g.time)*(.12*.01+.4*.001)+1e-12:return None
        coverage=g.ray_free.project(g,self.body)
        coarse=None
        for box,p in zip(self.body.boxes,coverage):
            if (p['free_until']>=stamp).any():continue
            if coarse is None:coarse=g.free_voxels()
            z0,z1=self.body.z_bounds(box)
            selected=(g.z+g.z_resolution/2>=z0)&(g.z-g.z_resolution/2<=z1)
            if not coarse[:,:,selected].all(2).any():return None
        self.sync();query=self.layers.try_certify_body(pose,stamp)
        if query is None:return None
        self.fast_certificates+=1;self.last_v2_query=query
        report=query.report()
        report.update(reason='v2_ray_free_layered_body_certified',map_revision=g.revision,
            evidence_revision=g.evidence_revision,query_pose_se2=np.asarray(pose,float).tolist(),
            assessment_complete=True,assessment_mode='complete_exact_height_layer_cover',prior_written_to_map=False)
        self.last_report=report;self.last_reason=report['reason']
        return report

    def _verified_start_report(self,pose,stamp,budget):
        from .start_certificate import contains,certificate,complete_nominal_empty
        record=certificate(self.grid.config)
        if self.mode!='full' or not self.refinement_enabled or record is None:return None
        pose=np.asarray(pose,float)
        if pose.shape!=(3,) or not np.isfinite(pose).all():raise ValueError('Finite body pose required')
        c,s=np.cos(pose[2]),np.sin(pose[2]);rotation=np.array([[c,-s],[s,c]])
        for box in self.body.boxes:
            center=np.asarray(box.center);half=np.asarray(box.size)/2+self.body.margin
            xy=(center[:2]+np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*half[:2])@rotation.T+pose[:2]
            vertices=np.array([[*p,z] for p in xy for z in self.body.z_bounds(box)])
            if not contains(self.grid.config,vertices,self.anchor):return None
            if not self.grid.inside(self.grid.cells(xy)).all():return None
        # The independent certificate supplies empty space, but nominal hits
        # and missing persistent-obstacle details still veto every pose.
        if not complete_nominal_empty(self.grid,self.anchor):
            if self.required.reject_if_occupied(pose,stamp,budget) is not None:return None
        else:
            stamp=self.grid.time if stamp is None else float(stamp)
            budget=self.grid.pose_budget if budget is None else float(budget)
            if not np.isfinite([stamp,budget]).all() or stamp<self.grid.time or budget<self.grid.pose_budget-1e-12:
                raise ValueError('Current or future evidence horizon required')
        return dict(valid=True,reason='v2_verified_fixed_start_complete_body',v2_state=State.FREE.value,
            missing_xyz=np.empty((0,3)),occupied_xyz=np.empty((0,3)),
            map_revision=self.grid.revision,evidence_revision=getattr(self.grid,'evidence_revision',0),
            query_pose_se2=pose.tolist(),assessment_complete=True,assessment_mode='verified_start_complete_body',
            fixed_start_receipt_sha256=record['setup_receipt_sha256'],prior_written_to_map=False)

    def occupancy_screen(self,pose):
        if self._indices(pose)[0] is None:
            return dict(valid=False,reason='map_boundary',v2_state=State.OUT_OF_MAP.value,
                        occupied_xyz=np.empty((0,3)),missing_xyz=np.empty((0,3)),assessment_complete=True)
        report=self.required.reject_if_occupied(pose,None,None)
        if report is not None:return report
        return dict(valid=False,reason='occupancy_screen_only_no_free_certificate',
            occupied_xyz=np.empty((0,3)),missing_xyz=np.empty((0,3)),
            assessment_complete=False,motion_authority=False)

    def batch_envelope_cover(self,poses,stamp,budget):
        """Accept only a proved superset of every supplied expanded body.

        A failed or unobserved envelope gives no verdict about individual
        poses. Callers fall back to all original pose/braking checks.
        """
        if not self.v2.get('batch_native_body_envelopes',False) or getattr(self,'direct_cover',None) is None:return False
        poses=np.asarray(poses,float).reshape(-1,3);g=self.grid
        if not len(poses) or not np.isfinite(poses).all() or not np.isfinite([stamp,budget]).all() or stamp<g.time or budget<g.pose_budget-1e-12:return False
        from .volume_cover import box_polygon
        from .start_certificate import contains,complete_nominal_empty
        definitions=[];boxes=[];indices=[];inside_start=True
        margin=g.config['robot']['obstacle_margin_m']
        reference=poses[0] if self.v2.get('oriented_native_batch_envelopes',False) else np.zeros(3)
        c,s=np.cos(reference[2]),np.sin(reference[2]);rotation=np.array([[c,-s],[s,c]])
        for box in self.body.boxes:
            corners=np.concatenate([box_polygon(box.center,box.size,q,self.body.margin) for q in poses])
            local=(corners-reference[:2])@rotation
            low,high=np.nextafter(local.min(0),-np.inf),np.nextafter(local.max(0),np.inf);z0,z1=self.body.z_bounds(box)
            polygon=np.array([[low[0],low[1]],[high[0],low[1]],[high[0],high[1]],[low[0],high[1]]])@rotation.T+reference[:2]
            vertices=np.array([[*p,z] for p in polygon for z in [z0,z1]])
            # A rotation's AABB adds corners never occupied by any body.
            # The fixed certificate may instead cover every actual corner
            # of every supplied expanded body; convexity covers their faces.
            actual_vertices=np.array([[*p,z] for p in corners for z in [z0,z1]])
            inside_start&=contains(g.config,actual_vertices,self.anchor)
            definitions.append((box.name,z0,z1,polygon))
            a,b=g.cells(polygon.min(0)),g.cells(polygon.max(0))
            if not g.inside(np.array([a,b])).all():return False
            levels=np.flatnonzero((g.z+g.z_resolution/2>z0)&(g.z-g.z_resolution/2<z1))
            xx,yy,zz=np.meshgrid(np.arange(a[0],b[0]+1),np.arange(a[1],b[1]+1),levels,indexing='ij')
            indices.append(np.column_stack((xx.ravel(),yy.ravel(),zz.ravel())))
            boxes.append(dict(name=box.name,center=[*(low+high)/2,(z0+z1)/2],
                size=[*(high-low-2*margin),z1-z0]))
        if inside_start and complete_nominal_empty(g,self.anchor):
            report=dict(valid=True,reason='v2_verified_start_covers_complete_native_batch',v2_state=State.FREE.value,
                missing_xyz=np.empty((0,3)),occupied_xyz=np.empty((0,3)),assessment_complete=True,
                map_revision=g.revision,query_pose_se2=poses[0].tolist())
        else:
            from types import SimpleNamespace
            from .traversability import RequiredVolumeAssessment
            all_indices=np.unique(np.vstack(indices),axis=0)
            proxy=SimpleNamespace(grid=g,boxes=boxes,anchor=self.anchor,traversability=self.traversability,base_index=self,
                                  _indices=lambda pose:(all_indices,np.eye(2)))
            probe=RequiredVolumeAssessment(proxy)
            if probe.reject_if_occupied(reference,stamp,budget) is not None:return False
            report=self.direct_cover.assess(poses[0],stamp,budget,world_prisms=definitions)
            if not report['valid']:return False
        report.update(assessment_mode='complete_native_batch_envelope_cover',batch_pose_count=len(poses),
                      every_supplied_expanded_body_covered=True,geometry_epoch=g.geometry_epoch,
                      batch_cover_orientation_rad=float(reference[2]),
                      evidence_evaluated_at_s=stamp,evidence_evaluated_budget_m=budget)
        self.last_report=report;self.last_reason=report['reason'];return True

    def _prior(self,points,half,pose=None):
        result=super()._prior(points,half,pose)
        if self.mode not in ('off','shadow'):
            low,high=self.grid.config['development']['stage2_navigation']['start_prior_z_bounds_m']
            result&=(points[:,2]-half[2]>=low-1e-10)&(points[:,2]+half[2]<=high+1e-10)
        return result

    def _with_extra(self,extra):
        key=float(extra)
        if key not in self.expanded:
            self.expanded[key]=DepthV2Checker(self.grid,self.v2,self.extra_xy+extra,self)
            while len(self.expanded)>4:self.expanded.popitem(last=False)
        self.expanded.move_to_end(key);active=self.expanded[key]
        active.anchor=None if self.anchor is None else np.asarray(self.anchor).copy()
        return active

    def motion(self,pose,command,duration,details=False,evaluation_time_s=None):
        if self.mode in ('off','shadow'):
            return super().motion(pose,command,duration,details)
        from rgbdnav.planning import advance
        command=np.asarray(command,float);pose=np.asarray(pose,float)
        if (command.shape!=(2,) or pose.shape!=(3,) or
                not np.isfinite([*command,*pose,duration]).all() or command[0]<0 or duration<0):
            raise ValueError('Finite forward swept motion required')
        p=self.grid.config['development']['stage2_navigation']['search']
        count=max(1,int(math.ceil(abs(command[0])*duration/p['sweep_translation_step_m'])),
                  int(math.ceil(abs(command[1])*duration/p['sweep_yaw_step_rad'])))
        extra=(abs(command[0])+self.body.radius*abs(command[1]))*(duration/count)/2
        active=self._with_extra(extra);self.continuous_motions+=1
        if self.v2.get('batch_native_body_envelopes',False):
            stamp=self.grid.time+duration if evaluation_time_s is None else evaluation_time_s
            budget=self.grid.pose_budget+max(0.,stamp-self.grid.time)*(.12*.01+.4*.001)
            poses=[advance(pose,command,t) for t in np.linspace(0.,duration,count+1)]
            if active.batch_envelope_cover(poses,stamp,budget):
                self.last_report=active.last_report;self.last_reason=active.last_reason
                return (True,None) if details else True
        for t in np.linspace(0.,duration,count+1):
            stamp=self.grid.time+t if evaluation_time_s is None else evaluation_time_s
            budget=self.grid.pose_budget+max(0.,stamp-self.grid.time)*(.12*.01+.4*.001)
            report=active.assess_execution(advance(pose,command,t),evaluation_time_s=stamp,evaluation_budget_m=budget)
            if not report['valid']:
                self.last_report=dict(report,time_into_motion_s=float(t));self.last_reason=report['reason']
                return (False,self.last_report) if details else False
        self.last_report=report;self.last_reason=report['reason']
        return (True,None) if details else True

    def certify_native_lease(self,pose,previous,requested):
        from femto_dev.stage2_horizon import horizon_leased_motion_safe
        if self.v2.get('fail_fast_native_certification',False):
            from .lease_verification import certify_native_lease as horizon_leased_motion_safe
        previous=np.asarray(previous,float);requested=np.asarray(requested,float)
        if (previous.shape!=(2,) or requested.shape!=(2,) or
                not np.isfinite([previous,requested]).all() or requested[0]<0 or
                requested[0]>.12 or abs(requested[1])>.6 or
                abs(previous[0])>.12 or abs(previous[1])>.6):return False
        hz=self.grid.config['execution']['control_hz']
        extra=(.12+self.body.radius*.6)/(2*hz)
        active=self._with_extra(extra);self.continuous_leases+=1
        valid=horizon_leased_motion_safe(active,pose,previous,requested)
        self.last_reason='v2_continuous_lease_and_all_brakes_certified' if valid else active.last_reason
        self.last_report=active.last_report
        return bool(valid)

    def stats(self):
        audit=self.body.audit_height(self.grid.p['z_min_m'],self.grid.p['z_min_m']+len(self.grid.z)*self.grid.z_resolution)
        return dict(backend_mode=self.mode,shadow_motion_authority=False,
                    full_geometry_audit=audit,layer_queries=self.layers.stats(),
                    shadow_queries=self.shadow_checks,shadow_disagreements=self.shadow_disagreements,
                    build_wall_s=self.build_wall_s,query_wall_s=self.query_wall_s,
                    legacy_query_wall_s=self.legacy_wall_s,fast_certificates=self.fast_certificates,
                    exact_fallbacks=self.exact_fallbacks,
                    latest_state=None if self.last_v2_query is None else self.last_v2_query.state.value,
                    continuous_motions=self.continuous_motions,continuous_leases=self.continuous_leases,
                    expanded_contexts=len(self.expanded),
                    traversability_refinement_enabled=self.refinement_enabled,
                    evidence_revision=getattr(self.grid,'evidence_revision',0),
                    required_volume_stats=None if not self.refinement_enabled else self.required.stats())

