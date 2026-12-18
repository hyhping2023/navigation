"""One XY navigation map from the complete audited robot-height interval.

Occupied = any measured endpoint in the interval. Free = every closed vertical
subvolume has a current nominal pixel-frustum proof. Neither missing returns nor
a single ray crossing authorize the whole column. This is nominal RGB-D geometry,
not a calibrated measurement/pose uncertainty guarantee. The separately
authorized ray v2 contract instead uses positive-length ray/column crossings
as free evidence; it does not require or claim whole-volume freedom.
"""
from collections import OrderedDict
from types import SimpleNamespace
from time import perf_counter
import hashlib
import math
import numpy as np

from femto_dev.stage2_evidence import PersistentEvidenceMap, SparseRectangleProofCache
from rgbdnav.contracts import base_from_optical, pose_matrix, transform
from rgbdnav.planning import wrap
from .plane_navigation import TwoPlaneChecker
from .body_model import BodyModel
from .contracts import Version
from .ray_cuboid import REVISION as RAY_REVISION, FREE_RULE as RAY_FREE_RULE

REVISION='rgbd-v2-full-height-single-map-dev-v1'
MODEL_BOUNDS=np.array([[-.29849999999999993,-.2375,.04132135957479477],
                       [.2775035500526428,.23760460389698712,1.0350000000000001]])


def apply_contract(config):
    nav=config['development']['stage2_navigation'];v2=nav['depth_v2'];p=v2['full_height_map']
    ray_rule=p.get('revision')==RAY_REVISION
    expected_free=RAY_FREE_RULE if ray_rule else 'all_height_subvolumes_nominal_pixel_frusta'
    if (p.get('revision') not in (REVISION,RAY_REVISION) or not np.array_equal(np.asarray(p.get('body_bounds_m')),MODEL_BOUNDS)
            or p.get('unknown_is_free') is not False or p.get('vertical_padding_m')!=0
            or p.get('free_rule')!=expected_free
            or p.get('obstacle_rule')!='all_valid_endpoints_clipped_before_xy_raster'
            or p.get('resolution_m') not in (.025,.05) or not .02<=p.get('height_bin_max_m',0)<=.05
            or not 0<p.get('memory_s',0)<=120 or config['robot']['obstacle_margin_m']!=.04
            or p.get('startup_rotation_assumed_clear') is not True):
        raise ValueError('Explicit audited full-height single-map contract required')
    if ray_rule and (v2.get('require_full_padded_height') is not False or p.get('full_volume_free_proof') is not False):
        raise ValueError('Ray crossing must not be described as whole-volume free proof')
    low,high=MODEL_BOUNDS[:,2]
    # Storage has one layer. Height-proof slices are internal evidence only.
    config['mapping'].update(representation='full_height_single_xy_map',resolution_m=p['resolution_m'],
        z_min_m=float(low),z_max_m=float(high),z_resolution_m=float(high-low),
        free_age_s=p['memory_s'],obstacle_pixel_stride=1)
    config['robot']['navigation_bounding_box_base']=dict(center=MODEL_BOUNDS.mean(0).tolist(),size=np.diff(MODEL_BOUNDS,axis=0)[0].tolist())
    # Preserve legacy scoring/self-return geometry; navigation uses the audited
    # single cuboid explicitly. Do not change goal tolerances or sensor errors.
    nav['evidence'].update(local_history_queries=False,query_local_current_frame_free=False,
        structure_max_age_s=p['memory_s'])
    config['development']['startup'].update(initial_full_rotation_clearance_guaranteed_by_protocol=True,
        minimum_observed_azimuth_fraction=.35)
    return config


def clipped_endpoints(depth,camera,extrinsic,z_bounds,max_depth):
    """All valid pixels, with original Z membership before any quantization."""
    v,u=np.indices(depth.shape);k=np.asarray(camera['K']);offset=camera['pixel_center_offset']
    valid=np.isfinite(depth)&(depth>=camera['depth_min_m'])&(depth<=min(camera['depth_max_m'],max_depth))
    d=depth[valid]
    optical=np.column_stack(((u[valid]+offset-k[0,2])*d/k[0,0],(v[valid]+offset-k[1,2])*d/k[1,1],d))
    points=transform(optical,extrinsic)
    return points[(points[:,2]>=z_bounds[0])&(points[:,2]<=z_bounds[1])]


class FullHeightMap(PersistentEvidenceMap):
    def __init__(self,config,slam=None):
        super().__init__(config,slam)
        self.settings=config['development']['stage2_navigation']['depth_v2']['full_height_map']
        self.plane_settings=self.settings  # shared rectangle/lease interface
        self.ray_rule=self.settings['free_rule']==RAY_FREE_RULE
        self.compiled_depth_projection=self.settings.get('compiled_depth_projection',False)
        if not isinstance(self.compiled_depth_projection,bool) or self.compiled_depth_projection and not self.ray_rule:
            raise ValueError('Compiled all-pixel projection requires the explicit ray-column contract')
        if self.compiled_depth_projection:
            from .depth_projection import prepare as prepare_projection
            self.depth_projection_receipt=prepare_projection()
        self.history_projection_workers=self.settings.get('history_projection_workers',1)
        if (type(self.history_projection_workers) is not int or self.history_projection_workers not in (1,2,4) or
                self.history_projection_workers>1 and not self.compiled_depth_projection):
            raise ValueError('Historical projection requires explicit compiled ray projection and1/2/4workers')
        self.history_projection_diagnostics=None
        if self.ray_rule:
            from .ray_raster_native import prepare
            self.raster_receipt=prepare()
        self.band=MODEL_BOUNDS[:,2].copy()
        if self.occupied.shape[2]!=1:raise ValueError('Single XY map required')
        self.height_count=1 if self.ray_rule else math.ceil((self.band[1]-self.band[0])/self.settings['height_bin_max_m'])
        self.height_step=(self.band[1]-self.band[0])/self.height_count
        self.height_centers=self.band[0]+(np.arange(self.height_count)+.5)*self.height_step
        self.height_free_at=np.full((self.size,self.size,self.height_count),-np.inf,np.float32)
        self.hit_at=np.full_like(self.free_at,-np.inf)
        self.hit_z=np.full((self.size,self.size),np.nan,np.float32)
        self.evidence_revision=0;self.mapping_frames=0;self.mapping_wall_s=0.
        self.projection_cache=OrderedDict();self.projection_cache_bytes=0;self.cache_limit=128*1024*1024
        self.projection_hits=self.projection_misses=0
        self.proof=SparseRectangleProofCache(limit=64)
        # Nominal model deliberately matches the preceding two-plane branch;
        # original sensor-error parameters stay in config, not silently edited.
        self.nominal_settings=dict(self.p,depth_error_constant_m=0.,depth_error_quadratic_m=0.)
        self.extrinsic=base_from_optical(self.camera)
        self._integration_sequence=None

    def integrate(self,frame,pose):
        self._integration_sequence=frame.sequence
        try:
            self.history_projection_diagnostics=None
            if (self.history_projection_workers>1 and self.slam is not None and
                    self.slam.correction_revision!=self.applied_correction_revision):
                from .history_projection import preproject_history
                self.history_projection_diagnostics=preproject_history(self,self.history_projection_workers)
            result=super().integrate(frame,pose)
            if self.history_projection_diagnostics is not None:
                result['history_projection']=dict(self.history_projection_diagnostics)
            return result
        finally:self._integration_sequence=None

    def _reset_geometry(self):
        super()._reset_geometry()
        self.height_free_at.fill(-np.inf);self.hit_at.fill(-np.inf);self.hit_z.fill(np.nan)
        self.evidence_revision+=1

    @staticmethod
    def _projection_key(frame,pose,depth):
        return (int(frame.sequence),float(frame.time_s),np.asarray(pose,dtype=float).tobytes(),
             hashlib.sha256(depth.tobytes()).digest())

    def _source_projection(self,frame,pose,depth):
        key=self._projection_key(frame,pose,depth)
        cached=self.projection_cache.get(key)
        if cached is not None:
            self.projection_cache.move_to_end(key);self.projection_hits+=1;return cached
        self.projection_misses+=1
        if self.ray_rule:
            if self.compiled_depth_projection:
                from .depth_projection import project
            else:from .ray_cuboid import project
            result=project(depth,self.camera,pose_matrix(pose)@self.extrinsic,self.band,
                self.p['integration_max_depth_m'],self.origin,self.resolution,self.size)
            self._cache_projection(key,result)
            return result
        matrix=pose_matrix(pose)@self.extrinsic;inverse=np.linalg.inv(matrix)
        cloud=clipped_endpoints(depth,self.camera,self.extrinsic,self.band,self.p['integration_max_depth_m'])
        world=transform(cloud,pose_matrix(pose));ij=self.cells(world[:,:2]);inside=self.inside(ij)
        ij=ij[inside];world=world[inside]
        hit_ids=ij[:,0]*self.size+ij[:,1]
        # Build the complete per-source free proof, enabling exact replay reuse.
        xy=self.centers_xy;k=np.asarray(self.camera['K'])
        h,w=depth.shape
        rays=np.array([[(u+self.camera['pixel_center_offset']-k[0,2])/k[0,0],
                        (v+self.camera['pixel_center_offset']-k[1,2])/k[1,1],1.]
                       for u in [0,w-1] for v in [0,h-1]])
        frustum=transform(np.vstack((np.zeros((1,3)),rays*self.p['integration_max_depth_m'])),matrix)
        candidates=np.flatnonzero(((xy>=frustum[:,:2].min(0))&(xy<=frustum[:,:2].max(0))).all(1))
        xyz=np.column_stack((np.repeat(xy[candidates],self.height_count,axis=0),np.tile(self.height_centers,len(candidates))))
        optical=transform(xyz,inverse);d=optical[:,2]
        uv=optical[:,:2]/np.maximum(d[:,None],1e-9)*np.diag(k)[:2]+k[:2,2]-self.camera['pixel_center_offset']
        visible=(d>=self.camera['depth_min_m'])&(d<=self.p['integration_max_depth_m'])&(uv>=0).all(1)&(uv<=[w-1,h-1]).all(1)
        ids=np.flatnonzero(visible)
        # Source-local filter cache only: sequence IDs need not be globally unique.
        self.proof.filters.clear();self.proof.safe_sequence=None
        good=self.proof.proof(xyz[ids],inverse,depth,self.camera,self.nominal_settings,
            self.resolution,self.height_step,frame.sequence)
        ids=ids[good]
        free_ids=(candidates[ids//self.height_count]*self.height_count+ids%self.height_count).astype(np.int32)
        result=(free_ids,hit_ids.astype(np.int32),world[:,2].astype(np.float32))
        self._cache_projection(key,result)
        return result

    def _cache_projection(self,key,result):
        self.projection_cache[key]=result;self.projection_cache_bytes+=sum(a.nbytes for a in result)
        while self.projection_cache_bytes>self.cache_limit:
            _,removed=self.projection_cache.popitem(last=False);self.projection_cache_bytes-=sum(a.nbytes for a in removed)

    def _integrate_measured(self,frame,pose):
        began=perf_counter()
        if frame.time_s<=self.time:raise ValueError('Map evidence must be strictly causal')
        if self.last_pose is not None:
            self.pose_budget+=float(np.linalg.norm(pose[:2]-self.last_pose[:2]))*.01+abs(wrap(pose[2]-self.last_pose[2]))*.001
        self.last_pose=np.asarray(pose).copy();self.current_pose=self.last_pose.copy()
        self.time=float(frame.time_s);self.source_sequence_now=frame.sequence
        depth=np.asarray(frame.depth_m,np.float32).copy();depth.setflags(write=False)
        projected=self._source_projection(frame,pose,depth)
        free_ids,hit_ids,z=projected
        self.height_free_at.ravel()[free_ids]=self.time
        self.hit_at.ravel()[hit_ids]=self.time
        # Latest real endpoint height is diagnostic only; all endpoints veto XY.
        self.hit_z.ravel()[hit_ids]=z
        inverse=np.linalg.inv(pose_matrix(pose)@self.extrinsic)
        self.archive.append((self.time,self.pose_budget,frame.sequence,inverse,depth))
        self.revision+=1;self.evidence_revision+=1;self.mapping_frames+=1
        replaying=self._integration_sequence is not None and self._integration_sequence!=frame.sequence
        if not replaying:
            self.free_at[:,:,0]=self.height_free_at.min(2)
            self.occupied[:]=self.time-self.hit_at<=self.settings['memory_s']
            self.archive=[s for s in self.archive if self.time-s[0]<=self.settings['memory_s']][-self.evidence['maximum_sources']:]
        elapsed=perf_counter()-began;self.mapping_wall_s+=elapsed
        if replaying:return dict(replayed_source=True)
        free=self.free_voxels()
        return dict(revision=self.revision,pose_budget_m=self.pose_budget,backend='full_height_single_xy_map',
            height_bounds_m=self.band.tolist(),free_cells=int(free.sum()),occupied_cells=int(self.occupied.sum()),
            full_height_checked=True,full_volume_free_proof=not self.ray_rule,geometry_model='nominal_audited_cuboid',
            measurement_uncertainty_certified=False,all_valid_endpoint_pixels_used=True,
            retained_in_band_endpoint_pixels=getattr(projected,'endpoint_pixels',len(hit_ids)),height_proof_bins=0 if self.ray_rule else self.height_count,
            ray_crossed_cells=len(free_ids) if self.ray_rule else 0,
            ray_raster_backend=getattr(self,'raster_receipt',None),
            depth_projection_backend=getattr(self,'depth_projection_receipt',None),
            newly_proved_height_subvolumes=len(free_ids),green_cells_are_free=True,
            free_rule=self.settings['free_rule'],mapping_wall_s=elapsed,prior_written_to_map=False,
            source_projection_cache_bytes=self.projection_cache_bytes,source_projection_cache_hits=self.projection_hits,
            source_projection_cache_misses=self.projection_misses)

    def free_voxels(self):
        if not np.isfinite(self.time):return np.zeros_like(self.occupied)
        return (self.time-self.free_at<=self.settings['memory_s'])&~self.occupied

    def layers(self):
        return self.free_voxels()[:,:,0],self.occupied[:,:,0]

    def evidence_summary(self,points):
        points=np.asarray(points,float).reshape(-1,3);ij=self.cells(points[:,:2])
        inside=self.inside(ij)&(points[:,2]>=self.band[0])&(points[:,2]<=self.band[1])
        occupied=np.zeros(len(points),bool);free=occupied.copy();seen=occupied.copy()
        idx=(ij[inside,0],ij[inside,1],np.zeros(int(inside.sum()),int))
        occupied[inside]=self.occupied[idx];free[inside]=self.free_voxels()[idx];seen[inside]=np.isfinite(self.free_at[idx])
        return dict(inside=inside,occupied=occupied,free=free,stale=seen&~free&~occupied,unseen=~seen&~occupied)

    def fine_certified(self,keys,points,*args,**kwargs):return self.evidence_summary(points)['free']

    def qualify_coarse(self,indices,evaluation_time_s=None,evaluation_budget_m=None):
        ijk=np.asarray(indices,int).reshape(-1,3)
        valid=self.inside(ijk[:,:2])&(ijk[:,2]==0)
        result=np.zeros(len(ijk),bool)
        stamp=self.time if evaluation_time_s is None else evaluation_time_s
        idx=tuple(ijk[valid].T)
        result[valid]=(stamp-self.free_at[idx]<=self.settings['memory_s'])&~self.occupied[idx]
        return result

    def source_eligibility(self):
        return dict(retained=len(self.archive),eligible=len(self.archive),minimum_measured_sources=1,
            source_model='measured_ray_column_intersection' if self.ray_rule else 'nominal_full_height_subvolume_frusta',
            full_volume_evidence_required=not self.ray_rule,
            nominal_budget_is_error_bound=False)


class FullHeightChecker(TwoPlaneChecker):
    def __init__(self,grid,settings,extra_xy=0.):
        super().__init__(grid,settings,extra_xy)
        self.mode='full_height_single_map'
        self.boxes=[grid.config['robot']['navigation_bounding_box_base']]
        self.body=BodyModel(self.boxes,grid.config['robot']['obstacle_margin_m'],(0.,0.))
        self.layers=SimpleNamespace(snapshot=None,two_plane=False,single_map=True,checker=self)

    def sync(self):
        super().sync()
        self.layers.snapshot.version=Version(self.grid.geometry_epoch,self.grid.revision,
            'nominal_full_height_single_map',self.body.signature)

    def _assess(self,pose,stamp):
        # Prior is usable only after independent setup has supplied the fixed
        # 0.50m / 20..1150mm certificate. Measured occupancy always wins.
        certificate=self.v2.get('verified_start_certificate',{})
        valid=(certificate.get('verified') is True and certificate.get('fixed_at_original_start') is True
               and certificate.get('support_verified') is True
               and certificate.get('radius_m')==.5 and certificate.get('z_bounds_m')==[.02,1.15])
        anchor=self.anchor
        if not valid:self.anchor=None
        try:return super()._assess(pose,stamp)
        finally:self.anchor=anchor

    def _report(self,valid,reason,occupied,missing,pose):
        report=super()._report(valid,reason.replace('two_plane','full_height'),occupied,missing,pose)
        g=self.grid
        for field in ['occupied_xyz','missing_xyz']:
            pts=report[field]
            if not len(pts):continue
            ij=g.cells(pts[:,:2])
            if field=='occupied_xyz':
                z=g.hit_z[ij[:,0],ij[:,1]];pts[:,2]=np.where(np.isfinite(z),z,g.z[0])
            else:pts[:,2]=g.height_centers[g.height_free_at[ij[:,0],ij[:,1]].argmin(1)]
        report.update(assessment_mode='full_height_single_cuboid_projection',full_height_checked=True,
            height_bounds_m=g.band.tolist(),measurement_uncertainty_certified=False,
            free_rule=g.settings['free_rule'],full_volume_free_proof=not g.ray_rule)
        return report

    def _with_extra(self,extra):
        key=float(extra)
        if key not in self.expanded:
            self.expanded[key]=FullHeightChecker(self.grid,self.v2,self.extra_xy+extra)
            if len(self.expanded)>8:self.expanded.popitem(last=False)
        active=self.expanded[key];active.anchor=self.anchor;return active

    def certify_native_lease(self,pose,previous,requested):
        valid=super().certify_native_lease(pose,previous,requested)
        self.last_reason=self.last_reason.replace('two_plane','full_height')
        return valid

    def stats(self):
        return dict(backend_mode=self.mode,height_bounds_m=self.grid.band.tolist(),
            green_cells_are_free=True,full_height_checked=True,measurement_uncertainty_certified=False,
            free_rule=self.grid.settings['free_rule'],full_volume_free_proof=not self.grid.ray_rule,
            full_3d_fallback=False,queries=self.query_count,cache_hits=self.cache_hits,query_wall_s=self.query_wall_s,
            startup_rotation_assumed_clear=True,horizontal_margin_m=self.body.margin,vertical_padding_m=0.,reverse_allowed=False)

    def export(self):
        free,hit=self.grid.layers()
        result=dict(single_free=free.copy(),single_occupied=hit.copy(),single_unknown=~(free|hit),
            single_height_bounds_m=self.grid.band.copy(),single_obstacle_height_m=self.grid.hit_z.copy(),
            single_height_evidence_fraction=(self.grid.time-self.grid.height_free_at<=self.grid.settings['memory_s']).mean(2).astype(np.float16),
            v2_height_projection_mode=np.array('full_height_single_xy_map'),
            v2_full_padded_height_covered=np.array(not self.grid.ray_rule),v2_green_cells_are_planning_free=np.array(True),
            v2_free_rule=np.array(self.grid.settings['free_rule']),
            v2_full_height_obstacle_endpoints_used=np.array(True),
            v2_full_volume_free_proof=np.array(not self.grid.ray_rule),
            v2_start_prior_written_to_free_map=np.array(False))
        if self.grid.ray_rule:
            result.pop('single_height_evidence_fraction')
            result['single_ray_crossed']=(self.grid.time-self.grid.free_at[:,:,0]<=self.grid.settings['memory_s'])
        return result
