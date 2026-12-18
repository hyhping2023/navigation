"""Complete-return uncertainty volumes with the existing measured clearing policy."""
from time import perf_counter
import numpy as np
from femto_dev.stage2_evidence import PersistentEvidenceMap
from rgbdnav.contracts import project_depth,base_from_optical,pose_matrix,transform
from .voxel_index import OccupiedVoxelIndex
from .occupied_refinement import OccupiedEnvelopeStore,grouped_return_bounds,raster_envelopes
from .ground_evidence import ObservedGround
from .height_slices import HeightSliceIndex


class DepthV2EvidenceMap(PersistentEvidenceMap):
    def __init__(self,config,slam=None):
        super().__init__(config,slam)
        if not self.local_history_queries or not self.evidence.get('query_local_current_frame_free',False):
            raise ValueError('Complete-return v2 mapping requires source-backed local evidence')
        if abs(self.resolution-self.z_resolution)>1e-12:
            raise ValueError('Use isotropic coarse collision voxels; fine proofs remain separate')
        self.return_index=OccupiedVoxelIndex(self.resolution,(*self.origin,self.p['z_min_m']))
        self.full_return_stats={}
        self.traversability=config['development']['stage2_navigation'].get('depth_v2',{}).get('traversability',{})
        self.refinement_enabled=bool(self.traversability.get('enabled',False))
        self.evidence_revision=0;self.evidence_dirty_blocks=set()
        self.occupied_envelopes=OccupiedEnvelopeStore()
        self.observed_ground=ObservedGround(self.resolution,(*self.origin,self.p['z_min_m']))
        self.slice_settings=config['development']['stage2_navigation'].get('depth_v2',{}).get('height_slices',{})
        self.height_slices=self._new_height_slices()
        self.deferred_ground=None
        from .start_certificate import FixedStartPointVeto
        self.fixed_start_point_veto=FixedStartPointVeto(config)
        self.ray_free_settings=config['development']['stage2_navigation'].get('depth_v2',{}).get('ray_free_space',{})
        self.ray_free=self._new_ray_free()

    def _new_ray_free(self):
        if not self.ray_free_settings.get('enabled',False):return None
        from .ray_free import RayFreeSpace
        return RayFreeSpace(self,self.ray_free_settings)

    def _new_height_slices(self):
        if not self.slice_settings.get('enabled',False):return None
        from .body_model import BodyModel
        body=BodyModel.from_config(self.config)
        optimization=self.config['development']['stage2_navigation']['depth_v2'].get('navigation_optimization',{})
        bands=[body.z_bounds(b) for b in body.boxes]
        if optimization.get('eager_floor_projection',True):bands.append((-.01,.01))
        return HeightSliceIndex((*self.origin,self.p['z_min_m']),
            (self.resolution,self.resolution,self.z_resolution),self.occupied.shape,
            self.slice_settings.get('maximum_bytes',256*1024*1024),
            bands=bands,uncertainty_intersection=self.slice_settings.get('uncertainty_intersection','axis_aligned_envelope'),
            lazy_spatial_index=optimization.get('lazy_raw_spatial_index',False),
            covered_height_bands=bands if optimization.get('body_height_collision_index_only',False) else None)

    def depth_v2_return_indices(self,depth,pose):
        began=perf_counter()
        points=project_depth(depth,self.camera,stride=1)
        points=points[points[:,2]<=self.p['integration_max_depth_m']]
        complete_return_count=len(points)
        matrix=pose_matrix(pose)@base_from_optical(self.camera)
        if len(points):
            z=points[:,2];error=self.p['depth_error_constant_m']+self.p['depth_error_quadratic_m']*z*z
            world=transform(points,matrix)
            uncertainty=np.abs((points*(error/z)[:,None])@matrix[:3,:3].T)
            ground_world,ground_uncertainty=world,uncertainty
            if self.config['development']['stage2_navigation']['depth_v2'].get('rebuild_start_obstacle_veto',False):
                sequence=(self.archive[-1][2] if self.archive and self.archive[-1][0]==self.time else self.source_sequence_now)
                self.fixed_start_point_veto.update(self,world,sequence)
            optimization=self.config['development']['stage2_navigation']['depth_v2'].get('navigation_optimization',{})
            if not optimization.get('eager_ground_diagnostics',True):
                self.deferred_ground=(world,uncertainty,int(self.source_sequence_now),float(self.time))
            if optimization.get('body_height_collision_index_only',False):
                # Every original depth remains in the source archive. Only
                # returns whose original uncertainty can touch a full body
                # height interval enter this collision index.
                selected=np.zeros(len(world),bool)
                for low,high in self.height_slices.covered_height_bands:
                    selected|=(world[:,2]+uncertainty[:,2]>=low-1e-12)&(world[:,2]-uncertainty[:,2]<=high+1e-12)
                world=world[selected];uncertainty=uncertainty[selected]
            if self.height_slices is not None:
                sequence=(self.archive[-1][2] if self.archive and self.archive[-1][0]==self.time else self.source_sequence_now)
                self.height_slices.add(world,uncertainty,sequence,self.time,ray_origin=matrix[:3,3])
                from .start_certificate import update_start_obstacle_veto
                update_start_obstacle_veto(self,world)
            if self.refinement_enabled:
                origin=np.array([*self.origin,self.p['z_min_m']])
                low,high=grouped_return_bounds(world,uncertainty,
                    self.traversability.get('envelope_group_resolution_m',.01),origin)
                ids,low,high=raster_envelopes(low,high,self.resolution,origin,np.asarray(self.occupied.shape))
                sequence=(self.archive[-1][2] if self.archive and self.archive[-1][0]==self.time else self.source_sequence_now)
                self.occupied_envelopes.discard_cleared(self.occupied)
                self.occupied_envelopes.add(ids,low,high,int(sequence))
                self.complete_envelope_slice_revision=(None if self.height_slices is None else self.height_slices.revision)
                if optimization.get('eager_ground_diagnostics',True):self.observed_ground.update(ground_world,ground_uncertainty,sequence,self.time)
                keys=np.column_stack(np.unravel_index(ids,self.occupied.shape))
                self.evidence_revision+=1
                self.evidence_dirty_blocks.update(map(tuple,keys//16))
            else:
                keys=self.return_index.keys_for_returns(world,uncertainty)
                valid=self.inside(keys[:,:2])&(keys[:,2]>=0)&(keys[:,2]<len(self.z))
                keys=keys[valid]
        else:keys=np.empty((0,3),int)
        self.full_return_stats=dict(valid_return_points=complete_return_count,occupied_voxels=len(keys),
                                    pixel_stride=1,elapsed_wall_s=perf_counter()-began,
                                    uncertainty_volume_preserved=getattr(self.height_slices,'covered_height_bands',None) is None,free_space_created=False,
                                    uncertainty_volume_preserved_in_collision_domain=True,
                                    original_depth_sources_retained=True,
                                    live_collision_index_scope='declared_full_body_height_bands' if getattr(self.height_slices,'covered_height_bands',None) is not None else 'full_3d_returns')
        return np.ravel_multi_index(tuple(keys.T),self.occupied.shape)

    def qualify_coarse(self,indices,evaluation_time_s=None,evaluation_budget_m=None):
        if not self.refinement_enabled:
            return super().qualify_coarse(indices,evaluation_time_s,evaluation_budget_m)
        indices=np.asarray(indices,int).reshape(-1,3);idx=tuple(indices.T)
        before=[a[idx].copy() for a in (self.free_at,self.seen,self.source_budget,self.source_sequence)]
        result=super().qualify_coarse(indices,evaluation_time_s,evaluation_budget_m)
        changed=np.zeros(len(indices),bool)
        for old,array in zip(before,(self.free_at,self.seen,self.source_budget,self.source_sequence)):
            changed|=old!=array[idx]
        if changed.any():
            self.evidence_revision+=1
            self.evidence_dirty_blocks.update(map(tuple,indices[changed]//16))
        return result

    def refresh_occupancy(self,indices):
        before=self.revision
        super().refresh_occupancy(indices)
        if self.refinement_enabled and self.revision!=before:
            self.occupied_envelopes.discard_cleared(self.occupied)
            self.evidence_revision+=1
            self.evidence_dirty_blocks.update(map(tuple,np.asarray(indices)//16))

    def _reset_geometry(self):
        super()._reset_geometry()
        self.fixed_start_point_veto.begin_rebuild(self)
        self.occupied_envelopes=OccupiedEnvelopeStore()
        self.observed_ground=ObservedGround(self.resolution,(*self.origin,self.p['z_min_m']))
        self.height_slices=self._new_height_slices()
        self.complete_envelope_slice_revision=None
        self.deferred_ground=None
        self.ray_free=self._new_ray_free()
        self.evidence_revision+=1;self.evidence_dirty_blocks.clear()

    def integrate(self,frame,pose):
        result=super().integrate(frame,pose)
        if self.ray_free is not None and self.archive and self.archive[-1][2]==frame.sequence:
            # Read the unfiltered immutable depth image. Ground endpoints can
            # prove air even when excluded from body-height occupancy indexing.
            self.ray_free.integrate(self,self.archive[-1])
            self.evidence_revision+=1
            result['v2_ray_free_space']=self.ray_free.stats()
        self.fixed_start_point_veto.finish(self)
        if self.config['development']['stage2_navigation']['depth_v2'].get('rebuild_start_obstacle_veto',False):
            veto=self.fixed_start_point_veto
            result['v2_fixed_start_point_veto']=dict(complete=veto.complete,nominal_empty=veto.empty,
                geometry_epoch=veto.epoch,retained_source_ids=len(veto.sequences),history_lost=veto.lost_history,
                fixed_original_start=True,height_bounds_m=[.02,1.15],free_map_written=False)
        result['v2_complete_return_index']=dict(self.full_return_stats)
        if self.refinement_enabled:
            result.update(evidence_revision=self.evidence_revision,
                          occupied_envelope_bytes=self.occupied_envelopes.nbytes,
                          observed_ground=dict(self.observed_ground.latest))
        if self.height_slices is not None:result['height_slices']=self.height_slices.stats()
        return result
