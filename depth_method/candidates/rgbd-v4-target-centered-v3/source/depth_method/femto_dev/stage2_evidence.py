"""Measured 3D evidence, retained sources and geometry-consistent loop rebuilds."""
from dataclasses import dataclass
from types import SimpleNamespace
from collections import OrderedDict
import math
import hashlib
import numpy as np
import cv2

from .stage2_incremental import CachedStaticMap
from .three_stage import StaticVisibilityMap
from rgbdnav.contracts import transform,pose_matrix,base_from_optical
from rgbdnav.planning import wrap


class SparseRectangleProofCache:
    """Exact rectangle minima using four overlapping power-of-two rectangles.

    Unlike enlarging to a square, the four rectangles cover exactly the queried
    pixel bounds. Shared immutable image filters reduce hundreds of kernel
    shapes to at most log2(width)*log2(height), with identical proof semantics.
    """
    def __init__(self, limit=192, direct_limit=0, direct_pixel_limit=2000000, rectangle_limit=200000,vectorized_direct=False,
                 volume_result_limit=0, volume_source_limit=2048):
        self.filters = OrderedDict()
        self.limit = limit
        self.direct_limit = direct_limit
        self.direct_pixel_limit = direct_pixel_limit
        self.rectangle_limit = rectangle_limit
        self.rectangles = OrderedDict()
        self.direct_hits = self.direct_misses = 0
        self.safe_sequence = None
        self.safe = None
        self.hits = self.misses = 0
        self.vectorized_direct=vectorized_direct
        self.volume_result_limit=int(volume_result_limit)
        self.volume_source_limit=int(volume_source_limit)
        self.volume_results=OrderedDict()
        self.volume_pairs=0
        self.volume_hits=self.volume_misses=0

    def clear_volume_results(self):
        self.volume_results.clear()
        self.volume_pairs=0

    def _vectorized_minima(self,depth,first,last,camera):
        result=np.zeros(len(first),np.float32)
        spans=last-first+1
        # Group exact integer rectangles; no larger pooling window and no
        # treatment of invalid pixels as missing data. Source/box caching is
        # performed separately, so these pixel reductions need no Python loop
        # per rectangle or persistent view into the depth array.
        for width,height in np.unique(spans,axis=0):
            selected=np.flatnonzero((spans==[width,height]).all(axis=1))
            x=first[selected,0,None,None]+np.arange(width)[None,None,:]
            y=first[selected,1,None,None]+np.arange(height)[None,:,None]
            patches=depth[y,x]
            minimum=patches.min(axis=(1,2));maximum=patches.max(axis=(1,2))
            valid=np.isfinite(minimum)&np.isfinite(maximum)&(minimum>=camera['depth_min_m'])&(maximum<=camera['depth_max_m'])
            result[selected]=np.where(valid,minimum,0).astype(np.float32)
        self.direct_misses+=len(first);self.misses+=len(first)
        return result

    def _direct_minima(self, depth, first, last, camera, sequence):
        """Query the exact measured rectangle; cache pixels, never 3D proofs.

        Small projected boxes need not filter an entire historical image.
        Immutable-source identity AND integer pixel bounds identify reuse, so
        a new pose/map still recomputes projection and all proof conditions.
        Writable inputs are evaluated without persistent caching.
        """
        cacheable = not depth.flags.writeable
        source = (int(sequence),int(depth.__array_interface__['data'][0]),depth.shape,
                  depth.strides,depth.dtype.str,float(camera['depth_min_m']),float(camera['depth_max_m']))
        result = np.zeros(len(first),np.float32)
        for index,(low,high) in enumerate(zip(first,last)):
            x0,y0=map(int,low);x1,y1=map(int,high)
            key=source+(x0,y0,x1,y1)
            value=self.rectangles.get(key) if cacheable else None
            if value is None:
                region=depth[y0:y1+1,x0:x1+1]
                minimum=float(np.min(region));maximum=float(np.max(region))
                # This is the same invalid-pixel->zero minimum as the full
                # image filter. Preserve its float32 depth rounding as well.
                value=(np.float32(minimum) if math.isfinite(minimum) and math.isfinite(maximum) and
                       minimum>=camera['depth_min_m'] and maximum<=camera['depth_max_m'] else np.float32(0))
                self.direct_misses+=1;self.misses+=1
                if cacheable:
                    self.rectangles[key]=value
                    while len(self.rectangles)>self.rectangle_limit:
                        self.rectangles.popitem(last=False)
            else:
                self.rectangles.move_to_end(key)
                self.direct_hits+=1;self.hits+=1
            result[index]=value
        return result

    def proof(self, points, camera_from_map, depth, camera, settings, xy_size, z_size, sequence):
        if (not self.volume_result_limit or depth.flags.writeable or
                np.asarray(points).dtype!=np.float64 or not len(points)):
            return self._measured_proof(points,camera_from_map,depth,camera,settings,xy_size,z_size,sequence)
        # Reuse only an exact volume result from an immutable original source.
        # Hold the source alive so pointer reuse cannot alias a different image.
        # Source age/count, pose budget and occupied-volume veto remain in the
        # callers; this cache never certifies a body or a motion.
        key=(int(sequence),id(depth),depth.shape,depth.strides,depth.dtype.str,
             np.asarray(camera_from_map).dtype.str,np.asarray(camera_from_map).tobytes(),
             np.asarray(camera['K']).dtype.str,np.asarray(camera['K']).tobytes(),
             float(camera['pixel_center_offset']),float(camera['depth_min_m']),float(camera['depth_max_m']),
             float(settings['integration_max_depth_m']),float(settings['depth_error_constant_m']),
             float(settings['depth_error_quadratic_m']),float(xy_size),float(z_size))
        keys=np.ascontiguousarray(points).view('V24').reshape(-1)
        saved=self.volume_results.get(key)
        found=np.zeros(len(points),bool);good=np.zeros(len(points),bool)
        if saved is not None:
            positions=np.searchsorted(saved[0],keys)
            found=positions<len(saved[0])
            found[found]&=saved[0][positions[found]]==keys[found]
            good[found]=saved[1][positions[found]]
        pending=np.flatnonzero(~found)
        self.volume_hits+=int(found.sum());self.volume_misses+=len(pending)
        if len(pending):
            good[pending]=self._measured_proof(points[pending],camera_from_map,depth,camera,settings,xy_size,z_size,sequence)
            old_keys,old_good=saved[:2] if saved is not None else (np.empty(0,dtype='V24'),np.empty(0,bool))
            combined=np.concatenate((old_keys,keys[pending]));values=np.concatenate((old_good,good[pending]))
            _,unique=np.unique(combined,return_index=True)
            self.volume_results[key]=(combined[unique],values[unique],depth)
            self.volume_pairs+=len(unique)-len(old_keys)
        self.volume_results.move_to_end(key)
        while self.volume_pairs>self.volume_result_limit or len(self.volume_results)>self.volume_source_limit:
            _,removed=self.volume_results.popitem(last=False)
            self.volume_pairs-=len(removed[0])
        return good

    def _measured_proof(self, points, camera_from_map, depth, camera, settings, xy_size, z_size, sequence):
        if not len(points):
            return np.zeros(0,bool)
        k = np.asarray(camera['K'])
        low = np.full((len(points),2),np.inf)
        high = -low.copy()
        minimum_z = np.full(len(points),np.inf)
        maximum_z = -minimum_z.copy()
        for x in [-.5,.5]:
            for y in [-.5,.5]:
                for z in [-.5,.5]:
                    p = transform(points+[x*xy_size,y*xy_size,z*z_size],camera_from_map)
                    optical = p[:,2]
                    uv = p[:,:2]/np.maximum(optical[:,None],1e-8)*np.diag(k)[:2]+k[:2,2]-camera['pixel_center_offset']
                    low = np.minimum(low,uv)
                    high = np.maximum(high,uv)
                    minimum_z = np.minimum(minimum_z,optical)
                    maximum_z = np.maximum(maximum_z,optical)
        height,width = depth.shape
        good = ((minimum_z >= camera['depth_min_m']) & (maximum_z <= settings['integration_max_depth_m']) &
                (low >= 0).all(1) & (high <= [width-1,height-1]).all(1))
        ids = np.flatnonzero(good)
        if not len(ids):
            return good
        first = np.floor(low[ids]).astype(int)
        last = np.ceil(high[ids]).astype(int)
        span = last-first+1
        if (self.direct_limit and len(ids)<=self.direct_limit and
                np.prod(span,axis=1).sum()<=self.direct_pixel_limit):
            minimum=(self._vectorized_minima(depth,first,last,camera) if self.vectorized_direct else
                     self._direct_minima(depth,first,last,camera,sequence)).astype(float)
            error=settings['depth_error_constant_m']+settings['depth_error_quadratic_m']*minimum**2
            good[ids]=minimum-error>maximum_z[ids]
            return good
        powers = 2**np.floor(np.log2(span)).astype(int)
        if self.safe_sequence != sequence:
            valid = np.isfinite(depth)&(depth >= camera['depth_min_m'])&(depth <= camera['depth_max_m'])
            self.safe = np.where(valid,depth,0).astype(np.float32)
            self.safe_sequence = sequence
        minimum = np.zeros(len(ids),np.float32)
        for block_width,block_height in np.unique(powers,axis=0):
            key = (int(sequence),int(block_width),int(block_height))
            filtered = self.filters.get(key)
            if filtered is None:
                filtered = cv2.erode(self.safe,np.ones((block_height,block_width),np.uint8),
                                    anchor=(0,0),borderType=cv2.BORDER_CONSTANT,borderValue=0)
                self.filters[key] = filtered
                self.misses += 1
                while len(self.filters) > self.limit:
                    self.filters.popitem(last=False)
            else:
                self.filters.move_to_end(key)
                self.hits += 1
            selected = (powers == [block_width,block_height]).all(1)
            x0,y0 = first[selected].T
            x1,y1 = (last[selected]-[block_width,block_height]+1).T
            minimum[selected] = np.minimum.reduce([filtered[y0,x0],filtered[y0,x1],filtered[y1,x0],filtered[y1,x1]])
        # Preserve float64 arithmetic used by the uncached measured-box proof.
        minimum = minimum.astype(float)
        error = settings['depth_error_constant_m']+settings['depth_error_quadratic_m']*minimum**2
        good[ids] = minimum-error > maximum_z[ids]
        return good


@dataclass
class DepthSource:
    time_s: float
    sequence: int
    anchor_id: int
    odom_pose: np.ndarray
    depth: np.ndarray


class PersistentEvidenceMap(CachedStaticMap):
    def __init__(self, config, slam=None):
        super().__init__(config)
        self.evidence = config['development']['stage2_navigation']['evidence']
        mode=self.evidence.get('rectangle_query_mode','filtered')
        if mode not in ('filtered','adaptive_sparse_exact'):
            raise ValueError('Unknown measured rectangle query mode')
        self.rectangle_cache = SparseRectangleProofCache(direct_limit=2048 if mode=='adaptive_sparse_exact' else 0,
            vectorized_direct=self.evidence.get('vectorized_direct_rectangles',False),
            volume_result_limit=self.evidence.get('exact_volume_result_cache_limit',0))
        self.dev = dict(self.dev,
            static_memory_max_s=self.evidence['structure_max_age_s'],
            static_min_observations=self.evidence['minimum_structure_observations'],
            static_pose_budget_m=self.evidence['relative_pose_budget_m'])
        self.slam = slam
        self.sources = []
        self.applied_correction_revision = 0
        self.geometry_epoch = 0
        self.rebuilt_this_frame = False
        self.clear_count = np.zeros_like(self.seen, np.uint8)
        self.clear_last = np.full_like(self.free_at, -np.inf)
        self.source_sequence_now = -1
        self.rebuilds = 0
        self.source_box_proofs = OrderedDict()
        self.source_box_proof_limit = int(self.evidence.get('source_box_proof_cache_limit',0))
        self.source_box_proof_hits = 0
        self.source_box_proof_misses = 0
        self.projected_sources=OrderedDict()
        self.projected_source_hits=0
        self.projected_source_misses=0
        self.future_query_context=None
        self.future_rejected={}
        self.local_history_queries=bool(self.evidence.get('local_history_queries',False))
        if self.evidence.get('query_local_current_frame_free',False) and not self.local_history_queries:
            raise ValueError('Local current-frame fusion requires original-depth local history queries')
        self.lazy_history_active=False;self.lazy_coarse_certificates={}
        self.lazy_last_hit_sequence=np.full_like(self.source_sequence,-1) if self.local_history_queries else None
        self.lazy_negative_contexts=OrderedDict();self.lazy_negative_revision=-1
        self.lazy_clear_rejected=set();self.lazy_clear_query_revision=None
        self.lazy_coarse_queries=0;self.lazy_history_cleared=0

    def free_voxels(self):
        if getattr(self,'lazy_history_active',False):
            from .stage2_local_evidence import free_voxels
            return free_voxels(self)
        return super().free_voxels()

    def refresh_occupancy(self,indices):
        if self.lazy_history_active and len(indices):
            from .stage2_local_evidence import qualify_occupied
            qualify_occupied(self,indices)

    def qualify_coarse(self,indices,evaluation_time_s=None,evaluation_budget_m=None):
        from .stage2_local_evidence import qualify_coarse
        return qualify_coarse(self,indices,evaluation_time_s,evaluation_budget_m)

    def fine_certified(self, keys, points, evaluation_time_s=None,evaluation_budget_m=None):
        future=evaluation_time_s is not None or evaluation_budget_m is not None
        if not self.source_box_proof_limit and not future:
            return super().fine_certified(keys,points)
        query_time=self.time if evaluation_time_s is None else evaluation_time_s
        query_budget=self.pose_budget if evaluation_budget_m is None else evaluation_budget_m
        rejected=self.fine_rejected
        if future:
            context=(self.revision,query_time,query_budget)
            if context!=self.future_query_context:self.future_rejected={};self.future_query_context=context
            rejected=self.future_rejected
        # Cache only the exact source/box geometry result. Age, movement
        # budget, source count and occupied-volume veto still run on every
        # current query. A negative result remains reusable when NEW depth
        # sources arrive, unlike the map-revision negative certificate.
        keys=np.asarray(keys);points=np.asarray(points)
        result=np.zeros(len(keys),bool);needed=[]
        for i,key in enumerate(map(tuple,keys)):
            cached=self.fine_free.get(key)
            if cached and query_time-cached[0]<=self.dev['static_memory_max_s'] and query_budget-cached[1]<=self.dev['static_pose_budget_m']:
                result[i]=True
            elif rejected.get(key)!=self.revision:
                needed.append(i)
        if not needed:return result
        ids=np.asarray(needed);counts=np.zeros(len(ids),np.int16)
        oldest=np.full(len(ids),np.inf);budgets=np.full(len(ids),np.inf)
        shape=np.asarray(self.occupied.shape)*[4,4,2]
        expected=np.column_stack((self.origin+(keys[:,:2]+.5)*(self.resolution/4),
            self.p['z_min_m']+(keys[:,2]+.5)*(self.z_resolution/2)))
        canonical=bool(np.array_equal(expected,points) and (keys>=0).all() and (keys<shape).all())
        encoded=(keys[:,0]*shape[1]+keys[:,1])*shape[2]+keys[:,2]
        for timestamp,source_budget,sequence,camera_from_map,depth in reversed(self.archive):
            if query_time-timestamp>self.dev['static_memory_max_s'] or query_budget-source_budget>self.dev['static_pose_budget_m']:
                continue
            pending=np.flatnonzero(counts<self.dev['static_min_observations'])
            if not len(pending):break
            # Geometry epoch invalidates all cached projections after a graph
            # correction. Source identity also prevents sequence-number reuse.
            source=(int(sequence),int(depth.__array_interface__['data'][0]),
                    tuple(np.asarray(camera_from_map).ravel()))
            good=np.zeros(len(pending),bool);hits=np.zeros(len(pending),bool)
            query_keys=encoded[ids[pending]]
            cacheable=bool(self.source_box_proof_limit) and canonical and not depth.flags.writeable
            saved=self.source_box_proofs.get(source) if cacheable else None
            if saved is not None:
                positions=np.searchsorted(saved[0],query_keys)
                hits=positions<len(saved[0])
                hits[hits] &= saved[0][positions[hits]]==query_keys[hits]
                good[hits]=saved[1][positions[hits]]
                self.source_box_proof_hits+=int(hits.sum())
            positions=np.flatnonzero(~hits)
            if len(positions):
                measured=self.rectangle_cache.proof(points[ids[pending[positions]]],camera_from_map,depth,
                    self.camera,self.p,self.resolution/4,self.z_resolution/2,sequence)
                good[positions]=measured;self.source_box_proof_misses+=len(positions)
                if cacheable:
                    old_keys,old_values=saved if saved is not None else (np.empty(0,np.int64),np.empty(0,bool))
                    combined=np.concatenate((old_keys,query_keys[positions]))
                    values=np.concatenate((old_values,measured));order=np.argsort(combined)
                    self.source_box_proofs[source]=(combined[order],values[order])
                    self.source_box_proofs.move_to_end(source)
                    total=sum(len(v[0]) for v in self.source_box_proofs.values())
                    while total>self.source_box_proof_limit and self.source_box_proofs:
                        _,removed=self.source_box_proofs.popitem(last=False);total-=len(removed[0])
            selected=pending[good];counts[selected]+=1;oldest[selected]=timestamp;budgets[selected]=source_budget
        for j,i in enumerate(ids):
            key=tuple(keys[i])
            if counts[j]>=self.dev['static_min_observations']:
                self.fine_free[key]=(float(oldest[j]),float(budgets[j]));result[i]=True
            else:rejected[key]=self.revision
        self.fine_queries+=len(ids)
        return result

    def _whole_voxels_before_depth(self, world, camera_from_map, depth):
        # Exact enclosing rectangles replace power-of-two square pooling.
        # Invalid pixels, all eight corners and depth error remain mandatory.
        return self.rectangle_cache.proof(world, camera_from_map, depth, self.camera,
            self.p, self.resolution, self.z_resolution, self.source_sequence_now)

    def source_eligibility(self):
        ages=np.asarray([self.time-s[0] for s in self.archive])
        budgets=np.asarray([self.pose_budget-s[1] for s in self.archive])
        age_ok=ages<=self.dev['static_memory_max_s']
        budget_ok=budgets<=self.dev['static_pose_budget_m']
        return dict(retained=len(ages),eligible=int((age_ok&budget_ok).sum()),
            rejected_by_age=int((~age_ok).sum()),rejected_by_nominal_budget=int((age_ok&~budget_ok).sum()),
            nominal_budget_is_error_bound=False,minimum_measured_sources=self.dev['static_min_observations'],
            source_box_cache_pairs=sum(len(v[0]) for v in self.source_box_proofs.values()),
            source_box_cache_hits=self.source_box_proof_hits,source_box_cache_misses=self.source_box_proof_misses,
            exact_volume_cache_pairs=self.rectangle_cache.volume_pairs,
            exact_volume_cache_hits=self.rectangle_cache.volume_hits,
            exact_volume_cache_misses=self.rectangle_cache.volume_misses)

    def _integrate_measured(self, frame, pose):
        self.source_sequence_now = frame.sequence
        before_revision = self.revision
        before_tail = None if not self.archive else (self.archive[-1][0],self.archive[-1][2])
        previous_occupied = self.occupied.copy()
        query_local_current=self.evidence.get('query_local_current_frame_free',False)
        use_projection_cache=self.evidence.get('replay_projection_cache',False) and not query_local_current
        source_depth=getattr(frame,'retained_depth',frame.depth_m)
        signature=(int(frame.sequence),source_depth.shape,source_depth.dtype.str,
            hashlib.sha256(source_depth.tobytes()).digest(),np.asarray(pose).tobytes()) if use_projection_cache else None
        cached=self.projected_sources.get(signature) if use_projection_cache else None
        if query_local_current:
            # Retain every original depth and all measured hits immediately.
            # Complete free volumes are proved on demand by qualify_coarse /
            # fine_certified, with their original time and budget contracts.
            if frame.time_s<=self.time:raise ValueError('Map evidence must be strictly causal')
            self.lazy_history_active=True
            if self.last_pose is not None:
                self.pose_budget+=float(np.linalg.norm(pose[:2]-self.last_pose[:2]))*.01+abs(wrap(pose[2]-self.last_pose[2]))*.001
            self.last_pose=np.asarray(pose).copy();self.current_pose=np.asarray(pose).copy();self.time=frame.time_s
            from .stage2_local_evidence import return_indices
            hit_ids=return_indices(self,frame.depth_m,pose)
            self.occupied.ravel()[hit_ids]=True
            # Keep chronological four-proof obstacle clearing identical to
            # eager fusion. Only existing occupied cells need this immediate
            # free test; unqueried empty space remains unmaterialized.
            occupied_indices=np.column_stack(np.nonzero(previous_occupied))
            if len(occupied_indices):
                world=np.column_stack((self.xy(occupied_indices[:,:2]),self.z[occupied_indices[:,2]]))
                camera_from_map=np.linalg.inv(pose_matrix(pose)@base_from_optical(self.camera))
                radius=self.p['integration_max_depth_m']*1.8
                near=np.linalg.norm(world[:,:2]-(pose_matrix(pose)@base_from_optical(self.camera))[:2,3],axis=1)<radius
                selected=occupied_indices[near]
                proved=self._whole_voxels_before_depth(world[near],camera_from_map,frame.depth_m)
                selected=selected[proved]
                if len(selected):
                    idx=tuple(selected.T);self.free_at[idx]=frame.time_s
                    self.seen[idx]=np.minimum(self.seen[idx].astype(np.int32)+1,65535)
                    self.source_budget[idx]=self.pose_budget;self.source_sequence[idx]=frame.sequence
            self.revision+=1
            free=self.free_voxels()
            result=dict(certified_free_voxels=0,fresh_full_height_free_columns=int(free.all(axis=2).sum()),
                occupied_columns=int(self.occupied.any(axis=2).sum()),endpoint_shell_samples=len(hit_ids),
                evidence_source='measured_rgbd_only',revision=self.revision,static_protocol=True,
                pose_budget_m=self.pose_budget,start_prior_in_map=False,
                memory_qualified_free_voxels=int(free.sum()),usable_full_height_free_columns=int(free.all(axis=2).sum()),
                free_layer='query_local_original_depth_proofs',query_local_current_frame_fusion=True)
        elif cached is None:
            if use_projection_cache:self.occupied.fill(False)
            try:
                result = super().integrate(frame, pose)
                if use_projection_cache:
                    # Free proofs and hit voxels depend only on this measured
                    # source, its exact pose and this immutable sensor/map
                    # contract. Fusion/clearing remains chronological below.
                    free_ids=np.flatnonzero(self.free_at.ravel()==np.float32(frame.time_s))
                    hit_ids=np.flatnonzero(self.occupied.ravel())
                    free_ids.setflags(write=False);hit_ids.setflags(write=False)
                    self.projected_sources[signature]=(free_ids,hit_ids)
                    self.projected_source_misses+=1
                    while len(self.projected_sources)>self.evidence['maximum_sources']:
                        self.projected_sources.popitem(last=False)
            finally:
                if use_projection_cache:self.occupied|=previous_occupied
        else:
            if frame.time_s<=self.time:raise ValueError('Map evidence must be strictly causal')
            if self.last_pose is not None:
                self.pose_budget+=float(np.linalg.norm(pose[:2]-self.last_pose[:2]))*.01+abs(wrap(pose[2]-self.last_pose[2]))*.001
            self.last_pose=np.asarray(pose).copy();self.current_pose=np.asarray(pose).copy();self.time=frame.time_s
            free_ids,hit_ids=cached
            self.free_at.ravel()[free_ids]=frame.time_s
            self.occupied.ravel()[hit_ids]=True
            self.seen.ravel()[free_ids]=np.minimum(self.seen.ravel()[free_ids].astype(np.int32)+1,65535)
            self.source_budget.ravel()[free_ids]=self.pose_budget
            self.source_sequence.ravel()[free_ids]=frame.sequence
            self.archive=[a for a in self.archive if frame.time_s-a[0]<=self.dev['static_memory_max_s']]
            self.revision+=1;self.projected_source_hits+=1
            result=dict(certified_free_voxels=len(free_ids),endpoint_shell_samples=len(hit_ids),
                evidence_source='measured_rgbd_only',revision=self.revision,static_protocol=True,
                pose_budget_m=self.pose_budget,start_prior_in_map=False,
                free_layer='recent_or_repeated_static_with_pose_budget')
        if use_projection_cache:
            free=self.free_voxels()
            result.update(fresh_full_height_free_columns=int(free.all(axis=2).sum()),
                occupied_columns=int(self.occupied.any(axis=2).sum()),memory_qualified_free_voxels=int(free.sum()),
                usable_full_height_free_columns=int(free.all(axis=2).sum()),
                projected_source_cache_hits=self.projected_source_hits,
                projected_source_cache_misses=self.projected_source_misses,
                source_projection_reused=cached is not None)
        # Sparse SLAM keyframes and fine free-space evidence are different
        # resources. Preserve every registered input interval: a short valid
        # view between two coarse samples must not disappear before a body
        # query needs its two real depth proofs.
        current = (self.archive and self.archive[-1][2]==frame.sequence and
                   abs(self.archive[-1][0]-frame.time_s)<1e-9)
        retained = getattr(frame,'retained_depth',None)
        if not current and (not self.archive or frame.time_s-self.archive[-1][0]>=self.evidence['source_interval_s']-1e-8):
            depth = frame.depth_m.copy() if retained is None else retained
            depth.setflags(write=False)
            self.archive.append((frame.time_s,self.pose_budget,frame.sequence,
                np.linalg.inv(pose_matrix(pose)@base_from_optical(self.camera)),depth))
        elif current:
            entry = self.archive[-1]
            depth = entry[4] if retained is None else retained
            depth.setflags(write=False)
            self.archive[-1] = (*entry[:4],depth)
        self.archive = self.archive[-self.evidence['maximum_sources']:]
        after_tail = None if not self.archive else (self.archive[-1][0],self.archive[-1][2])
        if before_tail!=after_tail and self.revision==before_revision:
            # Even if no coarse cell changed, a new fine-proof source must
            # invalidate same-map negative-query and body validity caches.
            self.revision += 1
        result['revision'] = self.revision
        proved = self.free_at == np.float32(frame.time_s)
        # Clearing requires four temporally distinct full-volume depth proofs.
        # No age timeout or footprint clearing can remove an obstacle.
        independent = proved & (frame.time_s-self.clear_last >=
                                 self.evidence['independent_clear_interval_s']-1e-8)
        hit_this_frame = self.occupied & ~previous_occupied
        if self.local_history_queries:
            if not use_projection_cache and not query_local_current:
                from .stage2_local_evidence import return_indices
                hit_ids=return_indices(self,frame.depth_m,pose)
            # An already occupied cell can be hit again; this is still a new
            # measured hit and must reset a four-free clearing sequence.
            hit_this_frame.ravel()[hit_ids]=True
            self.lazy_last_hit_sequence.ravel()[hit_ids]=frame.sequence
            for key in hit_ids:self.lazy_coarse_certificates.pop(int(key),None)
        self.clear_count[~proved | hit_this_frame] = 0
        self.clear_count[independent] = np.minimum(
            self.clear_count[independent].astype(np.int16)+1, 255)
        self.clear_last[independent] = frame.time_s
        cleared = self.occupied & proved & (self.clear_count >= self.evidence['obstacle_clear_observations'])
        self.occupied[cleared] = False
        # An occupancy change invalidates every fine free certificate.
        self.fine_free = {key: value for key, value in self.fine_free.items()
                          if not self.occupied[tuple(np.asarray(key)//[4,4,2])]}
        result.update(obstacles_cleared_by_repeated_depth=int(cleared.sum()),
            stable_evidence_max_age_s=self.evidence['structure_max_age_s'],
            geometry_epoch=self.geometry_epoch, map_rebuilds=self.rebuilds,
            pose_budget_is_nominal_not_calibrated_covariance=True,
            local_history_queries_active=self.lazy_history_active,
            local_history_coarse_queries=self.lazy_coarse_queries,
            historical_obstacles_cleared_by_four_depth_proofs=self.lazy_history_cleared)
        return result

    def _reset_geometry(self):
        self.free_at.fill(-np.inf)
        self.occupied.fill(False)
        self.seen.fill(0)
        self.source_budget.fill(0)
        self.source_sequence.fill(-1)
        self.clear_count.fill(0)
        self.clear_last.fill(-np.inf)
        self.archive = []
        self.source_box_proofs.clear()
        self.future_rejected.clear();self.future_query_context=None
        self.fine_free = {}
        self.fine_rejected = {}
        self.rectangle_cache.filters.clear()
        self.rectangle_cache.safe_sequence = None
        self.rectangle_cache.clear_volume_results()
        self.pose_budget = 0.
        self.last_pose = None
        self.time = -math.inf
        self.lazy_history_active=False;self.lazy_coarse_certificates.clear()
        if self.lazy_last_hit_sequence is not None:self.lazy_last_hit_sequence.fill(-1)
        self.lazy_negative_contexts.clear();self.lazy_negative_revision=-1
        self.lazy_clear_rejected.clear();self.lazy_clear_query_revision=None
        self.revision += 1
        self.geometry_epoch += 1

    def integrate(self, frame, pose):
        self.rebuilt_this_frame = False
        if self.slam is not None and self.slam.correction_revision != self.applied_correction_revision:
            self._reset_geometry()
            # Recompute from retained measurements, keeping original time and
            # sequence. Discarded sources become unknown, never extrapolated.
            if self.local_history_queries:
                from .stage2_local_evidence import rebuild_history
                rebuild_history(self)
            else:
                for source in self.sources:
                    corrected = self.slam.source_pose(source.anchor_id, source.odom_pose)
                    archived = SimpleNamespace(depth_m=source.depth, time_s=source.time_s,
                                               sequence=source.sequence,retained_depth=source.depth)
                    self._integrate_measured(archived, corrected)
            self.applied_correction_revision = self.slam.correction_revision
            self.rebuilds += 1
            self.rebuilt_this_frame = True
        result = self._integrate_measured(frame, np.asarray(pose))
        if not self.sources or frame.time_s-self.sources[-1].time_s >= self.evidence['source_interval_s']-1e-8:
            current = (self.archive and self.archive[-1][2]==frame.sequence and
                       abs(self.archive[-1][0]-frame.time_s)<1e-9)
            depth = self.archive[-1][4] if current else frame.depth_m.copy()
            depth.setflags(write=False)
            self.sources.append(DepthSource(frame.time_s, frame.sequence,
                0 if self.slam is None else self.slam.anchor_id,
                np.asarray(pose).copy(), depth))
        self.sources = [source for source in self.sources
                        if frame.time_s-source.time_s <= self.evidence['structure_max_age_s']]
        self.sources = self.sources[-self.evidence['maximum_sources']:]
        result.update(retained_depth_sources=len(self.sources), geometry_epoch=self.geometry_epoch,
                      map_rebuilds=self.rebuilds, correction_rebuild=self.rebuilt_this_frame,
                      retained_depth_storage_bytes=sum(s.depth.nbytes for s in self.sources),
                      depth_history_interval_s=self.evidence['source_interval_s'])
        self.stats = result
        return result

    def save_sources(self, path):
        np.savez_compressed(path,
            times=np.asarray([s.time_s for s in self.sources]),
            sequences=np.asarray([s.sequence for s in self.sources]),
            anchors=np.asarray([s.anchor_id for s in self.sources]),
            odom_poses=np.asarray([s.odom_pose for s in self.sources]),
            depths=np.asarray([s.depth for s in self.sources], dtype=np.float32))

    def evidence_summary(self, points):
        points = np.asarray(points).reshape(-1, 3)
        cells = self.cells(points[:, :2])
        z = np.floor((points[:, 2]-self.p['z_min_m'])/self.z_resolution).astype(int)
        inside = self.inside(cells) & (z >= 0) & (z < len(self.z))
        occupied = np.zeros(len(points), bool)
        free = np.zeros(len(points), bool)
        ever_seen = np.zeros(len(points), bool)
        ids = (cells[inside, 0], cells[inside, 1], z[inside])
        if self.lazy_history_active:
            indices=np.column_stack(ids);self.refresh_occupancy(indices)
            free[inside]=self.qualify_coarse(indices)
        else:free[inside] = self.free_voxels()[ids]
        occupied[inside] = self.occupied[ids]
        ever_seen[inside] = np.isfinite(self.free_at[ids])
        return dict(inside=inside, occupied=occupied, free=free,
                    stale=ever_seen & ~free & ~occupied,
                    unseen=~ever_seen & ~occupied)
