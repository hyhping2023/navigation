"""Bounded exact source/volume results; every use rechecks source eligibility."""
from collections import OrderedDict
import hashlib
import json
import weakref
import numpy as np
from femto_dev.stage2_required_volume import convex_volume_depth_proof


def frustum_source_candidates(grid,vertices,stamp,budget):
    """Skip only sources the original pixel-volume predicate must reject.

    This is a negative prefilter, never a free-space proof. Eligibility and
    duplicate-source order are identical to the scalar proof loop; numerical
    tolerances retain extra candidates, whose exact predicates still run.
    """
    sources=[];seen=set()
    for entry in reversed(grid.archive):
        timestamp,source_budget,sequence,_,_=entry
        if (sequence in seen or not 0<=stamp-timestamp<=grid.dev['static_memory_max_s'] or
                not -1e-12<=budget-source_budget<=grid.dev['static_pose_budget_m']):continue
        seen.add(sequence);sources.append(entry)
    vertices=np.asarray(vertices,np.float64)
    if not sources or vertices.ndim!=2 or vertices.shape[1]!=3 or len(vertices)<6:return sources
    matrices=np.asarray([entry[3] for entry in sources],np.float64)
    if matrices.shape!=(len(sources),4,4):return sources
    optical=vertices[None,:,:]@matrices[:,:3,:3].transpose(0,2,1)+matrices[:,None,:3,3]
    z=optical[:,:,2]
    good=np.isfinite(optical).all(axis=(1,2))&(z.min(1)>=grid.camera['depth_min_m']-1e-9)&(
        z.max(1)<=grid.p['integration_max_depth_m']+1e-9)
    k=np.asarray(grid.camera['K']);denominator=np.where(z>0,z,1.)
    uv=optical[:,:,:2]/denominator[:,:,None]*np.diag(k)[:2]+k[:2,2]-grid.camera['pixel_center_offset']
    maximum=np.asarray([[entry[4].shape[1]-1,entry[4].shape[0]-1] for entry in sources])
    good&=(uv.min(1)>=-1e-7).all(1)&(uv.max(1)<=maximum+1e-7).all(1)
    return [sources[index] for index in np.flatnonzero(good)]


class VolumeProofCache:
    def __init__(self,limit=50000,maximum_bytes=64*1024*1024):
        self.limit=int(limit);self.values=OrderedDict();self.hits=0;self.misses=0
        self.maximum_bytes=int(maximum_bytes);self.payload_bytes=0;self.source_refs={};self.source_bytes=0
        self.positive_results=OrderedDict();self.positive_bytes=0
        if self.limit<1 or self.maximum_bytes<1:raise ValueError('Positive volume cache capacity required')

    @staticmethod
    def contract(grid):
        mode=grid.config['development']['stage2_navigation'].get('depth_v2',{}).get('source_volume_proof_mode')
        return hashlib.sha256(json.dumps(dict(camera=grid.camera,mapping=grid.p,source_volume_proof_mode=mode),sort_keys=True).encode()).digest()

    def _discard_oldest(self):
        key,(_,depth)=self.values.popitem(last=False)
        self.payload_bytes-=len(key[-1])+len(key[-2])+len(key[1])+48
        identity=key[3];count,size=self.source_refs[identity]
        if count==1:del self.source_refs[identity];self.source_bytes-=size
        else:self.source_refs[identity]=(count-1,size)

    def certify(self,grid,vertices,stamp,budget):
        settings=grid.config['development']['stage2_navigation'].get('depth_v2',{})
        quantum=settings.get('cover_cache_quantum_m',0.)
        vertices=np.asarray(vertices,np.float64)
        if quantum:
            low=np.floor(np.nextafter(vertices.min(0)/quantum,-np.inf))*quantum
            high=np.ceil(np.nextafter(vertices.max(0)/quantum,np.inf))*quantum
            box=np.array([[x,y,z] for x,y in [(low[0],low[1]),(high[0],low[1]),(high[0],high[1]),(low[0],high[1])] for z in [low[2],high[2]]])
            proof=self._certify_reusing(grid,box,stamp,budget)
            if proof['valid']:return dict(proof,cover='outward_quantized_box',proof_vertices_m=box.tolist())
        return self._certify_reusing(grid,vertices,stamp,budget)

    def _certify_reusing(self,grid,vertices,stamp,budget):
        settings=grid.config['development']['stage2_navigation'].get('depth_v2',{})
        if not settings.get('reuse_qualified_volume_witnesses',False):return self._certify_exact(grid,vertices,stamp,budget)
        key=(id(grid),grid.geometry_epoch,self.contract(grid),np.asarray(vertices,np.float64).tobytes())
        existing=self.positive_results.get(key)
        table={int(source[2]):source for source in grid.archive}
        good=[]
        if existing is not None:
            for witness,identity,matrix in existing['sources']:
                source=table.get(witness['sequence'])
                if (source is not None and id(source[4])==identity and not source[4].flags.writeable and
                        np.asarray(source[3]).tobytes()==matrix and
                        0<=stamp-witness['time_s']<=grid.dev['static_memory_max_s'] and
                        -1e-12<=budget-witness['pose_budget_m']<=grid.dev['static_pose_budget_m']):
                    good.append(witness)
            recent=any(stamp-w['time_s']<=grid.p['free_age_s'] for w in good)
            if recent or len(good)>=grid.dev['static_min_observations']:
                self.positive_results.move_to_end(key)
                return dict(valid=True,witnesses=good,qualification='recent' if recent else 'repeated_static',
                            volume_only=True,free_voxel_written=False,reused_qualified_witnesses=True)
        proof=self._certify_exact(grid,vertices,stamp,budget)
        if not proof['valid']:return proof
        witnesses={w['sequence']:w for w in good+proof['witnesses']};sources=[]
        for sequence,witness in witnesses.items():
            source=table.get(sequence)
            if source is not None and not source[4].flags.writeable:
                sources.append((witness,id(source[4]),np.asarray(source[3]).tobytes()))
        sources=sources[-max(2,grid.dev['static_min_observations']):]
        if sources:
            size=len(key[-1])+64+sum(192+len(matrix) for _,_,matrix in sources)
            if existing is not None:self.positive_bytes-=existing['bytes']
            self.positive_results[key]=dict(sources=sources,bytes=size);self.positive_bytes+=size
            positive_limit=min(settings.get('qualified_witness_cache_bytes',1024*1024),self.maximum_bytes//2)
            while len(self.positive_results)>max(2048,positive_limit//512) or self.positive_bytes>positive_limit:
                _,old=self.positive_results.popitem(last=False);self.positive_bytes-=old['bytes']
            while self.values and self.payload_bytes+self.source_bytes+self.positive_bytes>self.maximum_bytes:self._discard_oldest()
        return proof

    def _certify_exact(self,grid,vertices,stamp,budget):
        # Retain depth identity while cached. Eviction drops cache only; archive
        # retention is owned by the measured evidence policy.
        contract=self.contract(grid)
        vertices=np.asarray(vertices,np.float64);witnesses=[];used=set()
        sources=(frustum_source_candidates(grid,vertices,stamp,budget) if
            grid.config['development']['stage2_navigation'].get('depth_v2',{}).get('batched_source_frustum_prefilter',False)
            else reversed(grid.archive))
        for timestamp,source_budget,sequence,camera_from_map,depth in sources:
            age=stamp-timestamp;delta=budget-source_budget
            if (sequence in used or not 0<=age<=grid.dev['static_memory_max_s'] or
                    not -1e-12<=delta<=grid.dev['static_pose_budget_m']):continue
            key=(grid.geometry_epoch,contract,int(sequence),id(depth),np.asarray(camera_from_map).tobytes(),vertices.tobytes())
            cacheable=not depth.flags.writeable
            cached=self.values.get(key) if cacheable else None
            if cached is not None and isinstance(cached[1],weakref.ReferenceType) and cached[1]() is not depth:
                self.values.move_to_end(key,last=False);self._discard_oldest();cached=None
            if cached is None:
                mode=grid.config['development']['stage2_navigation'].get('depth_v2',{}).get('source_volume_proof_mode')
                if mode=='pixel_cell_clipped_convex_volume':
                    from .pixel_volume import convex_volume_pixel_proof
                    if grid.config['development']['stage2_navigation']['depth_v2'].get('pixel_volume_necessary_samples',False):
                        valid=convex_volume_pixel_proof(vertices,camera_from_map,depth,grid.camera,grid.p,True)
                    else:valid=convex_volume_pixel_proof(vertices,camera_from_map,depth,grid.camera,grid.p)
                else:valid=convex_volume_depth_proof(vertices,camera_from_map,depth,grid.camera,grid.p)
                self.misses+=1
                if cacheable:
                    weak_identity=grid.config['development']['stage2_navigation'].get('depth_v2',{}).get('weak_source_proof_cache',False)
                    self.values[key]=(bool(valid),weakref.ref(depth) if weak_identity else depth)
                    self.payload_bytes+=len(key[-1])+len(key[-2])+len(key[1])+48
                    count,size=self.source_refs.get(id(depth),(0,0 if weak_identity else depth.nbytes))
                    self.source_refs[id(depth)]=(count+1,size)
                    if not count:self.source_bytes+=size
                    while len(self.values)>self.limit or self.payload_bytes+self.source_bytes+self.positive_bytes>self.maximum_bytes:
                        self._discard_oldest()
            else:
                valid=cached[0];self.values.move_to_end(key);self.hits+=1
            used.add(sequence)
            if not valid:continue
            witnesses.append(dict(sequence=int(sequence),time_s=float(timestamp),pose_budget_m=float(source_budget)))
            recent=age<=grid.p['free_age_s']
            if recent or len(witnesses)>=grid.dev['static_min_observations']:
                return dict(valid=True,witnesses=witnesses,qualification='recent' if recent else 'repeated_static',
                            volume_only=True,free_voxel_written=False)
        return dict(valid=False,witnesses=witnesses,qualification='insufficient_original_depth',
                    volume_only=True,free_voxel_written=False)

    def clear(self):
        self.values.clear();self.payload_bytes=0;self.source_refs.clear();self.source_bytes=0
        self.positive_results.clear();self.positive_bytes=0

    def stats(self):
        return dict(entries=len(self.values),hits=self.hits,misses=self.misses,
                    retained_source_bytes=self.source_bytes,key_and_value_payload_bytes=self.payload_bytes,
                    maximum_bytes=self.maximum_bytes,python_container_overhead_included=False,
                    positive_volume_entries=len(self.positive_results),positive_volume_payload_bytes=self.positive_bytes)
