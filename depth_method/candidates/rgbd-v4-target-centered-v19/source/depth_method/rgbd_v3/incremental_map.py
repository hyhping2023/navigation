"""Measured ray tiles, refreshed on demand after graph corrections.

No replay of the complete depth history. Unrefreshed tiles have no free-space
authority. Each refreshed tile includes every retained intersecting source,
with its original evidence time; old and new footprints are both invalidated.
"""
from collections import OrderedDict
from types import SimpleNamespace
import hashlib
import math
import time
import numpy as np
from rgbdnav.contracts import pose_matrix
from femto_dev.stage2_evidence import DepthSource
from rgbd_v2.full_height_map import FullHeightMap
from rgbd_v2.ray_cuboid import clip_segments, raster_segments


class IncrementalRayMap(FullHeightMap):
    def __init__(self, config, slam=None):
        super().__init__(config, slam)
        self.incremental=config['development']['stage2_navigation']['v3']['incremental_map']
        self.tile_cells=int(round(self.incremental['tile_m']/self.resolution))
        self.records={};self.dirty=set();self.active_tiles=set()
        self.geometry_cache=OrderedDict();self.geometry_bytes=0
        self.refresh_sources_total=0;self.correction_events=0
        self.refreshed_this_frame=0;self.active_pending=False
        self.history_replays=0
        self.dirty_mask=np.zeros_like(self.occupied);self.tile_id_cache={}
        self.source_bounds={}
        self.focus_tiles=set()
        self.applied_pose_recovery_revision=0

    def motion_ready(self):
        if self.slam is None:return not self.active_pending
        return bool(not self.active_pending and
            not getattr(self.slam,'motion_recovery_pending',False) and
            self.applied_correction_revision==self.slam.correction_revision and
            self.applied_pose_recovery_revision==getattr(self.slam,'pose_recovery_revision',0))

    def request_focus(self,points,padding_m=1.3):
        points=np.asarray(points,float).reshape(-1,2)
        if not len(points) or not np.isfinite(points).all() or not 0<padding_m<=1.5:
            raise ValueError('Finite measured planning focus required')
        self.focus_tiles=self._bounds_tiles(points.min(0)-padding_m,points.max(0)+padding_m)

    def _tiles(self, ids):
        ids=np.asarray(ids,dtype=np.int64)
        return set(zip((ids//self.size//self.tile_cells).tolist(),
                       (ids%self.size//self.tile_cells).tolist()))

    def _tile_ids(self,tile):
        if tile in self.tile_id_cache:return self.tile_id_cache[tile]
        a,b=np.asarray(tile)*self.tile_cells
        x=np.arange(a,min(a+self.tile_cells,self.size))
        y=np.arange(b,min(b+self.tile_cells,self.size))
        result=(x[:,None]*self.size+y).ravel();self.tile_id_cache[tile]=result
        return result

    def _sync_dirty_mask(self):
        self.dirty_mask.fill(False)
        for tile in self.dirty:self.dirty_mask.ravel()[self._tile_ids(tile)]=True

    def _bounds_tiles(self, lower, upper):
        lo=np.maximum(0,np.floor((lower-self.origin)/self.resolution).astype(int))
        hi=np.minimum(self.size-1,np.floor((upper-self.origin)/self.resolution).astype(int))
        if (lo>hi).any():return set()
        return {(x,y) for x in range(lo[0]//self.tile_cells,hi[0]//self.tile_cells+1)
                      for y in range(lo[1]//self.tile_cells,hi[1]//self.tile_cells+1)}

    def _footprint(self, source, corrected):
        # A measured range bound encloses every ray and endpoint. Overlap is
        # an index accelerator only, never a free-space certificate.
        bounds=self.source_bounds.get(source.sequence)
        if bounds is not None:
            lo,hi=bounds
            corners=np.array([[x,y] for x in (lo[0],hi[0]) for y in (lo[1],hi[1])])
            m=pose_matrix(corrected);xy=corners@m[:2,:2].T+corrected[:2]
            return self._bounds_tiles(xy.min(0)-1e-9,xy.max(0)+1e-9)
        reach=self.p['integration_max_depth_m']
        k=np.asarray(self.camera['K']);h,w=source.depth.shape;o=self.camera['pixel_center_offset']
        optical=np.array([[0.,0.,0.]]+[[(u+o-k[0,2])*reach/k[0,0],
            (v+o-k[1,2])*reach/k[1,1],reach] for u in (0,w-1) for v in (0,h-1)])
        m=pose_matrix(corrected)@self.extrinsic;xyz=optical@m[:3,:3].T+m[:3,3]
        return self._bounds_tiles(xyz[:,:2].min(0)-1e-9,xyz[:,:2].max(0)+1e-9)

    def _parts(self, free, hit, z):
        # Keep the last measured height for each cell, exactly matching the
        # original diagnostic scatter; no endpoint cell is discarded.
        if len(hit):
            _,last=np.unique(hit[::-1],return_index=True);last=len(hit)-1-last
            hit=hit[last];z=z[last]
        result={}
        for tile in self._tiles(np.r_[free,hit]):
            f=(free//self.size//self.tile_cells==tile[0])&(free%self.size//self.tile_cells==tile[1])
            h=(hit//self.size//self.tile_cells==tile[0])&(hit%self.size//self.tile_cells==tile[1])
            result[tile]=(free[f],hit[h],z[h])
        return result

    def _geometry(self, source):
        cached=self.geometry_cache.get(source.sequence)
        if cached is not None:
            self.geometry_cache.move_to_end(source.sequence);return cached
        depth=source.depth;v,u=np.indices(depth.shape);k=np.asarray(self.camera['K'])
        valid=np.isfinite(depth)&(depth>=self.camera['depth_min_m'])&(depth<=min(self.camera['depth_max_m'],self.p['integration_max_depth_m']))
        d=depth[valid].astype(float);o=self.camera['pixel_center_offset']
        optical=np.column_stack(((u[valid]+o-k[0,2])*d/k[0,0],(v[valid]+o-k[1,2])*d/k[1,1],d))
        points=optical@self.extrinsic[:3,:3].T+self.extrinsic[:3,3]
        hit=points[(points[:,2]>=self.band[0])&(points[:,2]<=self.band[1])]
        a,b=clip_segments(self.extrinsic[:3,3],points,[-np.inf,-np.inf,self.band[0]],[np.inf,np.inf,self.band[1]])
        result=(a[:,:2].copy(),b[:,:2].copy(),hit.copy())
        all_xy=np.vstack((result[0],result[1],hit[:,:2]))
        if len(all_xy):self.source_bounds[source.sequence]=(all_xy.min(0),all_xy.max(0))
        self.geometry_cache[source.sequence]=result;self.geometry_bytes+=sum(x.nbytes for x in result)
        while self.geometry_bytes>self.incremental['geometry_cache_bytes'] and len(self.geometry_cache)>1:
            _,old=self.geometry_cache.popitem(last=False);self.geometry_bytes-=sum(x.nbytes for x in old)
        return result

    def _source_projection(self,frame,pose,depth):
        key=(int(frame.sequence),float(frame.time_s),np.asarray(pose,dtype=float).tobytes(),hashlib.sha256(depth.tobytes()).digest())
        cached=self.projection_cache.get(key)
        if cached is not None:
            self.projection_cache.move_to_end(key);self.projection_hits+=1;return cached
        self.projection_misses+=1
        source=SimpleNamespace(sequence=frame.sequence,depth=depth)
        a,b,points=self._geometry(source);matrix=pose_matrix(pose);rot=matrix[:2,:2]
        free=raster_segments(a@rot.T+pose[:2],b@rot.T+pose[:2],self.origin,self.resolution,self.size)
        xy=points[:,:2]@rot.T+pose[:2];ij=np.floor((xy-self.origin)/self.resolution).astype(int)
        inside=((ij>=0)&(ij<self.size)).all(1)
        hit=(ij[inside,0]*self.size+ij[inside,1]).astype(np.int32)
        result=(free,hit,points[inside,2].astype(np.float32));self._cache_projection(key,result)
        return result

    def _project_region(self, record, tiles):
        if tiles<=record['ready']:return
        # A source is selected only when its footprint affects a requested
        # tile. Raster its measured rays once, then reuse the compact cell
        # contributions as neighbouring tiles enter the active region.
        source=record['source']
        frame=SimpleNamespace(sequence=source.sequence,time_s=source.time_s)
        free,hit,z=self._source_projection(frame,record['corrected'],source.depth)
        record['parts']=self._parts(free,hit,z)
        record['ready']=set(record['footprint'])

    def _invalidate(self):
        self.correction_events+=1;self.geometry_epoch+=1;self.revision+=1
        self.rectangle_cache.clear_volume_results();self.rectangle_cache.filters.clear()
        self.source_box_proofs.clear();self.fine_free.clear();self.fine_rejected.clear()
        for record in self.records.values():
            source=record['source'];corrected=self.slam.source_pose(source.anchor_id,source.odom_pose)
            if np.array_equal(corrected,record['corrected']):continue
            new_tiles=self._footprint(source,corrected)
            self.dirty.update(record['footprint']|new_tiles|set(record['parts']))
            record.update(corrected=corrected,footprint=new_tiles,ready=set(),parts={})
        self.applied_correction_revision=self.slam.correction_revision
        self._sync_dirty_mask()
        # Corrected-away hits are stale coordinates, not new obstacles. The
        # pending mask withholds free authority until every source is checked.
        self.hit_at[self.dirty_mask]=-np.inf
        self.hit_z[self.dirty_mask[:,:,0]]=np.nan
        self.occupied[self.dirty_mask]=False

    def _refresh_active(self,pose):
        radius=self.incremental['active_half_span_m']
        self.active_tiles=self._bounds_tiles(pose[:2]-radius,pose[:2]+radius)|self.focus_tiles
        required=self._bounds_tiles(pose[:2]-self.incremental['motion_required_half_span_m'],
                                   pose[:2]+self.incremental['motion_required_half_span_m'])
        needed=self.active_tiles&self.dirty;self.refreshed_this_frame=0
        if not needed:self.active_pending=False;return
        # Recent views first; the tile remains unknown until all contributors
        # have been considered, including old occupied endpoints.
        ordered=sorted(self.records.values(),key=lambda r:(bool((required&r['footprint'])-r['ready']),r['source'].time_s),reverse=True)
        for record in ordered:
            missing=(needed&record['footprint'])-record['ready']
            if not missing:continue
            self._project_region(record,missing)
            self.refreshed_this_frame+=1;self.refresh_sources_total+=1
            if self.refreshed_this_frame>=self.incremental['sources_per_frame']:break
        completed={t for t in needed if all(t not in r['footprint'] or t in r['ready'] for r in self.records.values())}
        for tile in completed:
            ids=self._tile_ids(tile)
            self.height_free_at.ravel()[ids]=-np.inf;self.hit_at.ravel()[ids]=-np.inf;self.hit_z.ravel()[ids]=np.nan
            for record in self.records.values():
                if tile not in record['parts']:continue
                f,h,z=record['parts'][tile];stamp=record['source'].time_s
                # Records are chronological; original endpoint veto and age
                # semantics are preserved even when another view crosses it.
                self.height_free_at.ravel()[f]=stamp;self.hit_at.ravel()[h]=stamp;self.hit_z.ravel()[h]=z
            self.dirty.remove(tile)
            self.dirty_mask.ravel()[ids]=False
        self.free_at[:,:,0]=self.height_free_at[:,:,0]
        self.occupied[:]=self.time-self.hit_at<=self.settings['memory_s']
        self.active_pending=bool(required&self.dirty)

    def integrate(self,frame,pose):
        began=time.perf_counter();pose=np.asarray(pose,float)
        self.rebuilt_this_frame=False
        corrected=self.slam is not None and self.slam.correction_revision!=self.applied_correction_revision
        if corrected:self._invalidate()
        self._integration_sequence=frame.sequence
        try:result=self._integrate_measured(frame,pose)
        finally:self._integration_sequence=None
        if not self.sources or frame.time_s-self.sources[-1].time_s>=self.evidence['source_interval_s']-1e-8:
            source=DepthSource(frame.time_s,frame.sequence,0 if self.slam is None else self.slam.anchor_id,pose.copy(),frame.depth_m.copy())
            self.sources.append(source)
            f,h,z=self._source_projection(frame,pose,source.depth)
            parts=self._parts(f,h,z)
            self.records[source.sequence]=dict(source=source,corrected=pose.copy(),parts=parts,
                ready=self._footprint(source,pose),footprint=self._footprint(source,pose))
        retained=[s for s in self.sources if frame.time_s-s.time_s<=self.evidence['structure_max_age_s']][-self.evidence['maximum_sources']:]
        keep={s.sequence for s in retained}
        expired=set(self.records)-keep
        for seq in expired:
            record=self.records.pop(seq)
            # Expired timestamps cease to authorize free/hit evidence without
            # rematerialization. Only a capacity eviction before TTL needs it.
            if frame.time_s-record['source'].time_s<=self.settings['memory_s']:
                self.dirty.update(record['parts'])
            self.source_bounds.pop(seq,None)
            cached=self.geometry_cache.pop(seq,None)
            if cached is not None:self.geometry_bytes-=sum(x.nbytes for x in cached)
        if expired:self._sync_dirty_mask()
        self.sources=retained
        self._refresh_active(pose)
        # A recovered current pose does not move historical observations.
        # Only source_pose changes from validated graph constraints do that.
        self.applied_pose_recovery_revision=getattr(self.slam,'pose_recovery_revision',0)
        self.revision+=1
        result.update(incremental_ray_tiles=True,full_history_replays=0,map_rebuilds=0,
            motion_geometry_ready=self.motion_ready(),
            applied_pose_recovery_revision=self.applied_pose_recovery_revision,
            applied_graph_revision=self.applied_correction_revision,
            focus_tiles_at_integration=[list(t) for t in sorted(self.focus_tiles)],
            correction_rebuild=False,correction_event=bool(corrected),geometry_epoch=self.geometry_epoch,
            map_correction_events=self.correction_events,dirty_tiles=len(self.dirty),
            active_pending_tiles=len(self.active_tiles&self.dirty),active_update_pending=self.active_pending,
            corrected_sources_this_frame=self.refreshed_this_frame,corrected_sources_total=self.refresh_sources_total,
            retained_depth_sources=len(self.sources),geometry_cache_bytes=self.geometry_bytes,
            mapping_wall_s=time.perf_counter()-began,revision=self.revision)
        result['free_cells']=int(self.free_voxels().sum());self.stats=result
        return result

    def free_voxels(self):
        free=super().free_voxels()
        return free&~self.dirty_mask
