"""One measured projection feeds rolling evidence and the persistent ray map.

Confidence is an evidence score, not a calibrated occupancy probability.
Expiry withholds evidence; it never manufactures free cells. Old hits can be
removed only by independent current depth looking THROUGH their own height.
"""
import math
import numpy as np
from rgbd_v3.incremental_map import IncrementalRayMap
from rgbdnav.contracts import pose_matrix

class DualRayMap(IncrementalRayMap):
    def __init__(self,config,slam=None):
        super().__init__(config,slam)
        self.op=config['development']['stage2_navigation']['operable']
        self.local_free_at=np.full_like(self.free_at,-np.inf)
        self.local_hit_at=np.full_like(self.hit_at,-np.inf)
        self.cleared_at=np.full_like(self.hit_at,-np.inf)
        self.clear_count=np.zeros_like(self.hit_at,dtype=np.uint8)
        self.clear_observed_at=np.full_like(self.hit_at,-np.inf)
        self.hit_support=np.zeros_like(self.hit_at,dtype=np.uint16)
        self.ever_hit_at=np.full_like(self.hit_at,-np.inf)
        self.raw_occupied=np.zeros_like(self.occupied)
        self.last_correction=-1;self.cleared_cells_total=0
        self.map_layer_diagnostic={}
        self.height_bins=int(math.ceil((self.band[1]-self.band[0])/.05))
        self.hit_height_mask=np.zeros(self.occupied.shape[:2],np.uint32)
        shape=(*self.occupied.shape[:2],self.height_bins)
        self.height_clear_count=np.zeros(shape,np.uint8)
        self.height_clear_at=np.full(shape,-np.inf,np.float32)
        self.height_history_complete=True
        self.stable_free_at=np.full_like(self.free_at,-np.inf)
        self.stable_hit_at=np.full_like(self.hit_at,-np.inf)
        self.free_support=np.zeros_like(self.hit_at,np.uint8)
        self.free_support_at=np.full_like(self.free_at,-np.inf)
        self.hit_support_at=np.full_like(self.hit_at,-np.inf)

    def _invalidate(self):
        super()._invalidate()
        if not self.op.get('map_correction_temporal_restore'):return
        # Coordinates changed only in dirty tiles. Preserve unaffected evidence
        # and withhold every dirty cell until the original ray-tile refresh is
        # complete. No complete depth-history replay is introduced here.
        m=self.dirty_mask
        for a in [self.local_free_at,self.local_hit_at,self.cleared_at,
                  self.clear_observed_at,self.ever_hit_at,self.stable_free_at,
                  self.stable_hit_at,self.free_support_at,self.hit_support_at]:a[m]=-np.inf
        for a in [self.clear_count,self.hit_support,self.free_support]:a[m]=0
        self.hit_height_mask[m[:,:,0]]=0
        self.height_clear_count[m[:,:,0]]=0;self.height_clear_at[m[:,:,0]]=-np.inf

    def _restore_materialized_temporal(self,tiles):
        """Restore timestamps/support from already refreshed compact ray cells.

        The parent materializer retains one height per hit cell for display.
        Treat all heights as potentially occupied for such historical cells;
        a lower crossing ray therefore cannot clear an old upper obstacle.
        """
        interval=self.op.get('independent_map_interval_s',.2)
        minimum=self.op.get('independent_map_observations',2)
        all_heights=np.uint32((1<<self.height_bins)-1)
        for tile in tiles:
            ids=self._tile_ids(tile)
            for a in [self.local_free_at,self.local_hit_at,self.ever_hit_at,
                      self.stable_free_at,self.stable_hit_at,self.free_support_at,
                      self.hit_support_at]:a.ravel()[ids]=-np.inf
            self.free_support.ravel()[ids]=0;self.hit_support.ravel()[ids]=0
            self.hit_height_mask.ravel()[ids]=0
            for record in self.records.values():
                part=record['parts'].get(tile)
                if part is None:continue
                f,h,_=part;f=np.unique(f);h=np.unique(h);stamp=record['source'].time_s
                self.local_free_at.ravel()[f]=stamp;self.local_hit_at.ravel()[h]=stamp
                self.ever_hit_at.ravel()[h]=stamp
                self.hit_height_mask.ravel()[h]=all_heights
                for cells,support,last,stable in [
                    (f,self.free_support,self.free_support_at,self.stable_free_at),
                    (h,self.hit_support,self.hit_support_at,self.stable_hit_at)]:
                    fresh=cells[stamp-last.ravel()[cells]>=interval-1e-8]
                    support.ravel()[fresh]=np.minimum(support.ravel()[fresh].astype(int)+1,np.iinfo(support.dtype).max)
                    last.ravel()[fresh]=stamp
                    trusted=cells[support.ravel()[cells]>=minimum]
                    stable.ravel()[trusted]=stamp

    def _refresh_active(self,pose):
        before=self.dirty.copy()
        super()._refresh_active(pose)
        if getattr(self,'op',{}).get('map_correction_temporal_restore'):
            self._restore_materialized_temporal(before-self.dirty)

    def _clear_candidates(self,frame,pose):
        active=(self.ever_hit_at>self.cleared_at)[:,:,0]
        ids=np.argwhere(active)
        if not len(ids):return
        xy=self.origin+(ids+.5)*self.resolution
        near=np.linalg.norm(xy-pose[:2],axis=1)<=self.op['local_map_radius_m']
        ids=ids[near];xy=xy[near]
        if not len(ids):return
        masks=self.hit_height_mask[tuple(ids.T)]
        cells,bins=np.nonzero((masks[:,None]&(np.uint32(1)<<np.arange(self.height_bins,dtype=np.uint32)))!=0)
        ids=ids[cells];xy=xy[cells]
        if not len(ids):return
        z=self.band[0]+(bins+.5)*.05
        xyz=np.column_stack((xy,z))
        inv=np.linalg.inv(pose_matrix(pose)@self.extrinsic)
        optical=xyz@inv[:3,:3].T+inv[:3,3]
        k=np.asarray(self.camera['K']);d=optical[:,2]
        uv=optical[:,:2]/np.maximum(d[:,None],1e-9)*np.diag(k)[:2]+k[:2,2]-.5
        h,w=frame.depth_m.shape
        valid=np.isfinite(xyz).all(1)&(d>self.camera['depth_min_m'])&(uv>=2).all(1)&(uv<=[w-3,h-3]).all(1)
        ids=ids[valid];uv=np.rint(uv[valid]).astype(int);d=d[valid]
        if not len(ids):return
        bins=bins[valid]
        # Prove the pixel footprint of the whole previously hit 5 cm cell/bin,
        # rather than clearing an upper obstacle using a lower passing ray.
        offsets=np.array([[a,b,c] for a in (-.5,.5) for b in (-.5,.5) for c in (-.5,.5)])*.05
        corners=xyz[valid,None,:]+offsets
        optical_corners=corners@inv[:3,:3].T+inv[:3,3]
        projected=optical_corners[:,:,:2]/optical_corners[:,:,2,None]*np.diag(k)[:2]+k[:2,2]-.5
        through=np.zeros(len(ids),bool)
        for i,points in enumerate(projected):
            if not np.isfinite(points).all() or (optical_corners[i,:,2]<=0).any():continue
            lo=np.floor(points.min(0)).astype(int);hi=np.ceil(points.max(0)).astype(int)
            if (lo<0).any() or (hi>=[w,h]).any():continue
            patch=frame.depth_m[lo[1]:hi[1]+1,lo[0]:hi[0]+1]
            through[i]=bool(patch.size and np.isfinite(patch).all() and patch.min()>=optical_corners[i,:,2].max()+self.op['clearing_depth_margin_m'])
        key=(ids[:,0],ids[:,1],np.zeros(len(ids),int))
        # A nearer current return is occlusion, not evidence of disappearance.
        eligible=through&(self.time-self.ever_hit_at[key]>=self.op['clearing_interval_s'])&(
            self.time-self.height_clear_at[ids[:,0],ids[:,1],bins]>=self.op['clearing_interval_s']-1e-8)
        clear_ids=ids[eligible];clear_bins=bins[eligible]
        if not len(clear_ids):return
        q=(clear_ids[:,0],clear_ids[:,1],np.zeros(len(clear_ids),int))
        bq=(clear_ids[:,0],clear_ids[:,1],clear_bins)
        self.height_clear_count[bq]=np.minimum(self.height_clear_count[bq].astype(int)+1,255)
        self.height_clear_at[bq]=self.time
        passed=self.height_clear_count[bq]>=self.op['clearing_observations']
        for cell,bin_id in zip(clear_ids[passed],clear_bins[passed]):
            self.hit_height_mask[tuple(cell)]&=~(np.uint32(1)<<np.uint32(bin_id))
        done=np.unique(clear_ids[passed],axis=0)
        done=done[self.hit_height_mask[tuple(done.T)]==0]
        q=(done[:,0],done[:,1],np.zeros(len(done),int))
        self.cleared_cells_total+=int(np.sum(self.cleared_at[q]<self.hit_at[q]))
        self.cleared_at[q]=self.time

    def integrate(self,frame,pose):
        old_epoch=self.geometry_epoch
        result=super().integrate(frame,pose)
        if self.geometry_epoch!=old_epoch and not self.op.get('map_correction_temporal_restore'):
            # Clearing at old coordinates cannot erase corrected obstacles.
            self.local_free_at.fill(-np.inf);self.local_hit_at.fill(-np.inf)
            self.cleared_at.fill(-np.inf);self.clear_count.fill(0)
            self.clear_observed_at.fill(-np.inf);self.hit_support.fill(0)
            self.hit_height_mask.fill(0);self.height_clear_count.fill(0);self.height_clear_at.fill(-np.inf)
            self.height_history_complete=False
            self.ever_hit_at.fill(-np.inf)
            self.stable_free_at.fill(-np.inf);self.stable_hit_at.fill(-np.inf)
            self.free_support.fill(0);self.free_support_at.fill(-np.inf);self.hit_support_at.fill(-np.inf)
        free,hit,z=self._source_projection(frame,np.asarray(pose),frame.depth_m)
        raw_hit=hit.copy();bin_ids=np.clip(((z-self.band[0])/.05).astype(int),0,self.height_bins-1)
        np.bitwise_or.at(self.hit_height_mask.ravel(),raw_hit,np.uint32(1)<<bin_ids.astype(np.uint32))
        hx,hy=raw_hit//self.size,raw_hit%self.size
        self.height_clear_count[hx,hy,bin_ids]=0
        free=np.unique(free);hit=np.unique(hit)
        self.local_free_at.ravel()[free]=self.time
        self.local_hit_at.ravel()[hit]=self.time
        self.ever_hit_at.ravel()[hit]=self.time
        self.clear_count.ravel()[hit]=0
        interval=self.op.get('independent_map_interval_s',.2)
        fresh=hit[self.time-self.hit_support_at.ravel()[hit]>=interval-1e-8]
        self.hit_support.ravel()[fresh]=np.minimum(self.hit_support.ravel()[fresh].astype(int)+1,65535)
        self.hit_support_at.ravel()[fresh]=self.time
        fresh=free[self.time-self.free_support_at.ravel()[free]>=interval-1e-8]
        self.free_support.ravel()[fresh]=np.minimum(self.free_support.ravel()[fresh].astype(int)+1,255)
        self.free_support_at.ravel()[fresh]=self.time
        minimum=self.op.get('independent_map_observations',2)
        h=hit[self.hit_support.ravel()[hit]>=minimum];self.stable_hit_at.ravel()[h]=self.time
        f=free[self.free_support.ravel()[free]>=minimum];self.stable_free_at.ravel()[f]=self.time
        self.raw_occupied[:]=self.occupied
        if not self.active_pending and self.height_history_complete:self._clear_candidates(frame,np.asarray(pose))
        unresolved=np.maximum(self.hit_at,self.ever_hit_at)>self.cleared_at
        confidence=np.exp(-math.log(2)*np.maximum(0,self.time-np.maximum(self.hit_at,self.ever_hit_at))/self.op['confidence_half_life_s'])
        confidence*=np.minimum(1.,.5+.1*self.hit_support)
        persistent=(self.time-self.stable_hit_at<=self.op['longterm_map_age_s'])&(confidence>=.2)
        recent=self.time-self.local_hit_at<=self.op['local_map_age_s']
        self.occupied[:]=(persistent|recent)&unresolved
        # Confidence decay alone never makes a formerly occupied cell free.
        expired_hit=np.isfinite(np.maximum(self.hit_at,self.ever_hit_at))&unresolved&~self.occupied
        self._expired_uncertain=expired_hit
        known=self.free_voxels()
        result.update(backend='dual_temporal_full_height_ray_map',
            local_age_s=self.op['local_map_age_s'],longterm_age_s=self.op['longterm_map_age_s'],
            free_cells=int(known.sum()),occupied_cells=int(self.occupied.sum()),
            longterm_obstacle_cells=int(self.raw_occupied.sum()),
            local_obstacle_cells=int(((self.time-self.local_hit_at<=self.op['local_map_age_s'])&unresolved).sum()),
            independently_cleared_cells=self.cleared_cells_total,
            confidence_is_probability=False,decay_creates_free=False,
            projection_shared_between_maps=True,source_height_preserved_for_clearing=True)
        self.map_layer_diagnostic={k:result[k] for k in ['local_age_s','longterm_age_s','local_obstacle_cells','longterm_obstacle_cells','independently_cleared_cells','confidence_is_probability','decay_creates_free']}
        self.stats=result;return result

    def free_voxels(self):
        if not hasattr(self,'stable_free_at'):return super().free_voxels()
        free=((self.time-self.local_free_at<=self.op['local_map_age_s'])|
              (self.time-self.stable_free_at<=self.op['longterm_map_age_s']))&~self.occupied
        if hasattr(self,'_expired_uncertain'):free&=~self._expired_uncertain
        if hasattr(self,'dirty_mask'):free&=~self.dirty_mask
        return free

    def qualify_coarse(self,indices,evaluation_time_s=None,evaluation_budget_m=None):
        indices=np.asarray(indices,int).reshape(-1,3);ij=indices[:,:2]
        inside=self.inside(ij)&(indices[:,2]==0);result=np.zeros(len(indices),bool)
        stamp=self.time if evaluation_time_s is None else evaluation_time_s
        q=(ij[inside,0],ij[inside,1],np.zeros(int(inside.sum()),int))
        result[inside]=((stamp-self.local_free_at[q]<=self.op['local_map_age_s'])|
            (stamp-self.stable_free_at[q]<=self.op['longterm_map_age_s']))&~self.occupied[q]
        inside=self.inside(ij)
        if hasattr(self,'_expired_uncertain'):
            result[inside]&=~self._expired_uncertain[ij[inside,0],ij[inside,1],0]
        if hasattr(self,'dirty_mask'):
            result[inside]&=~self.dirty_mask[ij[inside,0],ij[inside,1],0]
        return result

    def export_temporal(self):
        unresolved=self.hit_at>self.cleared_at
        local_hit=(self.time-self.local_hit_at<=self.op['local_map_age_s'])&unresolved
        local_free=(self.time-self.local_free_at<=self.op['local_map_age_s'])&~local_hit
        persistent_hit=(self.time-self.stable_hit_at<=self.op['longterm_map_age_s'])&unresolved
        persistent_free=(self.time-self.stable_free_at<=self.op['longterm_map_age_s'])&~persistent_hit
        if hasattr(self,'_expired_uncertain'):persistent_free&=~self._expired_uncertain
        if 'independent_map_observations' not in self.op:
            persistent_hit=self.raw_occupied;persistent_free=self.free_voxels()
        return dict(v4_local_free=local_free[:,:,0],v4_local_occupied=local_hit[:,:,0],
            v4_longterm_free=persistent_free[:,:,0],v4_longterm_occupied=persistent_hit[:,:,0],
            v4_cleared_at=self.cleared_at[:,:,0],v4_evidence_score_is_probability=np.array(False))
