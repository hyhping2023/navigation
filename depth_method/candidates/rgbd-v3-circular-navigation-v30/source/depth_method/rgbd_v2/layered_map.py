"""Complete-height projection: any occupied, ALL free, otherwise unknown."""
from dataclasses import dataclass
import numpy as np
import cv2
from .contracts import State, Query, Version, frozen_array
from .footprint_cache import FootprintCache


@dataclass(frozen=True)
class Snapshot:
    occupied: np.ndarray
    free: np.ndarray
    pending: np.ndarray
    origin: tuple
    resolution: tuple
    time_s: float
    valid_until_s: float
    version: Version
    free_until: np.ndarray | None = None
    height_slices: tuple | None = None
    height_free: tuple | None = None

    @classmethod
    def create(cls,occupied,free,origin,resolution,time_s,valid_until_s,version,pending=None,free_until=None):
        occupied=frozen_array(occupied,bool);free=frozen_array(free,bool)
        pending=frozen_array(np.zeros_like(occupied) if pending is None else pending,bool)
        origin=tuple(map(float,origin));resolution=tuple(map(float,resolution))
        if (occupied.ndim!=3 or free.shape!=occupied.shape or pending.shape!=occupied.shape or
                min(occupied.shape)<=0 or len(origin)!=3 or len(resolution)!=3 or
                not np.isfinite([*origin,*resolution,time_s,valid_until_s]).all() or
                min(resolution)<=0 or valid_until_s<time_s or
                abs(resolution[0]-resolution[1])>1e-12):
            raise ValueError('Invalid immutable evidence snapshot')
        # Occupied veto is unconditional even for inconsistent input labels.
        free=frozen_array(free&~occupied&~pending,bool)
        deadline=np.full(occupied.shape,float(valid_until_s)) if free_until is None else np.asarray(free_until,float)
        if deadline.shape!=occupied.shape or np.isnan(deadline).any() or np.isposinf(deadline).any():
            raise ValueError('Invalid evidence deadline volume')
        free=frozen_array(free&(deadline>=time_s),bool)
        deadline=frozen_array(np.where(free,np.minimum(deadline,valid_until_s),-np.inf),float)
        return cls(occupied,free,pending,origin,resolution,float(time_s),float(valid_until_s),version,deadline)


class LayeredMap:
    def __init__(self,body,heading_bins=64,incremental_slices=False,eager_heading_masks=True):
        self.body=body;self.heading_bins=heading_bins
        self.incremental_slices=bool(incremental_slices);self.eager_heading_masks=bool(eager_heading_masks)
        self.snapshot=None;self.layers=[];self.footprints=None;self.builds=0
        self.queries=0;self.fast_passes=0;self.refinements=0
        self.free_masks={};self.mask_builds=0
        self.deadlines={}
        self.incremental_updates=0;self.mask_region_updates=0;self.last_dirty_columns=0

    def update(self,snapshot):
        if snapshot.version.body!=self.body.signature:raise ValueError('Body version mismatch')
        previous=self.snapshot;old_layers=self.layers;old_deadlines=self.deadlines
        if snapshot.free_until is None:raise ValueError('Construct snapshots with qualified evidence deadlines')
        compatible=(previous is not None and previous.origin==snapshot.origin and
            previous.resolution==snapshot.resolution and previous.occupied.shape==snapshot.occupied.shape and
            previous.version.geometry==snapshot.version.geometry and
            previous.version.calibration==snapshot.version.calibration and
            previous.version.body==snapshot.version.body and previous.version.session==snapshot.version.session)
        dirty=None
        if compatible:
            dirty=((previous.occupied!=snapshot.occupied)|(previous.free!=snapshot.free)|
                   (previous.pending!=snapshot.pending)|(previous.free_until!=snapshot.free_until)).any(2)
        self.last_dirty_columns=int(dirty.sum()) if dirty is not None else int(np.prod(snapshot.occupied.shape[:2]))
        self.snapshot=snapshot;self.layers=[];self.deadlines={};r=np.asarray(snapshot.resolution)
        if not compatible:self.free_masks.clear()
        if self.footprints is None or self.footprints.resolution!=r[0]:
            self.footprints=FootprintCache(self.body,r[0],self.heading_bins)
        low=snapshot.origin[2];high=low+snapshot.occupied.shape[2]*r[2]
        self.height_audit=self.body.audit_height(low,high)
        zlo=low+np.arange(snapshot.occupied.shape[2])*r[2];zhi=zlo+r[2]
        for index,box in enumerate(self.body.boxes):
            a,b=self.body.z_bounds(box)
            selected=np.flatnonzero((zhi>=a-1e-12)&(zlo<=b+1e-12))
            deadline=(snapshot.free_until[:,:,selected].min(2) if len(selected) else
                      np.full(snapshot.occupied.shape[:2],-np.inf))
            # Round down before float32 morphology: rounding must never extend
            # an original source's age or nominal-budget validity.
            deadline=np.nextafter(deadline.astype(np.float32),np.float32(-np.inf))
            self.deadlines[box.name]=deadline
            # Contact cells are included. No out-of-domain height can be
            # hidden by clipping the selected z-index array.
            if snapshot.height_slices is not None:
                projection=snapshot.height_slices[index]
                occupied=np.asarray(projection['measured'],bool).copy()
                uncertain=np.asarray(projection['uncertain'],bool)
                free=(snapshot.free[:,:,selected].all(2) if len(selected) else np.zeros_like(occupied))
                pending=uncertain.copy()
                if snapshot.height_free is not None:
                    coverage=snapshot.height_free[index]
                    if not np.array_equal(coverage['height_m'],np.array([a,b])):
                        raise ValueError('Exact height-free coverage mismatch')
                    ray_deadline=np.asarray(coverage['free_until'],float)
                    if ray_deadline.shape!=occupied.shape or np.isnan(ray_deadline).any() or np.isposinf(ray_deadline).any():
                        raise ValueError('Invalid exact-height free deadline')
                    deadline=np.maximum(deadline,ray_deadline)
                    deadline=np.nextafter(deadline.astype(np.float32),np.float32(-np.inf))
                    free|=ray_deadline>=snapshot.time_s
                    pending|=np.asarray(coverage['pending'],bool)&~free
                if not projection['complete']:
                    pending|=snapshot.occupied[:,:,selected].any(2)&~occupied
                pending&=~occupied
                free&=~(occupied|pending)
                deadline=np.where(free,deadline,-np.inf).astype(np.float32)
                self.deadlines[box.name]=deadline
                # Slice changes matter even when coarse occupancy is unchanged.
                # The heading field depends on the final qualified deadline,
                # including measured and uncertainty vetoes, rather than the
                # coarse dirty mask alone.
                if (self.incremental_slices and compatible and previous.height_slices is not None):
                    changed=deadline!=old_deadlines[box.name]
                    if changed.any():
                        for yaw in range(self.heading_bins):
                            if (box.name,yaw) in self.free_masks:
                                self._update_free_region(box,yaw,deadline,changed)
                else:
                    for yaw in range(self.heading_bins):self.free_masks.pop((box.name,yaw),None)
            elif compatible and np.array_equal(old_layers[index][1],selected):
                occupied=old_layers[index][2].copy();free=old_layers[index][3].copy();pending=old_layers[index][4].copy()
                changed=np.column_stack(np.nonzero(dirty))
                if len(changed) and len(selected):
                    volume=(changed[:,0,None],changed[:,1,None],selected)
                    idx=tuple(changed.T)
                    occupied[idx]=snapshot.occupied[volume].any(1)
                    free[idx]=snapshot.free[volume].all(1)&~occupied[idx]
                    pending[idx]=snapshot.pending[volume].any(1)&~occupied[idx]
                free_changed=deadline!=old_deadlines[box.name]
                if free_changed.any():
                    for yaw in range(self.heading_bins):
                        if (box.name,yaw) in self.free_masks:
                            self._update_free_region(box,yaw,deadline,free_changed)
            elif len(selected):
                occupied=snapshot.occupied[:,:,selected].any(2)
                free=snapshot.free[:,:,selected].all(2)&~occupied
                pending=snapshot.pending[:,:,selected].any(2)&~occupied
            else:
                occupied=np.zeros(snapshot.occupied.shape[:2],bool)
                free=np.zeros_like(occupied);pending=np.zeros_like(occupied)
            self.layers.append((box,selected,occupied,free,pending))
        self.builds+=1
        if compatible:self.incremental_updates+=1
        # Geometry kernels are reusable across observations. Build the cheap
        # 2D fields at update time so the first query for a heading has the
        # same bounded work as the later ones. The benchmark counts this work.
        if self.eager_heading_masks and self.height_audit['full_padded_volume_covered']:
            for box,z,occupied,free,pending in self.layers:
                for yaw in range(self.heading_bins):self._free_field(box,yaw,deadline=self.deadlines[box.name])

    def _update_free_region(self,box,yaw,deadline,changed):
        offsets=self.footprints.template(box,yaw)
        low=np.minimum(offsets.min(0),0);high=np.maximum(offsets.max(0),0)
        indices=np.column_stack(np.nonzero(changed));shape=np.asarray(deadline.shape)
        first=np.maximum(0,indices.min(0)-high);last=np.minimum(shape,indices.max(0)-low+1)
        input_first=np.maximum(0,first+low);input_last=np.minimum(shape,last+high)
        if (last<=first).any():return
        kernel=np.zeros(high-low+1,np.uint8);kernel[tuple((offsets-low).T)]=1
        roi=deadline[input_first[0]:input_last[0],input_first[1]:input_last[1]]
        field=cv2.erode(roi,kernel,anchor=(-int(low[1]),-int(low[0])),
                       borderType=cv2.BORDER_CONSTANT,borderValue=float('-inf'))
        a=first-input_first;b=last-input_first
        self.free_masks[(box.name,yaw)][first[0]:last[0],first[1]:last[1]]=field[a[0]:b[0],a[1]:b[1]]
        self.mask_region_updates+=1

    def _free_field(self,box,yaw,deadline):
        key=(box.name,yaw)
        if key not in self.free_masks:
            offsets=self.footprints.template(box,yaw)
            low=np.minimum(offsets.min(0),0);high=np.maximum(offsets.max(0),0)
            kernel=np.zeros(high-low+1,np.uint8)
            kernel[tuple((offsets-low).T)]=1
            field=cv2.erode(deadline,kernel,
                anchor=(-int(low[1]),-int(low[0])),
                borderType=cv2.BORDER_CONSTANT,borderValue=float('-inf'))
            self.free_masks[key]=field;self.mask_builds+=1
        return self.free_masks[key]

    def _query(self,pose,evaluation_time_s,templates):
        s=self.snapshot
        if s is None:return Query(State.PENDING,'v2_snapshot_pending')
        if not self.height_audit['full_padded_volume_covered']:
            return Query(State.OUT_OF_MAP,'v2_full_padded_height_out_of_map',version=s.version)
        if not s.time_s<=evaluation_time_s<=s.valid_until_s:
            return Query(State.PENDING,'v2_snapshot_time_not_qualified',version=s.version)
        missing=[];pending=False;shape=np.asarray(s.occupied.shape[:2])
        for box,z,occupied,free,calculating in self.layers:
            cells=(self.footprints.cells(box,pose,s.origin[:2]) if templates else
                   self.body.footprint_cells(box,pose,s.origin[:2],s.resolution[0]))
            if ((cells<0)|(cells>=shape)).any():
                return Query(State.OUT_OF_MAP,'v2_footprint_out_of_map',box.name,version=s.version,
                             conservative_envelope=templates)
            idx=tuple(cells.T)
            if occupied[idx].any():
                hits=cells[occupied[idx]]
                row,k=np.nonzero(s.occupied[hits[:,0,None],hits[:,1,None],z])
                points=(np.asarray(s.origin)+np.column_stack((hits[row],z[k]))*s.resolution+
                        np.asarray(s.resolution)/2).tolist()
                return Query(State.OCCUPIED,'v2_measured_obstacle',box.name,
                             tuple(points),version=s.version,conservative_envelope=templates)
            unknown=cells[~free[idx]|(self.deadlines[box.name][idx]<evaluation_time_s)]
            pending|=bool(calculating[idx].any())
            if len(unknown):
                row,k=np.nonzero(~s.free[unknown[:,0,None],unknown[:,1,None],z]|
                                 (s.free_until[unknown[:,0,None],unknown[:,1,None],z]<evaluation_time_s))
                points=(np.asarray(s.origin)+np.column_stack((unknown[row],z[k]))*s.resolution+
                        np.asarray(s.resolution)/2)
                missing.extend(map(tuple,points))
                # A measured-slice veto can invalidate a column whose coarse
                # volume still looks free. Do not lose it when the 3D coarse
                # missing-cell list is empty (or only covers other columns).
                represented=np.zeros(len(unknown),bool);represented[row]=True
                if (~represented).any():
                    xy=np.asarray(s.origin[:2])+(unknown[~represented]+.5)*np.asarray(s.resolution[:2])
                    low,high=self.body.z_bounds(box)
                    missing.extend(map(tuple,np.column_stack((xy,np.full(len(xy),(low+high)/2)))))
        if missing:
            return Query(State.PENDING if pending else State.UNKNOWN,
                         'v2_proof_pending' if pending else 'v2_unobserved_required_volume',
                         missing_xyz=tuple(missing),version=s.version,conservative_envelope=templates)
        return Query(State.FREE,'v2_layered_body_certified',version=s.version,conservative_envelope=templates)

    def try_certify_body(self,pose,evaluation_time_s=None):
        """Cheap complete positive proof; a miss has no negative authority."""
        pose=np.asarray(pose,float)
        if pose.shape!=(3,) or not np.isfinite(pose).all():raise ValueError('Finite SE2 pose required')
        self.queries+=1
        if evaluation_time_s is None:evaluation_time_s=self.snapshot.time_s if self.snapshot else 0.
        s=self.snapshot
        if (s is not None and self.height_audit['full_padded_volume_covered'] and
                s.time_s<=evaluation_time_s<=s.valid_until_s):
            yaw=int(np.rint(pose[2]*self.heading_bins/(2*np.pi)))%self.heading_bins
            anchor=np.rint((pose[:2]-s.origin[:2])/s.resolution[0]-.5).astype(int)
            if ((anchor>=0)&(anchor<np.asarray(s.occupied.shape[:2]))).all():
                safe=True
                for box,z,occupied,free,pending in self.layers:
                    safe&=bool(self._free_field(box,yaw,self.deadlines[box.name])[tuple(anchor)]>=evaluation_time_s)
                    if not safe:break
                if safe:
                    self.fast_passes+=1
                    return Query(State.FREE,'v2_oriented_layer_masks_certified',
                                 version=s.version,conservative_envelope=True)
        return None

    def check_body(self,pose,evaluation_time_s=None):
        result=self.try_certify_body(pose,evaluation_time_s)
        if result is not None:return result
        if evaluation_time_s is None:evaluation_time_s=self.snapshot.time_s if self.snapshot else 0.
        # A conservative template can reject an otherwise safe exact pose.
        # Refine before declaring an obstacle, physical unknown or boundary.
        self.refinements+=1
        return self._query(pose,evaluation_time_s,False)

    def stats(self):
        return dict(builds=self.builds,queries=self.queries,fast_passes=self.fast_passes,
                    refinements=self.refinements,height_audit=getattr(self,'height_audit',None),
                    template_hits=0 if self.footprints is None else self.footprints.hits,
                    template_misses=0 if self.footprints is None else self.footprints.misses,
                    oriented_mask_builds=self.mask_builds,incremental_updates=self.incremental_updates,
                    mask_region_updates=self.mask_region_updates,last_dirty_columns=self.last_dirty_columns,
                    incremental_height_slices=self.incremental_slices,eager_heading_masks=self.eager_heading_masks)
