"""Measured-height slices. Spatial buckets never supply a return's height.

Original returns and their separate error AABBs are retained per source. No
convex hull is formed between unrelated surfaces. Capacity loss disables exact
negative answers; it never removes a persistent coarse obstacle.
"""
from collections import OrderedDict
import numpy as np
from scipy.spatial import cKDTree
from .occupied_refinement import envelope_intersects_prism,raster_envelopes


class HeightSliceIndex:
    def __init__(self, origin, resolution, shape, maximum_bytes=256*1024*1024,bands=(),
                 uncertainty_intersection='axis_aligned_envelope',lazy_spatial_index=False,covered_height_bands=None):
        self.origin=np.asarray(origin,float);self.resolution=np.asarray(resolution,float)
        self.shape=tuple(shape);self.maximum_bytes=int(maximum_bytes)
        if (self.origin.shape!=(3,) or self.resolution.shape!=(3,) or
                not np.isfinite([self.origin,self.resolution]).all() or
                (self.resolution<=0).any() or self.maximum_bytes<1):
            raise ValueError('Finite slice grid and positive capacity required')
        self.chunks=[];self.nbytes=0;self.complete=True;self.revision=0
        self.dropped_points=0;self._cells=OrderedDict()
        self._cell_bytes=0;self._cell_maximum_bytes=8*1024*1024
        self.bands=tuple(tuple(map(float,b)) for b in bands)
        if uncertainty_intersection not in ('axis_aligned_envelope','source_ray_segment'):
            raise ValueError('Unknown original measurement error geometry')
        self.uncertainty_intersection=uncertainty_intersection
        self.lazy_spatial_index=bool(lazy_spatial_index)
        self.covered_height_bands=None if covered_height_bands is None else tuple(tuple(map(float,b)) for b in covered_height_bands)
        self._projections=OrderedDict();self._projection_bytes=0
        self._projection_maximum_bytes=32*1024*1024;self.projection_builds=0;self.projection_hits=0

    def add(self,points,error,sequence,time_s,ray_origin=None):
        points=np.asarray(points,float).reshape(-1,3)
        error=np.broadcast_to(np.asarray(error,float),points.shape)
        if not np.isfinite([points,error]).all() or (error<0).any() or not np.isfinite(time_s):
            raise ValueError('Finite original point coordinates and nonnegative errors required')
        low,high=points-error,points+error
        keep=((high>=self.origin)&(low<=self.origin+np.asarray(self.shape)*self.resolution)).all(1)
        points=np.ascontiguousarray(points[keep]);error=np.ascontiguousarray(error[keep])
        if not len(points):return
        # Include the KD-tree index payload estimate; RSS is reported separately.
        cost=points.nbytes+error.nbytes+len(points)*32
        if self.nbytes+cost>self.maximum_bytes:
            self.complete=False;self.dropped_points+=len(points);self.revision+=1;self._cells.clear();self._cell_bytes=0;return
        points.setflags(write=False);error.setflags(write=False)
        if ray_origin is not None:
            ray_origin=np.asarray(ray_origin,float).copy()
            if ray_origin.shape!=(3,) or not np.isfinite(ray_origin).all():
                raise ValueError('Finite source camera origin required')
        self.chunks.append(dict(points=points,error=error,sequence=int(sequence),time_s=float(time_s),
            ray_origin=ray_origin,
            radius=float(np.linalg.norm(error,axis=1).max()),tree=None if self.lazy_spatial_index else cKDTree(points)))
        self.nbytes+=cost;self.revision+=1;self._cells.clear();self._cell_bytes=0
        for band in self.bands:self._project_chunk(len(self.chunks)-1,*band)

    def _cell_returns(self,index):
        key=tuple(map(int,index))
        if key in self._cells:
            self._cells.move_to_end(key);return self._cells[key]
        low=self.origin+np.asarray(index)*self.resolution;high=low+self.resolution
        center=(low+high)/2;radius=np.linalg.norm(self.resolution)/2
        found=[]
        for chunk in self.chunks:
            if chunk['tree'] is None:chunk['tree']=cKDTree(chunk['points'])
            ids=np.asarray(chunk['tree'].query_ball_point(center,radius+chunk['radius']+1e-12),int)
            if not len(ids):continue
            p=chunk['points'][ids];e=chunk['error'][ids]
            good=((p+e>=low-1e-12)&(p-e<=high+1e-12)).all(1)
            if good.any():found.append((chunk,p[good],e[good]))
        size=sum(p.nbytes+e.nbytes for _,p,e in found)
        if size<=self._cell_maximum_bytes:
            self._cells[key]=found;self._cell_bytes+=size
            while len(self._cells)>512 or self._cell_bytes>self._cell_maximum_bytes:
                _,removed=self._cells.popitem(last=False)
                self._cell_bytes-=sum(p.nbytes+e.nbytes for _,p,e in removed)
        return found

    def intersect(self,index,vertices):
        """Return one actual source envelope, never a union bridging a gap."""
        vertices=np.asarray(vertices,float);lo=vertices.min(0);hi=vertices.max(0)
        uncertain_hit=None
        for chunk,p,e in self._cell_returns(index):
            selected=np.flatnonzero(((p+e>=lo-1e-12)&(p-e<=hi+1e-12)).all(1))
            # Prefer nominal hits in diagnostics; an error-only hit remains a veto.
            nominal=selected[((p[selected]>=lo-1e-12)&(p[selected]<=hi+1e-12)).all(1)]
            hit=None;kind='MEASURED_POINT'
            for i in nominal:
                if envelope_intersects_prism(p[i],p[i],vertices):hit=i;break
            if hit is not None:
                return dict(low=p[hit]-e[hit],high=p[hit]+e[hit],point_xyz_m=p[hit],
                    kind=kind,first_sequence=chunk['sequence'],last_sequence=chunk['sequence'],
                    source_time_s=chunk['time_s'],independent_return_envelope=True)
            if uncertain_hit is not None:continue
            for i in selected:
                if not envelope_intersects_prism(p[i]-e[i],p[i]+e[i],vertices):continue
                geometry='axis_aligned_envelope'
                if self.uncertainty_intersection=='source_ray_segment' and chunk.get('ray_origin') is not None:
                    from .ray_geometry import segment_intersects_prism
                    delta=np.sign(p[i]-chunk['ray_origin'])*e[i]
                    if not segment_intersects_prism(p[i]-delta,p[i]+delta,vertices):continue
                    geometry='source_ray_segment'
                uncertain_hit=dict(low=p[i]-e[i],high=p[i]+e[i],point_xyz_m=p[i],
                    kind='MEASUREMENT_UNCERTAINTY',first_sequence=chunk['sequence'],last_sequence=chunk['sequence'],
                    source_time_s=chunk['time_s'],independent_return_envelope=True,error_geometry=geometry)
                break
        return uncertain_hit

    def _project_chunk(self,ordinal,low,high):
        key=(ordinal,float(low),float(high))
        if key in self._projections:
            self.projection_hits+=1;self._projections.move_to_end(key);return self._projections[key]
        self.projection_builds+=1;chunk=self.chunks[ordinal];p=chunk['points'];e=chunk['error']
        nominal=(p[:,2]>=low)&(p[:,2]<=high)
        k=np.floor((p[nominal]-self.origin)/self.resolution).astype(int)
        k=k[((k>=0)&(k<np.asarray(self.shape))).all(1)]
        flat=np.ravel_multi_index(tuple(k.T),self.shape)
        nominal_ids,counts=np.unique(flat,return_counts=True)
        crossing=(p[:,2]+e[:,2]>=low-1e-12)&(p[:,2]-e[:,2]<=high+1e-12)
        a=p[crossing]-e[crossing];b=p[crossing]+e[crossing]
        # Exact closed-band clipping precedes coarse indexing. A near-contact
        # tolerance may add a conservative error cell, never a measured point.
        a[:,2]=np.maximum(a[:,2],low);b[:,2]=np.minimum(b[:,2],high)
        good=(b>=a).all(1)
        uncertainty_ids,_,_=raster_envelopes(a[good],b[good],self.resolution,self.origin,np.asarray(self.shape))
        result=(nominal_ids,counts,uncertainty_ids);size=sum(x.nbytes for x in result)
        if size<=self._projection_maximum_bytes:
            self._projections[key]=result;self._projection_bytes+=size
            while self._projection_bytes>self._projection_maximum_bytes:
                _,old=self._projections.popitem(last=False);self._projection_bytes-=sum(x.nbytes for x in old)
        return result

    def project(self,low,high,occupied=None):
        """Closed height band, selected BEFORE XY rasterization.

        ``measured`` is exact point membership; ``uncertain`` is the separate
        conservative error projection, never an assertion of a measured point.
        Missing detail is exposed to callers by ``complete``.
        """
        if not np.isfinite([low,high]).all() or high<low:raise ValueError('Invalid slice interval')
        measured=np.zeros(self.shape[:2],bool);uncertain=measured.copy();count=0
        for ordinal in range(len(self.chunks)):
            nominal_ids,counts,uncertainty_ids=self._project_chunk(ordinal,low,high)
            active=np.ones(len(nominal_ids),bool) if occupied is None else occupied.ravel()[nominal_ids]
            count+=int(counts[active].sum())
            measured.ravel()[nominal_ids[active]//self.shape[2]]=True
            active=np.ones(len(uncertainty_ids),bool) if occupied is None else occupied.ravel()[uncertainty_ids]
            uncertain.ravel()[uncertainty_ids[active]//self.shape[2]]=True
        return dict(measured=measured,uncertain=uncertain&~measured,point_count=count,
                    height_m=[float(low),float(high)],complete=self.complete and self.covers_height(low,high),revision=self.revision)

    def covers_height(self,low,high):
        return self.covered_height_bands is None or any(low>=a-1e-12 and high<=b+1e-12 for a,b in self.covered_height_bands)

    def stats(self):
        return dict(sources=len(self.chunks),points=sum(len(c['points']) for c in self.chunks),
            estimated_payload_and_index_bytes=self.nbytes,maximum_bytes=self.maximum_bytes,
            complete=self.complete,dropped_points=self.dropped_points,
            cell_query_cache_payload_bytes=self._cell_bytes,
            projection_cache_payload_bytes=self._projection_bytes,
            projection_builds=self.projection_builds,projection_cache_hits=self.projection_hits,
            height_from_original_coordinates=True,merged_vertical_gaps=False,
            uncertainty_intersection=self.uncertainty_intersection,
            complete_raw_3d_index=self.complete and self.covered_height_bands is None,
            covered_height_bands_m=self.covered_height_bands)
