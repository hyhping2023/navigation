"""Retain occupied uncertainty bounds independently of coarse voxel labels.

Bounds accumulate until the parent cell passes the original measured clearing
policy. A forgotten source never makes a persistent occupied cell smaller.
"""
import math
import numpy as np
from femto_dev.stage2_body import clip_rectangle


def grouped_return_bounds(points, error, resolution, origin):
    points=np.asarray(points,float).reshape(-1,3)
    error=np.broadcast_to(np.asarray(error,float),points.shape)
    if not np.isfinite([points,error]).all() or (error<0).any():
        raise ValueError('Finite measured return envelopes required')
    if not len(points):return np.empty((0,3)),np.empty((0,3))
    nominal=np.floor((points-origin)/resolution).astype(np.int64)
    offset=nominal.min(0);span=nominal.max(0)-offset+1
    if math.prod(map(int,span))>np.iinfo(np.int64).max:raise ValueError('Return range exceeds index capacity')
    shifted=nominal-offset
    code=(shifted[:,0]*span[1]+shifted[:,1])*span[2]+shifted[:,2]
    order=np.argsort(code,kind='stable');sorted_code=code[order]
    first=np.r_[0,np.flatnonzero(sorted_code[1:]!=sorted_code[:-1])+1]
    return np.minimum.reduceat((points-error)[order],first,axis=0),np.maximum.reduceat((points+error)[order],first,axis=0)


def raster_envelopes(low,high,resolution,origin,shape):
    """Conservative union of original uncertainty AABBs inside each coarse cell."""
    low=np.asarray(low,float).reshape(-1,3);high=np.asarray(high,float).reshape(-1,3)
    if not len(low):return np.empty(0,np.int64),low,high
    a=np.floor(np.nextafter((low-origin)/resolution,-np.inf)).astype(np.int64)
    b=np.floor(np.nextafter((high-origin)/resolution,np.inf)).astype(np.int64)
    span=b-a+1;maximum=span.max(0)
    if np.prod(maximum)>4096:raise ValueError('Unbounded uncertainty raster')
    ids=[];lows=[];highs=[]
    for i in range(int(maximum[0])):
        for j in range(int(maximum[1])):
            for k in range(int(maximum[2])):
                offset=np.array([i,j,k]);keys=a+offset
                good=(offset<span).all(1)&((keys>=0)&(keys<shape)).all(1)
                if not good.any():continue
                cell_low=origin+keys[good]*resolution
                ids.append(np.ravel_multi_index(tuple(keys[good].T),shape))
                lows.append(np.maximum(low[good],cell_low))
                highs.append(np.minimum(high[good],cell_low+resolution))
    if not ids:return np.empty(0,np.int64),np.empty((0,3)),np.empty((0,3))
    ids=np.concatenate(ids);order=np.argsort(ids,kind='stable');ids=ids[order]
    first=np.r_[0,np.flatnonzero(ids[1:]!=ids[:-1])+1]
    return (ids[first],np.minimum.reduceat(np.concatenate(lows)[order],first,axis=0),
            np.maximum.reduceat(np.concatenate(highs)[order],first,axis=0))


def envelope_intersects_prism(low,high,vertices):
    """Closed contact is a conflict; separation must be proved, never rounded in."""
    vertices=np.asarray(vertices,float)
    if high[2]<vertices[:,2].min()-1e-12 or low[2]>vertices[:,2].max()+1e-12:return False
    polygon=vertices[::2,:2]
    return bool(len(clip_rectangle(polygon,low[:2],high[:2])))


class OccupiedEnvelopeStore:
    def __init__(self):
        self.ids=np.empty(0,np.int64);self.low=np.empty((0,3));self.high=self.low.copy()
        self.first=np.empty(0,np.int64);self.last=self.first.copy();self.revision=0

    def discard_cleared(self,occupied):
        keep=occupied.ravel()[self.ids]
        if not keep.all():
            self.ids=self.ids[keep];self.low=self.low[keep];self.high=self.high[keep]
            self.first=self.first[keep];self.last=self.last[keep];self.revision+=1

    def add(self,ids,low,high,sequence):
        ids=np.asarray(ids,np.int64)
        if not len(ids):return
        combined=np.union1d(self.ids,ids)
        a=np.searchsorted(combined,self.ids);b=np.searchsorted(combined,ids)
        lows=np.full((len(combined),3),np.inf);highs=-lows.copy()
        first=np.full(len(combined),np.iinfo(np.int64).max,np.int64)
        last=np.full(len(combined),-1,np.int64)
        lows[a]=self.low;highs[a]=self.high;first[a]=self.first;last[a]=self.last
        lows[b]=np.minimum(lows[b],low);highs[b]=np.maximum(highs[b],high)
        first[b]=np.minimum(first[b],sequence);last[b]=np.maximum(last[b],sequence)
        self.ids,self.low,self.high,self.first,self.last=combined,lows,highs,first,last
        self.revision+=1

    def get(self,key):
        index=int(np.searchsorted(self.ids,key))
        if index==len(self.ids) or self.ids[index]!=key:return None
        return dict(low=self.low[index],high=self.high[index],
                    first_sequence=int(self.first[index]),last_sequence=int(self.last[index]))

    @property
    def nbytes(self):
        return sum(x.nbytes for x in (self.ids,self.low,self.high,self.first,self.last))
