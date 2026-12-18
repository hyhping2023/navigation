"""Sparse occupied volumes. Compression never replaces a cell by a naked point."""
import math
from collections import OrderedDict
import numpy as np
from .contracts import frozen_array


def unique_keys(keys):
    keys=np.asarray(keys,np.int64).reshape(-1,3)
    if not len(keys):return keys
    low=keys.min(0);span=keys.max(0)-low+1
    if math.prod(map(int,span))>np.iinfo(np.int64).max:
        return np.unique(keys,axis=0)
    shifted=keys-low
    code=(shifted[:,0]*span[1]+shifted[:,1])*span[2]+shifted[:,2]
    value=np.unique(code)
    return np.column_stack((value//(span[1]*span[2]),value//span[2]%span[1],value%span[2]))+low


class OccupiedVoxelIndex:
    def __init__(self, resolution=.05, origin=(0.,0.,0.),maximum_sources=1201):
        self.resolution=float(resolution);self.origin=np.asarray(origin,float)
        if (not math.isfinite(self.resolution) or self.resolution<=0 or
                self.origin.shape!=(3,) or not np.isfinite(self.origin).all()):
            raise ValueError('Invalid voxel geometry')
        if maximum_sources<1:raise ValueError('Positive source capacity required')
        self.maximum_sources=int(maximum_sources)
        self.sources=OrderedDict();self.last_sequence=-1
        self.hits={}
        self.revision=0

    def keys_for_bounds(self, low, high, chunk=2048):
        low=np.asarray(low,float).reshape(-1,3);high=np.asarray(high,float).reshape(-1,3)
        if low.shape!=high.shape or not np.isfinite([low,high]).all() or (high<low).any():
            raise ValueError('Finite, ordered volume bounds are required')
        parts=[]
        for first in range(0,len(low),chunk):
            a=np.floor(np.nextafter((low[first:first+chunk]-self.origin)/self.resolution,-np.inf)).astype(np.int64)
            b=np.floor(np.nextafter((high[first:first+chunk]-self.origin)/self.resolution,np.inf)).astype(np.int64)
            span=b-a+1
            maximum=span.max(0) if len(span) else np.zeros(3,int)
            if np.prod(maximum)>4096:
                raise ValueError('Occupancy uncertainty volume exceeds bounded index work')
            for i in range(int(maximum[0])):
                for j in range(int(maximum[1])):
                    for k in range(int(maximum[2])):
                        offset=np.array([i,j,k]);valid=(offset<span).all(1)
                        if valid.any():parts.append(a[valid]+offset)
        return unique_keys(np.concatenate(parts)) if parts else np.empty((0,3),np.int64)

    def add_returns(self, sequence, points, error_xyz=0.):
        """Every valid caller-supplied return's uncertainty AABB is retained.

        The sensor adapter owns validity and self-return filtering. Invalid
        values fail explicitly rather than silently changing source coverage.
        """
        if sequence<=self.last_sequence:
            raise ValueError('An immutable observation source cannot be replaced')
        keys=self.keys_for_returns(points,error_xyz)
        self.sources[sequence]=frozen_array(keys,np.int64)
        for key in map(tuple,keys):self.hits[key]=sequence
        while len(self.sources)>self.maximum_sources:self.sources.popitem(last=False)
        self.last_sequence=sequence;self.revision+=1
        return keys

    def keys_for_returns(self,points,error_xyz=0.):
        points=np.asarray(points,float).reshape(-1,3)
        error=np.broadcast_to(np.asarray(error_xyz,float),points.shape)
        if not np.isfinite([points,error]).all() or (error<0).any():
            raise ValueError('Invalid measured returns or uncertainty')
        low=points-error;high=points+error
        if len(points):
            # Aggregate uncertainty bounds within each nominal occupied cell
            # before rasterization. The bounding union can only add volume.
            nominal=np.floor((points-self.origin)/self.resolution).astype(np.int64)
            offset=nominal.min(0);span=nominal.max(0)-offset+1;shifted=nominal-offset
            if math.prod(map(int,span))>np.iinfo(np.int64).max:
                raise ValueError('Source coordinate range exceeds bounded index encoding')
            code=(shifted[:,0]*span[1]+shifted[:,1])*span[2]+shifted[:,2]
            order=np.argsort(code,kind='stable');sorted_code=code[order]
            first=np.r_[0,np.flatnonzero(sorted_code[1:]!=sorted_code[:-1])+1]
            grouped_low=np.minimum.reduceat(low[order],first,axis=0)
            grouped_high=np.maximum.reduceat(high[order],first,axis=0)
            low,high=grouped_low,grouped_high
        return self.keys_for_bounds(low,high)

    def bounds(self, keys=None):
        keys=np.asarray(list(self.hits) if keys is None else keys,np.int64).reshape(-1,3)
        low=self.origin+keys*self.resolution
        return low,low+self.resolution

    def occupied_keys(self):
        return np.asarray(list(self.hits),np.int64).reshape(-1,3)

    @staticmethod
    def aggregate(child_states):
        """0 unknown, 1 proven free, 2 occupied; unknown is never averaged out."""
        states=np.asarray(child_states)
        if not len(states):return 0
        if np.any(states==2):return 2
        return 1 if np.all(states==1) else 0

