"""Observed support diagnostics only: fitting a plane never creates free space."""
import numpy as np


class ObservedGround:
    def __init__(self,resolution,origin,height_band=.06):
        self.resolution=resolution;self.origin=np.asarray(origin);self.height_band=height_band
        self.cells={};self.latest={}

    def update(self,points,uncertainty,sequence,time_s):
        # The current contract assumes a level z=0 floor. This is an observed
        # band report, not an estimator allowed to move the floor or erase hits.
        chosen=np.abs(points[:,2])<=self.height_band
        floor=points[chosen];error=uncertainty[chosen]
        if len(floor):
            keys=np.floor((floor[:,:2]-self.origin[:2])/self.resolution).astype(int)
            offset=keys.min(0);span=int(keys[:,1].max()-offset[1]+1)
            codes=(keys[:,0]-offset[0])*span+keys[:,1]-offset[1]
            unique_codes,inverse=np.unique(codes,return_inverse=True)
            unique=np.column_stack((unique_codes//span+offset[0],unique_codes%span+offset[1]))
            lo=np.full(len(unique),np.inf);hi=-lo.copy()
            np.minimum.at(lo,inverse,floor[:,2]-error[:,2])
            np.maximum.at(hi,inverse,floor[:,2]+error[:,2])
            for key,a,b in zip(unique,lo,hi):self.cells[tuple(key)]=(float(a),float(b),int(sequence),float(time_s))
        self.latest=dict(sequence=int(sequence),time_s=float(time_s),observed_band_points=int(chosen.sum()),
            measured_height_median_m=None if not len(floor) else float(np.median(floor[:,2])),
            measured_height_p95_absolute_m=None if not len(floor) else float(np.percentile(abs(floor[:,2]),95)),
            classification='observed_near_ground_band_not_certified_support',
            creates_free_space=False,removes_occupied_returns=False)

    def export(self,now,max_age):
        rows=[(*key,*value) for key,value in self.cells.items() if 0<=now-value[3]<=max_age]
        return np.asarray(rows,float).reshape(-1,6)
