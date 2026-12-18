"""Full padded rotation with exact cell extents and existing C1 certificates."""
import math

import numpy as np
from scipy import ndimage


class RotationClearance:
    def __init__(self,grid,checker):
        self.grid,self.checker=grid,checker
        a,b,c,d=grid.config['robot']['footprint_xy_m'];pad=checker.margin
        corners=np.array([[a-pad,b-pad],[a-pad,d+pad],[c+pad,b-pad],[c+pad,d+pad]])
        corner=corners[np.argmax(np.linalg.norm(corners,axis=1))]
        self.radius=float(np.linalg.norm(corner));self.corner_angle=math.atan2(corner[1],corner[0])
        reach=int(math.ceil(self.radius/grid.resolution))+1
        offsets=np.indices((2*reach+1,2*reach+1)).transpose(1,2,0)-reach
        nearest=np.maximum(abs(offsets)*grid.resolution-grid.resolution/2.,0.)
        kernel=np.linalg.norm(nearest,axis=2)<=self.radius+1e-9
        self.offsets=offsets[kernel]
        self.known=ndimage.binary_erosion(checker.known,structure=kernel,border_value=0)
        self.free=ndimage.binary_erosion(checker.known&~checker.occupied,structure=kernel,border_value=0)
        self.cache={};self.rechecks=0

    def clear(self,xy):
        xy=np.asarray(xy,float);key=tuple(xy)
        if key in self.cache:return self.cache[key]
        cell=self.grid.cells(xy)
        if not self.grid.inside(cell):return False
        centered=np.max(abs(xy-self.grid.xy(cell)))<1e-9
        if centered and self.free[tuple(cell)]:
            self.cache[key]=True;return True
        if centered:
            if not self.known[tuple(cell)]:self.cache[key]=False;return False
            rays=getattr(self.grid,'ray_refinement',None)
            if rays is None or rays.current is None or rays.prior() is None:
                self.cache[key]=False;return False
            cells=cell+self.offsets;inside=self.grid.inside(cells);cells=cells[inside]
            bad=cells[self.checker.occupied[tuple(cells.T)]]
            if len(bad):
                delta=self.grid.xy(bad)-xy
                nearest=np.sign(delta)*np.maximum(abs(delta)-self.grid.resolution/2.,0.)
                vector=nearest[np.argmin(np.linalg.norm(nearest,axis=1))]
                heading=math.atan2(vector[1],vector[0])-self.corner_angle
                # A real occupied cell intersecting the rotation disk must
                # reject this corner-facing pose. Only a valid existing C1
                # certificate can make it worth replaying the whole turn.
                if not self.checker.batch_poses([[*xy,heading]],require_known=True).all():
                    self.cache[key]=False;return False
        count=int(math.ceil(2*math.pi/.03))+1
        poses=np.column_stack((np.tile(xy,(count,1)),np.linspace(-math.pi,math.pi,count)))
        self.rechecks+=1
        result=bool(self.checker.batch_poses(poses,require_known=True).all())
        self.cache[key]=result;return result
