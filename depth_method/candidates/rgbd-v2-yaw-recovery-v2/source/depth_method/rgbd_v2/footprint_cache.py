"""Conservative yaw templates including angular and cell-anchor uncertainty."""
import math
import numpy as np
from .contracts import frozen_array


class FootprintCache:
    def __init__(self, body, resolution, heading_bins=64):
        if heading_bins not in (32,64) or not math.isfinite(resolution) or resolution<=0:
            raise ValueError('Use a positive resolution and 32 or 64 heading bins')
        self.body=body;self.resolution=resolution;self.bins=heading_bins
        self.templates={};self.hits=0;self.misses=0
        self.yaw_radius=2*body.radius*math.sin(math.pi/(2*heading_bins))
        self.anchor_radius=math.sqrt(2)*resolution/2

    def cells(self,box,pose,origin):
        pose=np.asarray(pose,float);origin=np.asarray(origin,float)
        yaw=int(np.rint(pose[2]*self.bins/(2*math.pi)))%self.bins
        offsets=self.template(box,yaw)
        anchor=np.rint((pose[:2]-origin)/self.resolution-.5).astype(int)
        return offsets+anchor

    def template(self,box,yaw):
        key=(box.name,yaw)
        if key not in self.templates:
            # Template anchor is cell centre; pad for arbitrary exact start
            # phase and for every heading in this angle bin.
            offsets=self.body.footprint_cells(box,[0.,0.,yaw*2*math.pi/self.bins],
                [-self.resolution/2]*2,self.resolution,
                self.yaw_radius+self.anchor_radius)
            self.templates[key]=frozen_array(offsets,int);self.misses+=1
        else:self.hits+=1
        return self.templates[key]

