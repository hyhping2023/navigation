"""Full upright box intervals and conservative, offset-aware XY footprints."""
from dataclasses import dataclass
import hashlib
import json
import math
import numpy as np


@dataclass(frozen=True)
class Box:
    name: str
    center: tuple
    size: tuple


class BodyModel:
    def __init__(self, boxes, margin=.04, vertical_padding=None):
        self.margin = float(margin)
        self.vertical_padding=tuple([self.margin,self.margin] if vertical_padding is None else map(float,vertical_padding))
        if len(self.vertical_padding)!=2 or not np.isfinite(self.vertical_padding).all() or min(self.vertical_padding)<0:
            raise ValueError('Nonnegative lower/upper vertical padding required')
        if not math.isfinite(self.margin) or self.margin < 0 or not boxes:
            raise ValueError('A finite, nonnegative margin and body boxes are required')
        self.boxes = tuple(Box(str(b.get('name',f'body_{i}')),
                               tuple(map(float,b['center'])), tuple(map(float,b['size'])))
                           for i,b in enumerate(boxes))
        for b in self.boxes:
            if (len(b.center)!=3 or len(b.size)!=3 or
                    not np.isfinite([*b.center,*b.size]).all() or min(b.size)<=0):
                raise ValueError('Invalid upright body box')
        if len({b.name for b in self.boxes}) != len(self.boxes):
            raise ValueError('Body names must be unique')
        self.signature = hashlib.sha256(json.dumps(
            dict(boxes=[b.__dict__ for b in self.boxes],margin=self.margin,vertical_padding=self.vertical_padding),
            sort_keys=True).encode()).hexdigest()
        self.radius = max(np.linalg.norm(b.center[:2]) +
                          np.linalg.norm(np.asarray(b.size[:2])/2+self.margin)
                          for b in self.boxes)

    @classmethod
    def from_config(cls, config):
        return cls(config['robot']['collision_boxes_base'],
                   config['robot']['obstacle_margin_m'],vertical_padding_from_config(config))

    def z_bounds(self, box):
        low=box.center[2]-box.size[2]/2-self.vertical_padding[0]
        high=box.center[2]+box.size[2]/2+self.vertical_padding[1]
        # Reconstructing a 20 mm lower face from center/size can yield
        # 0.020000000000000004. One outward ULP preserves closed contact.
        if self.vertical_padding==(0.,0.):
            low=float(np.nextafter(low,-np.inf));high=float(np.nextafter(high,np.inf))
        return low,high

    def audit_height(self, low, high):
        if not np.isfinite([low,high]).all() or high<=low:
            raise ValueError('Invalid map height interval')
        failures=[]
        for b in self.boxes:
            lo,hi=self.z_bounds(b)
            if lo < low-1e-10 or hi > high+1e-10:
                failures.append(dict(box=b.name,required_z_m=[lo,hi],map_z_m=[low,high],
                    missing_below_m=max(0.,low-lo),missing_above_m=max(0.,hi-high)))
        return dict(full_padded_volume_covered=not failures,failures=failures,
                    body_sha256=self.signature,margin_m=self.margin,
                    missing_volume_is_free=False)

    def footprint_cells(self, box, pose, origin, resolution, extra_margin=0.):
        """Closed cell/OBB SAT over four separating axes, including offsets."""
        pose=np.asarray(pose,float);origin=np.asarray(origin,float)
        if pose.shape!=(3,) or not np.isfinite(pose).all() or resolution<=0:
            raise ValueError('Invalid pose or resolution')
        c,s=math.cos(pose[2]),math.sin(pose[2]);rot=np.array([[c,-s],[s,c]])
        half=np.asarray(box.size[:2])/2+self.margin+extra_margin
        center=np.asarray(box.center[:2])@rot.T+pose[:2]
        world_half=np.abs(rot)@half
        # Include cells that only touch a boundary. They may conservatively
        # reject, but cannot hide a collision at a cell edge or corner.
        lo=np.floor(np.nextafter((center-world_half-origin)/resolution,-np.inf)).astype(int)
        hi=np.floor(np.nextafter((center+world_half-origin)/resolution,np.inf)).astype(int)
        x,y=np.meshgrid(np.arange(lo[0],hi[0]+1),np.arange(lo[1],hi[1]+1),indexing='ij')
        cells=np.column_stack((x.ravel(),y.ravel()))
        delta=origin+(cells+.5)*resolution-center
        local=delta@rot
        a=(np.abs(local)<=half+resolution/2*(abs(c)+abs(s))+1e-12).all(1)
        a&=(np.abs(delta)<=world_half+resolution/2+1e-12).all(1)
        return cells[a]


def vertical_padding_from_config(config):
    settings=config.get('development',{}).get('stage2_navigation',{}).get('depth_v2',{}).get('height_slices',{})
    if settings.get('enabled',False):return settings['vertical_body_padding_m']
    return None

