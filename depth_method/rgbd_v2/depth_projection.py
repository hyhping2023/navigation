"""Opt-in fused all-pixel projection with lossless endpoint-cell compaction."""
import ctypes
from dataclasses import dataclass
import hashlib
from pathlib import Path
import subprocess
import tempfile
import numpy as np

_kernel=None
_attempted=False
_directory=None
_receipt={}


@dataclass(frozen=True)
class Projection:
    free_ids: np.ndarray
    hit_ids: np.ndarray
    hit_z: np.ndarray
    endpoint_pixels: int

    def __iter__(self):
        return iter((self.free_ids,self.hit_ids,self.hit_z))

    def __getitem__(self,index):return (self.free_ids,self.hit_ids,self.hit_z)[index]

    def __len__(self):return 3


def prepare():
    global _kernel,_attempted,_directory,_receipt
    if _attempted:return dict(_receipt)
    _attempted=True
    source=Path(__file__).with_suffix('.c')
    _receipt=dict(backend='numpy_original_all_pixel_projection',source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    try:
        _directory=tempfile.TemporaryDirectory(prefix='navigation-depth-projection-')
        target=Path(_directory.name)/'projection.so'
        build=subprocess.run(['cc','-O3','-std=c99','-ffp-contract=off','-shared','-fPIC',str(source),'-lm','-o',str(target)],capture_output=True,text=True,timeout=30)
        if build.returncode:raise RuntimeError(build.stderr[:1000])
        library=ctypes.CDLL(str(target));function=library.depth_project
        double=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
        byte=np.ctypeslib.ndpointer(dtype=np.uint8,flags='C_CONTIGUOUS')
        floating=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS')
        function.argtypes=[double,ctypes.c_int,ctypes.c_int]+[ctypes.c_double]*7+[double]+[ctypes.c_double]*5+[ctypes.c_int,byte,byte,floating]
        function.restype=ctypes.c_size_t
        _kernel=function
        _receipt.update(backend='compiled_all_pixel_projection',binary_sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    except (OSError,RuntimeError,subprocess.TimeoutExpired) as error:_receipt['fallback_reason']=str(error)
    return dict(_receipt)


def project(depth,camera,matrix,band,max_depth,origin,resolution,size):
    prepare()
    from .ray_cuboid import project as original
    depth=np.asarray(depth);matrix=np.ascontiguousarray(matrix,dtype=np.float64)
    if _kernel is None or not np.isfinite(matrix).all():
        return original(depth,camera,matrix,band,max_depth,origin,resolution,size)
    k=np.asarray(camera['K']);free=np.zeros((size,size),np.uint8);hits=np.zeros_like(free)
    z=np.full((size,size),np.nan,np.float32)
    # The NumPy validity comparisons use the original array dtype's scalar
    # precision. Retain it even though the fused arithmetic itself is float64.
    low=float(np.asarray(camera['depth_min_m'],dtype=depth.dtype))
    high=float(np.asarray(min(camera['depth_max_m'],max_depth),dtype=depth.dtype))
    count=_kernel(np.ascontiguousarray(depth,dtype=np.float64),*depth.shape,
        float(k[0,0]),float(k[1,1]),float(k[0,2]),float(k[1,2]),float(camera['pixel_center_offset']),
        low,high,matrix,float(band[0]),float(band[1]),float(origin[0]),float(origin[1]),float(resolution),size,free,hits,z)
    free_ids=np.flatnonzero(free).astype(np.int32);hit_ids=np.flatnonzero(hits).astype(np.int32)
    heights=z.ravel()[hit_ids]
    for array in (free_ids,hit_ids,heights):array.setflags(write=False)
    return Projection(free_ids,hit_ids,heights,int(count))
