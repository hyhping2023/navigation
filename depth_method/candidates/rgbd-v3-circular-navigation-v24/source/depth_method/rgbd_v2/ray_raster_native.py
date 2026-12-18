"""Optional exact raster accelerator; frozen C source, NumPy fallback.

Compiled once per process before observations into a private temporary folder.
No downloaded code, persistent executable cache, or changed geometric rule.
"""
import ctypes
import hashlib
from pathlib import Path
import subprocess
import tempfile
import numpy as np

_kernel=None
_attempted=False
_directory=None
_receipt={}


def prepare():
    global _kernel,_attempted,_directory,_receipt
    if _attempted:return dict(_receipt)
    _attempted=True
    source=Path(__file__).with_name('ray_raster.c')
    _receipt=dict(backend='numpy_exact_row_intersections',source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    try:
        _directory=tempfile.TemporaryDirectory(prefix='navigation-ray-raster-')
        target=Path(_directory.name)/'raster.so'
        result=subprocess.run(['cc','-O3','-std=c99','-ffp-contract=off','-shared','-fPIC',
                               str(source),'-lm','-o',str(target)],capture_output=True,text=True,timeout=30)
        if result.returncode:raise RuntimeError(result.stderr[:1000])
        library=ctypes.CDLL(str(target));function=library.ray_raster
        array=np.ctypeslib.ndpointer(dtype=np.float64,ndim=2,flags='C_CONTIGUOUS')
        function.argtypes=[array,array,ctypes.c_size_t,ctypes.c_double,ctypes.c_double,ctypes.c_double,
                           ctypes.c_int,np.ctypeslib.ndpointer(dtype=np.uint8,ndim=2,flags='C_CONTIGUOUS')]
        function.restype=None
        _kernel=function
        _receipt.update(backend='compiled_exact_row_intersections',binary_sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    except (OSError,RuntimeError,subprocess.TimeoutExpired) as error:
        _receipt['fallback_reason']=str(error)
    return dict(_receipt)


def raster(start,end,origin,resolution,size):
    prepare()
    if _kernel is None:return None
    a=np.ascontiguousarray(start,dtype=np.float64);b=np.ascontiguousarray(end,dtype=np.float64)
    mask=np.zeros((size,size),np.uint8)
    _kernel(a,b,len(a),float(origin[0]),float(origin[1]),float(resolution),int(size),mask)
    return np.flatnonzero(mask).astype(np.int32)
