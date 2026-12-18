"""Load unchanged lease mathematics without unused radar-map dependencies.

Only the camera-only service entry uses this before importing any policy.
The original published files are read, never modified. Function/class bodies
are compiled unchanged; the sole removed import loaded the radar map hierarchy.
"""
import ast
import hashlib
import importlib
from pathlib import Path
import sys
import types


def lease_module(root):
    root=Path(root);source=root/'our_method/rgbnav/motion_lease.py'
    geometry=root/'our_method/rgbnav/curvature_map.py'
    tree=ast.parse(source.read_text(),filename=str(source));removed=[]
    for node in list(tree.body):
        if isinstance(node,ast.ImportFrom) and node.module=='curvature_map':
            if node.level!=1 or [(v.name,v.asname) for v in node.names]!=[('advance',None)]:
                raise RuntimeError('Unexpected lease geometry dependency; bootstrap must be reviewed')
            tree.body.remove(node);removed.append(node)
    if len(removed)!=1:raise RuntimeError('Expected exactly the original advance import')
    advance=next(n for n in ast.parse(geometry.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='advance')
    module=types.ModuleType('rgbnav.motion_lease');module.__package__='rgbnav';module.__file__=str(source)
    exec(compile(ast.Module(body=[advance],type_ignores=[]),str(geometry),'exec'),module.__dict__)
    exec(compile(tree,str(source),'exec'),module.__dict__)
    module.__depth_bootstrap__=dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        advance_source_sha256=hashlib.sha256(geometry.read_bytes()).hexdigest(),
        original_function_bodies_unchanged=True,radar_map_classes_loaded=False)
    return module


def install(root):
    name='rgbnav.motion_lease'
    if name in sys.modules:raise RuntimeError('Lease bootstrap must precede policy imports in an isolated camera worker')
    module=lease_module(root);parent=importlib.import_module('rgbnav')
    sys.modules[name]=module;setattr(parent,'motion_lease',module)
    return dict(module.__depth_bootstrap__)
