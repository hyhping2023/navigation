"""Bounded parallel pure projection; map writes retain source-time order."""
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from time import perf_counter
from types import SimpleNamespace
import numpy as np
from rgbdnav.contracts import pose_matrix
from .depth_projection import project


def preproject_history(grid,workers):
    """Prepare exact cache entries without modifying geometry or evidence age.

    Only immutable depth and captured corrected poses enter worker threads.
    Cache insertion and subsequent map integration stay in the owning thread.
    """
    began=perf_counter();revision=grid.slam.correction_revision
    pending=deque();computed=0;peak=0
    def jobs():
        for source in grid.sources:
            pose=np.asarray(grid.slam.source_pose(source.anchor_id,source.odom_pose),float).copy()
            frame=SimpleNamespace(sequence=source.sequence,time_s=source.time_s)
            key=grid._projection_key(frame,pose,source.depth)
            if key not in grid.projection_cache:
                yield key,source.depth,pose_matrix(pose)@grid.extrinsic
    def calculate(depth,matrix):
        return project(depth,grid.camera,matrix,grid.band,grid.p['integration_max_depth_m'],
                       grid.origin,grid.resolution,grid.size)
    def commit():
        nonlocal computed
        key,future=pending.popleft();result=future.result()
        if grid.slam.correction_revision!=revision:
            raise RuntimeError('SLAM changed during historical projection; no mixed geometry commit')
        grid._cache_projection(key,result);computed+=1
    with ThreadPoolExecutor(max_workers=workers,thread_name_prefix='depth-history') as pool:
        for key,depth,matrix in jobs():
            if len(pending)>=2*workers:commit()
            pending.append((key,pool.submit(calculate,depth,matrix)));peak=max(peak,len(pending))
        while pending:commit()
    return dict(workers=workers,projected_sources=computed,peak_in_flight=peak,
                wall_s=perf_counter()-began,correction_revision=revision,
                map_writes_in_workers=False,source_times_preserved=True)
