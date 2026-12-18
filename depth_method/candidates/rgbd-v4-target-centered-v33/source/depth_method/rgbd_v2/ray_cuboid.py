"""Nominal measured-ray evidence for full-height XY columns.

A positive-length ray segment inside a column is free evidence for that 2D
cell, not proof that the entire column is empty. Measured endpoints in the
height band veto the column. No pixel sampling or surface interpolation.
"""
import numpy as np

REVISION = 'rgbd-v2-full-height-ray-map-dev-v2'
FREE_RULE = 'measured_ray_crosses_column_endpoint_outside_column'


def clip_segments(start, end, lower, upper):
    """Clip segments to a box; return positive-length parameter intervals.

    Parallel segments on the upper XY edge are excluded by rasterization's
    half-open cell convention. Height boundaries themselves are included.
    """
    end = np.asarray(end, float).reshape(-1, len(lower))
    start = np.broadcast_to(np.asarray(start, float), end.shape)
    delta = end-start
    enter = np.zeros(len(end)); leave = np.ones(len(end))
    for axis, (lo, hi) in enumerate(zip(lower, upper)):
        moving = delta[:, axis] != 0.
        a = np.divide(lo-start[:, axis], delta[:, axis],
                      out=np.full(len(end), -np.inf), where=moving)
        b = np.divide(hi-start[:, axis], delta[:, axis],
                      out=np.full(len(end), np.inf), where=moving)
        enter = np.maximum(enter, np.minimum(a, b))
        leave = np.minimum(leave, np.maximum(a, b))
        outside = ~moving & ((start[:, axis] < lo) | (start[:, axis] > hi))
        leave[outside] = -np.inf
    valid = (leave > enter) & np.isfinite(end).all(1) & np.isfinite(start).all(1)
    return start[valid]+delta[valid]*enter[valid, None], start[valid]+delta[valid]*leave[valid, None]


def raster_segments(start, end, origin, resolution, size, accelerated=True):
    """Exact positive-length XY cell intersections, via row interval unions.

    Each segment is clipped at every crossed X grid boundary. Within a row its
    Y interval visits consecutive cells, accumulated with difference arrays.
    This avoids per-voxel Python loops and retains every valid measured ray.
    Temporary arrays are bounded to at most ~262k row/segment intersections.
    Corner-only contact creates no extra free cells. Grid cells are half-open.
    """
    start, end = clip_segments(start, end, origin, np.asarray(origin)+resolution*size)
    if not len(start):
        return np.empty(0, np.int32)
    if accelerated:
        from .ray_raster_native import raster
        result=raster(start,end,origin,resolution,size)
        if result is not None:return result
    a = (start-np.asarray(origin))/resolution
    b = (end-np.asarray(origin))/resolution
    delta = b-a
    low = np.minimum(a[:, 0], b[:, 0]); high = np.maximum(a[:, 0], b[:, 0])
    first = np.floor(low).astype(int)
    last = np.where(high > low, np.ceil(high)-1, np.floor(high)).astype(int)
    first = np.maximum(first, 0); last = np.minimum(last, size-1)
    counts = np.maximum(0, last-first+1)
    max_rows = int(counts.max(initial=0))
    if not max_rows:
        return np.empty(0, np.int32)
    diff = np.zeros(size*(size+1), np.int64)
    batch = max(1, 262144//max_rows)
    for offset in range(0, len(a), batch):
        aa=a[offset:offset+batch]; dd=delta[offset:offset+batch]
        rows=first[offset:offset+batch, None]+np.arange(max_rows)
        active=np.arange(max_rows)<counts[offset:offset+batch, None]
        moving=dd[:, 0, None] != 0.
        t0=np.divide(rows-aa[:, 0, None], dd[:, 0, None],
                     out=np.zeros(rows.shape), where=moving)
        t1=np.divide(rows+1-aa[:, 0, None], dd[:, 0, None],
                     out=np.ones(rows.shape), where=moving)
        lo=np.maximum(0., np.minimum(t0, t1)); hi=np.minimum(1., np.maximum(t0, t1))
        y0=aa[:, 1, None]+dd[:, 1, None]*lo
        y1=aa[:, 1, None]+dd[:, 1, None]*hi
        ymin=np.minimum(y0, y1); ymax=np.maximum(y0, y1)
        begin=np.maximum(0, np.floor(ymin).astype(int))
        finish=np.minimum(size-1, np.where(ymax > ymin, np.ceil(ymax)-1, np.floor(ymax)).astype(int))
        valid=active & (hi>lo) & (finish>=begin)
        starts=rows[valid]*(size+1)+begin[valid]
        stops=rows[valid]*(size+1)+finish[valid]+1
        diff += np.bincount(starts, minlength=len(diff))
        diff -= np.bincount(stops, minlength=len(diff))
    mask=np.cumsum(diff.reshape(size,size+1),axis=1)[:,:size]>0
    return np.flatnonzero(mask).astype(np.int32)


def project(depth, camera, world_from_camera, band, max_depth, origin, resolution, size):
    """Use every valid depth endpoint, clip ray Z before XY rasterization."""
    v,u=np.indices(depth.shape); k=np.asarray(camera['K']); offset=camera['pixel_center_offset']
    valid=np.isfinite(depth)&(depth>=camera['depth_min_m'])&(depth<=min(camera['depth_max_m'],max_depth))
    d=depth[valid].astype(float)
    optical=np.column_stack(((u[valid]+offset-k[0,2])*d/k[0,0],
                             (v[valid]+offset-k[1,2])*d/k[1,1],d))
    points=optical@world_from_camera[:3,:3].T+world_from_camera[:3,3]
    measured=points[(points[:,2]>=band[0])&(points[:,2]<=band[1])]
    ij=np.floor((measured[:,:2]-origin)/resolution).astype(int)
    inside=((ij>=0)&(ij<size)).all(1)
    hit_ids=(ij[inside,0]*size+ij[inside,1]).astype(np.int32)
    # Clip the complete 3D ray. An endpoint on the floor can supply free
    # evidence above the bottom boundary, but can never become an obstacle.
    a,b=clip_segments(world_from_camera[:3,3],points,
                      [-np.inf,-np.inf,band[0]],[np.inf,np.inf,band[1]])
    free_ids=raster_segments(a[:,:2],b[:,:2],origin,resolution,size)
    # Hits win globally, including when another ray crosses the same column.
    return free_ids,hit_ids,measured[inside,2].astype(np.float32)
