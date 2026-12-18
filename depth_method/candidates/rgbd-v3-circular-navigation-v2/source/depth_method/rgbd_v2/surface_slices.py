"""Organized measured-surface cuts, without a height band or a global mesh.

The optional segments interpolate only adjacent, continuous measured surfaces.
They are derived geometry, never additional measured depth endpoints. Free-ray
labels retain the original two-plane rule, including its nominal assumptions.
"""
import numpy as np

REVISION = 'rgbd-v2-surface-slices-dev-v1'


def validate(settings):
    if settings and (settings.get('revision') != REVISION or
            settings.get('mode') not in ('equivalent_points', 'surface_contours') or
            settings.get('batch_rebuild') is not True or
            settings.get('free_rule') != 'original_pixel_ray_intersections' or
            settings.get('height_band_m') != 0 or
            settings.get('preserve_original_hits') is not True):
        raise ValueError('Explicit nominal surface-slice experiment required')


def extract(depth, rays, origin, heights, plane_depths, edge_m, jump_m, contours):
    """Cheap height tests first; only straddling neighborhoods become XYZ.

Horizontal/vertical edges retain the original operation order and thresholds.
Triangle diagonals have the same limits; they never bridge an invalid pixel or
an observed depth discontinuity. Both planes share validity and edge filtering.
    """
    d = depth.astype(float); valid = d > 0
    z = origin[2] + rays[:, :, 2]*d
    edges = []
    candidate_quads = np.zeros((d.shape[0]-1, d.shape[1]-1), bool) if contours else None
    for axis in (0, 1):
        first = [slice(None), slice(None)]; last = first.copy()
        first[axis], last[axis] = slice(None, -1), slice(1, None)
        first, last = tuple(first), tuple(last)
        lo, hi = np.minimum(z[first], z[last]), np.maximum(z[first], z[last])
        cross = np.zeros(lo.shape, bool)
        for h in heights: cross |= (lo <= h) & (hi >= h)
        cross &= valid[first] & valid[last] & (abs(d[first]-d[last]) <= jump_m)
        if contours:
            if axis == 0: candidate_quads |= cross[:, :-1] | cross[:, 1:]
            else: candidate_quads |= cross[:-1, :] | cross[1:, :]
        a = origin + rays[first][cross]*d[first][cross, None]
        b = origin + rays[last][cross]*d[last][cross, None]
        linked = np.sum((a-b)**2, axis=1) <= edge_m**2
        edges.append((a[linked], b[linked]))
    triangles = []
    if contours:
        # A fixed diagonal gives reproducible organized surfaces; no Delaunay,
        # neighbor search, or cross-frame bridging of points is needed.
        row, col = np.nonzero(candidate_quads)
        blocks = ((row, col), (row, col+1), (row+1, col), (row+1, col+1))
        for indices in ((0, 1, 2), (3, 2, 1)):
            s = [blocks[i] for i in indices]
            low = np.minimum(np.minimum(z[s[0]], z[s[1]]), z[s[2]])
            high = np.maximum(np.maximum(z[s[0]], z[s[1]]), z[s[2]])
            candidate = np.zeros(low.shape, bool)
            for h in heights: candidate |= (low <= h) & (high >= h)
            candidate &= valid[s[0]] & valid[s[1]] & valid[s[2]]
            dd = [d[t] for t in s]
            candidate &= (np.maximum(np.maximum(dd[0], dd[1]), dd[2]) -
                          np.minimum(np.minimum(dd[0], dd[1]), dd[2])) <= jump_m
            tri = np.stack([origin+rays[t][candidate]*d[t][candidate, None] for t in s], axis=1)
            linked = np.ones(len(tri), bool)
            for a, b in ((0, 1), (1, 2), (2, 0)):
                linked &= np.sum((tri[:, a]-tri[:, b])**2, axis=1) <= edge_m**2
            triangles.append(tri[linked])
    triangles = np.concatenate(triangles) if triangles else np.empty((0, 3, 3))
    result = []; segments = []
    for h, required in zip(heights, plane_depths):
        free = valid & (required > 1e-10*d) & (required < (1-1e-10)*d)
        exact = valid & (abs(z-h) <= 1e-10)
        occupied = [origin[:2]+rays[exact, :2]*d[exact, None]]
        for a, b in edges:
            cross = (np.minimum(a[:, 2], b[:, 2]) <= h) & (np.maximum(a[:, 2], b[:, 2]) >= h)
            aa, bb = a[cross], b[cross]; dz = bb[:, 2]-aa[:, 2]
            t = np.divide(h-aa[:, 2], dz, out=np.full(len(aa), .5), where=abs(dz) > 1e-14)
            occupied.append((aa+(bb-aa)*t[:, None])[:, :2])
        result.append((np.packbits(free.ravel()), np.concatenate(occupied)))
        segments.append(triangle_cuts(triangles, h))
    return result, segments


def triangle_cuts(triangles, height):
    """Return plane-contained cut segments; coplanar tiny triangles use edges.

The maximum edge is 4 cm and cells are at least 2.5 cm, so no whole grid cell
can lie strictly inside a coplanar triangle without touching its perimeter.
    """
    tri = np.asarray(triangles, float).reshape(-1, 3, 3)
    tri = tri[(tri[:, :, 2].min(axis=1) <= height) & (tri[:, :, 2].max(axis=1) >= height)]
    if not len(tri): return np.empty((0, 2, 2))
    coplanar = np.all(tri[:, :, 2] == height, axis=1)
    segments = [tri[coplanar][:, pair, :2] for pair in ((0, 1), (1, 2), (2, 0))]
    tri = tri[~coplanar]
    cuts = np.full((len(tri), 3, 2), np.nan)
    for i, (a, b) in enumerate(((0, 1), (1, 2), (2, 0))):
        aa, bb = tri[:, a], tri[:, b]; dz = bb[:, 2]-aa[:, 2]
        cross = (np.minimum(aa[:, 2], bb[:, 2]) <= height) & (np.maximum(aa[:, 2], bb[:, 2]) >= height)
        t = np.divide(height-aa[:, 2], dz, out=np.zeros(len(tri)), where=abs(dz) > 1e-14)
        cuts[cross, i] = (aa+(bb-aa)*t[:, None])[cross, :2]
    # At a vertex two cuts may coincide. The farthest pair also handles a
    # coplanar edge without replacing its two distinct endpoints by one point.
    pairs = ((0, 1), (1, 2), (2, 0))
    lengths = np.stack([np.sum((cuts[:, a]-cuts[:, b])**2, axis=1) for a, b in pairs], axis=1)
    lengths = np.nan_to_num(lengths, nan=-1.)
    choice = lengths.argmax(axis=1)
    for i, pair in enumerate(pairs):
        mask = (choice == i) & (lengths[:, i] >= 0)
        segments.append(cuts[mask][:, pair])
    return np.concatenate(segments)


def segment_cells(segments, origin, resolution, size):
    """Exact closed segment/cell clipping; mark all intersected cells.

Unlike point densification this cannot step over a thin cell corner. The
bounded short segments permit a small vectorized bounding-box enumeration.
    """
    seg = (np.asarray(segments, float).reshape(-1, 2, 2)-origin)/resolution
    if not len(seg): return np.empty((0, 2), np.int64)
    low = np.floor(np.nextafter(seg.min(axis=1), -np.inf)).astype(np.int64)
    high = np.floor(seg.max(axis=1)).astype(np.int64)
    span = high-low+1
    if np.max(span) > 8: raise ValueError('Unexpected unbounded surface cut')
    ids = []; a = seg[:, 0]; delta = seg[:, 1]-a
    for x in range(int(span[:, 0].max())):
        for y in range(int(span[:, 1].max())):
            ij = low+[x, y]
            valid = (x < span[:, 0]) & (y < span[:, 1]) & (ij >= 0).all(axis=1) & (ij < size).all(axis=1)
            enter = np.zeros(len(seg)); leave = np.ones(len(seg))
            for axis in (0, 1):
                moving = abs(delta[:, axis]) > 1e-14
                valid &= moving | ((a[:, axis] >= ij[:, axis]) & (a[:, axis] <= ij[:, axis]+1))
                t0 = np.divide(ij[:, axis]-a[:, axis], delta[:, axis], out=np.full(len(seg), -np.inf), where=moving)
                t1 = np.divide(ij[:, axis]+1-a[:, axis], delta[:, axis], out=np.full(len(seg), np.inf), where=moving)
                enter = np.maximum(enter, np.minimum(t0, t1)); leave = np.minimum(leave, np.maximum(t0, t1))
            ids.append(ij[valid & (enter <= leave)])
    return np.unique(np.concatenate(ids), axis=0)
