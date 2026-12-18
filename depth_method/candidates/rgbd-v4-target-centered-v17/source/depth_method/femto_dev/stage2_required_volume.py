"""Original-depth proofs of a requested convex volume, never free map cells.

A clipped body/voxel intersection is a convex prism. With positive optical
depth, its projected and optical-depth extrema occur at its vertices. The
entire enclosing pixel rectangle must contain valid, farther measured depth.
"""
import math
import numpy as np
from rgbdnav.contracts import transform


def convex_volume_depth_proof(vertices, camera_from_map, depth, camera, settings):
    vertices = np.asarray(vertices, float)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 6:
        return False
    if not np.isfinite(vertices).all():
        return False
    optical = transform(vertices, camera_from_map)
    if (optical[:, 2].min() < camera['depth_min_m'] or
            optical[:, 2].max() > settings['integration_max_depth_m']):
        return False
    k = np.asarray(camera['K'])
    uv = (optical[:, :2] / optical[:, 2, None] * np.diag(k)[:2] +
          k[:2, 2] - camera['pixel_center_offset'])
    # Round outwards. An uncertain boundary adds pixels; it never omits them.
    low = np.nextafter(uv.min(axis=0), -np.inf)
    high = np.nextafter(uv.max(axis=0), np.inf)
    if ((low < 0).any() or (high > [depth.shape[1]-1, depth.shape[0]-1]).any()):
        return False
    x0, y0 = np.floor(low).astype(int)
    x1, y1 = np.ceil(high).astype(int)
    patch = depth[y0:y1+1, x0:x1+1]
    minimum, maximum = float(patch.min()), float(patch.max())
    if (not math.isfinite(minimum+maximum) or minimum < camera['depth_min_m'] or
            maximum > camera['depth_max_m']):
        return False
    error = settings['depth_error_constant_m'] + settings['depth_error_quadratic_m']*minimum**2
    return bool(minimum-error > optical[:, 2].max())


def certify_measured_convex_volume(grid, vertices, evaluation_time_s=None, evaluation_budget_m=None):
    """Require distinct, qualified original witnesses for this volume only."""
    stamp = grid.time if evaluation_time_s is None else evaluation_time_s
    budget = grid.pose_budget if evaluation_budget_m is None else evaluation_budget_m
    witnesses = []
    used = set()
    for timestamp, source_budget, sequence, camera_from_map, depth in reversed(grid.archive):
        if (not 0 <= stamp-timestamp <= grid.dev['static_memory_max_s'] or
                budget-source_budget > grid.dev['static_pose_budget_m'] or sequence in used):
            continue
        if not convex_volume_depth_proof(vertices, camera_from_map, depth, grid.camera, grid.p):
            continue
        used.add(sequence)
        witnesses.append((timestamp, source_budget, sequence))
        if len(witnesses) >= grid.dev['static_min_observations']:
            return dict(valid=True, source_sequences=[int(w[2]) for w in witnesses],
                weakest_time_s=float(min(w[0] for w in witnesses)),
                weakest_pose_budget_m=float(min(w[1] for w in witnesses)),
                volume_only=True, free_voxel_written=False)
    return dict(valid=False, source_sequences=[int(w[2]) for w in witnesses],
                volume_only=True, free_voxel_written=False)
