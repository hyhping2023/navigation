"""Exact original axial-depth error segments against closed convex prisms."""
import numpy as np


def segment_intersects_prism(first, last, vertices, tolerance=1e-12):
    first, last, vertices = np.asarray(first, float), np.asarray(last, float), np.asarray(vertices, float)
    if (first.shape != (3,) or last.shape != (3,) or vertices.ndim != 2 or
            vertices.shape[1] != 3 or len(vertices) < 6 or
            not np.isfinite(first).all() or not np.isfinite(last).all() or not np.isfinite(vertices).all()):
        raise ValueError('Finite segment and ordered convex prism vertices required')
    polygon = vertices[::2, :2]
    area = np.sum(polygon[:, 0] * np.roll(polygon[:, 1], -1) -
                  polygon[:, 1] * np.roll(polygon[:, 0], -1))
    if abs(area) < 1e-20:
        raise ValueError('Nondegenerate convex prism required')
    edges = np.roll(polygon, -1, axis=0) - polygon
    sign = 1. if area > 0 else -1.
    # Every row expresses normal . point + offset >= 0.
    normals = np.column_stack((-edges[:, 1], edges[:, 0], np.zeros(len(edges)))) * sign
    offsets = -np.sum(normals[:, :2] * polygon, axis=1)
    normals = np.vstack((normals, [0., 0., 1.], [0., 0., -1.]))
    offsets = np.r_[offsets, -vertices[:, 2].min(), vertices[:, 2].max()]
    value = normals @ first + offsets
    slope = normals @ (last - first)
    stationary = abs(slope) <= 1e-18
    if (value[stationary] < -tolerance).any():
        return False
    positive, negative = slope > 1e-18, slope < -1e-18
    low = max(0., float(np.max((-tolerance - value[positive]) / slope[positive])) if positive.any() else 0.)
    high = min(1., float(np.min((-tolerance - value[negative]) / slope[negative])) if negative.any() else 1.)
    return bool(low <= high)
