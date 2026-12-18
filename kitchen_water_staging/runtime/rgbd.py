"""Axial-depth registration between the two calibrated optical camera frames."""
import numpy as np


def register_depth(depth, k_depth, k_rgb, depth_to_rgb, output_shape):
    """OpenCV optical coordinates, column-vector transform. Missing output is 0 m."""
    image = np.asarray(depth, dtype=float)
    y, x = np.nonzero(np.isfinite(image) & (image > 0))
    z = image[y, x]
    fx, fy, cx, cy = k_depth
    points = np.stack([(x-cx)*z/fx, (y-cy)*z/fy, z, np.ones_like(z)])
    p = np.asarray(depth_to_rgb) @ points
    front = p[2] > 0
    px, py, pz = p[:3, front]
    fx, fy, cx, cy = k_rgb
    u = np.rint(fx*px/pz+cx).astype(int)
    v = np.rint(fy*py/pz+cy).astype(int)
    height, width = output_shape
    keep = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    result = np.full(output_shape, np.inf, dtype=np.float32)
    np.minimum.at(result, (v[keep], u[keep]), pz[keep])
    result[~np.isfinite(result)] = 0
    return result
