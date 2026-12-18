"""Fixed metric colors for V6 depth views."""
import cv2
import numpy as np


def color_depth(depth_m, near_m, far_m):
    """Map close samples to yellow, far samples to purple, and invalid to black."""
    depth = np.asarray(depth_m)
    valid = np.isfinite(depth) & (depth >= near_m) & (depth <= far_m)
    level = np.zeros(depth.shape, dtype=np.uint8)
    level[valid] = np.rint(255 * (far_m - depth[valid]) / (far_m - near_m)).astype(np.uint8)
    rgb = cv2.cvtColor(cv2.applyColorMap(level, cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2RGB)
    rgb[~valid] = 0
    return rgb
