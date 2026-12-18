"""Rebuild a recorded C1 map and its original source-ray certificates."""
import numpy as np
from rgbnav.lidar_map import LidarMap
from scripts.replay_ray_refinement import RayReplay


def restore(folder, rows, row, config):
    grid = LidarMap(config)
    file = folder / f"frame_{row['frame']:06d}.npz"
    with np.load(file) as data:
        for name in grid.FIELDS:
            setattr(grid, name, data[name].copy())
        grid.origin = data['origin'].copy()
        grid.time = row['time_s']
        grid.uncertainty_m = float(data['pose_uncertainty_m'])
        grid.ray_refinement = RayReplay(folder, rows, config).context(row, data)
        base = data['map_from_base'].copy()
    return grid, np.r_[base[:2, 3], np.arctan2(base[1, 0], base[0, 0])]
