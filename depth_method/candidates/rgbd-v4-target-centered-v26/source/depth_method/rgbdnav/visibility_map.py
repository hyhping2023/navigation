"""Height-aware, visibility-limited map for a static, level classroom.

A high ray proves only the voxels it actually traverses. A column is traversable
only when EVERY configured height voxel is observed free and fresh. Free-space
proof uses the full projected voxel box, including invalid pixels and depth
error; endpoint obstacles are sticky. This intentionally exposes blind starts.
"""
import math
import cv2
import numpy as np
from .contracts import base_from_optical, pose_matrix, project_depth, transform


class VisibilityMap:
    def __init__(self, config):
        self.config = config; self.p = config['mapping']; self.camera = config['camera']
        self.resolution = self.p['resolution_m']; self.z_resolution = self.p['z_resolution_m']
        self.size = int(math.ceil(self.p['extent_m'] / self.resolution))
        self.origin = np.full(2, -self.size * self.resolution / 2)
        self.z = np.arange(self.p['z_min_m'] + self.z_resolution / 2,
                           self.p['z_max_m'] - 1e-8, self.z_resolution)
        xx, yy = np.meshgrid(np.arange(self.size), np.arange(self.size), indexing='ij')
        self.centers_xy = self.xy(np.column_stack((xx.ravel(), yy.ravel())))
        self.free_at = np.full((self.size, self.size, len(self.z)), -np.inf, np.float32)
        self.occupied = np.zeros_like(self.free_at, bool)
        self.time = -math.inf; self.revision = 0; self.stats = {}

    def cells(self, xy):
        return np.floor((np.asarray(xy) - self.origin) / self.resolution).astype(int)

    def xy(self, cells):
        return self.origin + (np.asarray(cells) + .5) * self.resolution

    def inside(self, cells):
        return ((np.asarray(cells) >= 0) & (np.asarray(cells) < self.size)).all(axis=-1)

    def layers(self):
        hit = self.occupied.any(axis=2)
        if not math.isfinite(self.time):
            return np.zeros_like(hit), hit
        free = (self.time - self.free_at <= self.p['free_age_s']).all(axis=2) & ~hit
        return free, hit

    def _whole_voxels_before_depth(self, world, camera_from_map, depth):
        """Return proof for full voxel volumes, never a flattened 2D ray."""
        if not len(world): return np.zeros(0, bool)
        k = np.asarray(self.camera['K']); offset = self.camera['pixel_center_offset']
        h, w = depth.shape
        low_u = np.full(len(world), np.inf); high_u = -low_u.copy()
        low_v = low_u.copy(); high_v = high_u.copy()
        max_z = np.full(len(world), -np.inf); min_z = np.full(len(world), np.inf)
        for dx in [-.5, .5]:
            for dy in [-.5, .5]:
                for dz in [-.5, .5]:
                    corner = transform(world + [dx * self.resolution, dy * self.resolution, dz * self.z_resolution], camera_from_map)
                    z = corner[:, 2]; safe_z = np.maximum(z, 1e-8)
                    u = k[0, 0] * corner[:, 0] / safe_z + k[0, 2] - offset
                    v = k[1, 1] * corner[:, 1] / safe_z + k[1, 2] - offset
                    low_u = np.minimum(low_u, u); high_u = np.maximum(high_u, u)
                    low_v = np.minimum(low_v, v); high_v = np.maximum(high_v, v)
                    max_z = np.maximum(max_z, z); min_z = np.minimum(min_z, z)
        good = ((min_z >= self.camera['depth_min_m']) & (max_z <= self.p['integration_max_depth_m']) &
                (low_u >= 0) & (high_u <= w - 1) & (low_v >= 0) & (high_v <= h - 1))
        ids = np.flatnonzero(good)
        if not len(ids): return good
        center_u = np.rint((low_u[ids] + high_u[ids]) / 2).astype(int)
        center_v = np.rint((low_v[ids] + high_v[ids]) / 2).astype(int)
        radii = np.ceil(np.maximum.reduce([center_u - low_u[ids], high_u[ids] - center_u,
                                          center_v - low_v[ids], high_v[ids] - center_v])).astype(int)
        valid = np.isfinite(depth) & (depth >= self.camera['depth_min_m']) & (depth <= self.camera['depth_max_m'])
        safe_depth = np.where(valid, depth, 0).astype(np.float32)
        minimum = np.zeros(len(ids))
        # Pool to the next power of two. Extra pixels may withhold a proof, never create one.
        levels = 2 ** np.ceil(np.log2(np.maximum(1, radii))).astype(int)
        for radius in np.unique(levels):
            selected = levels == radius
            pooled = cv2.erode(safe_depth, np.ones((2 * radius + 1, 2 * radius + 1), np.uint8),
                               borderType=cv2.BORDER_CONSTANT, borderValue=0)
            minimum[selected] = pooled[center_v[selected], center_u[selected]]
        error = self.p['depth_error_constant_m'] + self.p['depth_error_quadratic_m'] * minimum ** 2
        good[ids] = minimum - error > max_z[ids]
        return good

    def integrate(self, frame, pose):
        if frame.time_s <= self.time: raise ValueError('Map evidence must be strictly causal')
        self.time = frame.time_s
        map_from_camera = pose_matrix(pose) @ base_from_optical(self.camera)
        camera_from_map = np.linalg.inv(map_from_camera)
        # Frustum-centre culling before exact full-volume projection.
        xy = self.centers_xy
        radius = self.p['integration_max_depth_m'] * 1.8
        col_ids = np.flatnonzero(np.linalg.norm(xy - map_from_camera[:2, 3], axis=1) < radius)
        world = np.column_stack((np.repeat(xy[col_ids], len(self.z), axis=0), np.tile(self.z, len(col_ids))))
        point = transform(world, camera_from_map)
        k = np.asarray(self.camera['K']); z = point[:, 2]
        sample = ((z > self.camera['depth_min_m']) & (z < self.p['integration_max_depth_m']) &
                  (np.abs(point[:, 0]) < z * self.camera['width'] / (2 * k[0, 0])) &
                  (np.abs(point[:, 1]) < z * self.camera['height'] / (2 * k[1, 1])))
        candidate = np.flatnonzero(sample)
        certified = self._whole_voxels_before_depth(world[candidate], camera_from_map, frame.depth_m)
        flat_indices = (col_ids[:, None] * len(self.z) + np.arange(len(self.z))).ravel()[candidate[certified]]
        self.free_at.flat[flat_indices] = frame.time_s
        optical = project_depth(frame.depth_m, self.camera, stride=self.p['obstacle_pixel_stride'])
        optical = optical[optical[:, 2] <= self.p['integration_max_depth_m']]
        hits = 0
        if len(optical):
            error = self.p['depth_error_constant_m'] + self.p['depth_error_quadratic_m'] * optical[:, 2] ** 2
            for fraction in np.linspace(-1, 1, 5):
                shell = optical * (1 + fraction * error / optical[:, 2])[:, None]
                world_hits = transform(shell, map_from_camera)
                base_hits = transform(shell, base_from_optical(self.camera))
                a, b, c, d = self.config['robot']['footprint_xy_m']
                # Self returns are discarded, not converted into free rays.
                own = ((base_hits[:, 0] >= a) & (base_hits[:, 0] <= c) &
                       (base_hits[:, 1] >= b) & (base_hits[:, 1] <= d) &
                       (base_hits[:, 2] >= 0) & (base_hits[:, 2] <= self.config['robot']['height_m']))
                cells = self.cells(world_hits[:, :2])
                zi = np.floor((world_hits[:, 2] - self.p['z_min_m']) / self.z_resolution).astype(int)
                valid = self.inside(cells) & (zi >= 0) & (zi < len(self.z)) & ~own
                self.occupied[cells[valid, 0], cells[valid, 1], zi[valid]] = True
                hits += int(valid.sum())
        self.revision += 1; known, occupied = self.layers()
        self.stats = dict(certified_free_voxels=int(len(flat_indices)),
                          fresh_full_height_free_columns=int(known.sum()),
                          occupied_columns=int(occupied.sum()), endpoint_shell_samples=hits,
                          evidence_source='measured_rgbd_only', revision=self.revision)
        return self.stats


class DepthSweep:
    """SE(2) rectangle/cell SAT over the full-height projection, including padding.

    No spawn disk, rear sector, or current bounding box is inserted into free
    space. This strong V1 rule can stop even a geometrically collision-free start.
    """
    def __init__(self, grid):
        self.grid = grid; self.last_reason = 'not_checked'

    def batch_poses(self, poses, **_):
        known, occupied = self.grid.layers(); result = []
        a, b, c, d = self.grid.config['robot']['footprint_xy_m']
        margin = self.grid.config['robot']['obstacle_margin_m']
        half = self.grid.resolution / 2
        for x, y, yaw in np.asarray(poses).reshape(-1, 3):
            cs, sn = math.cos(yaw), math.sin(yaw)
            rotation = np.array([[cs, -sn], [sn, cs]])
            corners = np.array([[a-margin, b-margin], [a-margin, d+margin], [c+margin, b-margin], [c+margin, d+margin]]) @ rotation.T + [x, y]
            lo, hi = self.grid.cells(corners.min(axis=0)), self.grid.cells(corners.max(axis=0))
            if not self.grid.inside(np.array([lo, hi])).all():
                result.append(False); self.last_reason = 'map_boundary'; continue
            xx, yy = np.meshgrid(np.arange(lo[0], hi[0]+1), np.arange(lo[1], hi[1]+1), indexing='ij')
            cells = np.column_stack((xx.ravel(), yy.ravel()))
            local = (self.grid.xy(cells) - [x, y]) @ rotation
            pad = half * (abs(cs) + abs(sn))
            intersects = ((local[:, 0] >= a-margin-pad) & (local[:, 0] <= c+margin+pad) &
                          (local[:, 1] >= b-margin-pad) & (local[:, 1] <= d+margin+pad))
            cells = cells[intersects]; idx = tuple(cells.T)
            collision = occupied[idx].any(); unknown = (~known[idx]).any()
            result.append(not (collision or unknown))
            if collision: self.last_reason = 'measured_obstacle_in_body_sweep'
            elif unknown: self.last_reason = 'unobserved_height_or_near_field_in_body_sweep'
        return np.asarray(result, bool)
