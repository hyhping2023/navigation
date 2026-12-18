"""Local metric occupancy from predicted depth; unknown space remains explicit."""
import math
import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt
from .geometry import camera_intrinsics, masked_points


class LocalMap:
    def __init__(self, config):
        self.config = config
        p = config["planner"]
        self.resolution = p["resolution_m"]
        self.size = int(round(p["map_size_m"] / self.resolution))
        self.origin = np.array([-p["map_size_m"] / 2] * 2)
        self.K = camera_intrinsics(config["camera"])
        self.reset()

    def reset(self):
        self.known_at = np.full((self.size, self.size), -1e6, np.float32)
        self.hit_at = self.known_at.copy()
        self.visits = np.zeros_like(self.known_at)
        self.time = 0.
        self.stats = {}

    def cells(self, xy):
        return np.floor((np.asarray(xy) - self.origin) / self.resolution).astype(int)

    def valid(self, cells):
        return ((cells >= 0) & (cells < self.size)).all(axis=-1)

    def mark(self, grid, xy, value):
        cells = self.cells(xy)
        cells = cells[self.valid(cells)]
        if len(cells):
            grid[cells[:, 0], cells[:, 1]] = value

    def footprint(self, xy, yaw, margin=0.):
        a, b, c, d = self.config["planner"]["robot_footprint_xy_m"]
        step = self.resolution * .65
        xx, yy = np.meshgrid(np.arange(a-margin, c+margin+step/2, step),
                             np.arange(b-margin, d+margin+step/2, step))
        local = np.column_stack((xx.ravel(), yy.ravel()))
        rotation = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
        return local @ rotation.T + xy

    def update(self, geometry, time_s):
        self.time = time_s
        p = self.config["planner"]
        xyz = masked_points(geometry.depth_m, np.ones((480, 640), bool), self.K,
                            geometry.map_from_camera, .15, 4.0, stride=12)
        xy = geometry.map_from_base[:2, 3]
        heading = math.atan2(geometry.map_from_base[1, 0], geometry.map_from_base[0, 0])
        ego = self.footprint(xy, heading)
        self.mark(self.known_at, ego, time_s)
        cell = self.cells(xy)
        if self.valid(cell):
            self.visits[tuple(cell)] += .1
        if not len(xyz):
            self.stats = {"points": 0}
            return
        heights = xyz[:, 2]
        floor = xyz[np.abs(heights) <= p["floor_tolerance_m"]]
        obstacle = xyz[(heights >= p["obstacle_min_height_m"]) & (heights <= p["obstacle_max_height_m"])]
        # Rays contribute observed free space only within the robot height slab.
        # Occupied endpoints always dominate ray evidence. High wall/ceiling rays
        # cannot erase obstacles or declare the entire distant floor traversable.
        camera = geometry.map_from_camera[:3, 3]
        selected = xyz[(heights >= -.16) & (heights <= p["obstacle_max_height_m"])]
        if len(selected):
            rays = camera[None, None, :] + (selected[:, None, :] - camera[None, None, :]) * np.linspace(.02, .98, 40)[None, :, None]
            valid_height = (rays[:, :, 2] >= .10) & (rays[:, :, 2] <= p["obstacle_max_height_m"])
            self.mark(self.known_at, rays[valid_height, :2], time_s)
        # Ground endpoints and small raster holes; no dilation across unknown corridors.
        self.mark(self.known_at, floor[:, :2], time_s)
        cells = self.cells(obstacle[:, :2])
        cells = cells[self.valid(cells)]
        if len(cells):
            cells, counts = np.unique(cells, axis=0, return_counts=True)
            cells = cells[counts >= 2]
            self.hit_at[cells[:, 0], cells[:, 1]] = time_s
        self.stats = {"points": len(xyz), "floor_points": len(floor), "obstacle_points": len(obstacle)}

    def layers(self):
        occupied = self.time - self.hit_at < 8.
        known = self.time - self.known_at < 15.
        return known, occupied

    def pose_safe(self, xy, yaw, *, origin_xy=None, origin_yaw=None):
        known, occupied = self.layers()
        cells = self.cells(self.footprint(xy, yaw, self.config["planner"]["safety_margin_m"]))
        if not self.valid(cells).all():
            return False, "map_boundary"
        hits = occupied[cells[:, 0], cells[:, 1]]
        observed = known[cells[:, 0], cells[:, 1]]
        if origin_xy is not None:
            # The presently occupied chassis rectangle is known by proprioceptive
            # geometry. Exempt only this area, never new swept space ahead of it.
            current = self.cells(self.footprint(origin_xy, origin_yaw))
            current = current[self.valid(current)]
            ego = np.zeros_like(known)
            ego[current[:, 0], current[:, 1]] = True
            inside = ego[cells[:, 0], cells[:, 1]]
            hits &= ~inside
            envelope = self.cells(self.footprint(origin_xy, origin_yaw,
                                                self.config["planner"]["safety_margin_m"]))
            envelope = envelope[self.valid(envelope)]
            ego[envelope[:, 0], envelope[:, 1]] = True
            observed |= ego[cells[:, 0], cells[:, 1]]
        if hits.any():
            return False, "obstacle_in_swept_footprint"
        if np.mean(~observed) > self.config["planner"]["unknown_sweep_fraction"]:
            return False, "unknown_in_swept_footprint"
        return True, "observed_free"

    def sweep(self, xy, yaw, distance=0., angle=0.):
        samples = max(2, int(abs(distance) / (self.resolution / 2)) + 1, int(abs(angle) / .04) + 1)
        direction = np.array([math.cos(yaw), math.sin(yaw)])
        for t in np.linspace(0., 1., samples):
            ok, reason = self.pose_safe(xy + direction * distance * t, yaw + angle * t,
                                        origin_xy=xy, origin_yaw=yaw)
            if not ok:
                return False, reason
        return True, "observed_free"

    def clearance(self, xy, yaw, sign=1):
        distance = 0.
        reason = "observed_free"
        for d in np.arange(.025, self.config["planner"]["max_step_m"] + .026, .025):
            ok, reason = self.sweep(xy, yaw, distance=sign*d)
            if not ok:
                break
            distance = float(d)
        return distance, reason

    def visited(self, xy):
        cells = self.cells(xy)
        cells = cells[self.valid(cells)]
        return float(self.visits[cells[:, 0], cells[:, 1]].sum()) if len(cells) else 0.
