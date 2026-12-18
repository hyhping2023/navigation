"""Sparse semantic annotations in the same corrected graph as the long-range ray map."""
from dataclasses import dataclass
import json
import math

import numpy as np
from rgbdnav.contracts import base_from_optical, transform
from rgbd_v4.dual_map import DualRayMap
from rgbd_v4.target import world_points


@dataclass
class Sighting:
    label: str
    anchor: int
    pose: np.ndarray
    sequence: int
    stamp: float
    bearing: float
    point: np.ndarray | None
    score: float
    observations: int = 1

    def resolve(self, slam):
        pose = slam.source_pose(self.anchor, self.pose)
        center = None if self.point is None else world_points(self.point[None, :], pose)[0, :2]
        return pose[:2], float(pose[2]) + self.bearing, center


class ObjectMemory:
    def __init__(self, config):
        self.perception = config['perception']
        self.extrinsic = base_from_optical(config['camera'])
        settings = config['development']['stage2_navigation']['v4']
        self.minimum_points = settings['minimum_depth_points']
        self.radius = settings['instance_association_radius_m']
        self.view_radius = config['development']['stage2_navigation']['operable']['transfer_observation_radius_m']
        self.entries = []
        self.service_poses = {}
        self.last_survey = -1
        self.surveys = 0

    def observe(self, source, items, adapter, slam, *, survey=False):
        frame = source.frame
        if survey:
            if frame.sequence <= self.last_survey:
                return
            self.last_survey = frame.sequence
            self.surveys += 1
        if not items:
            return
        _, cloud, _, _, _, uv, inside = adapter.project(frame)
        base = transform(cloud[inside], self.extrinsic)
        pixels = np.rint(uv[inside]).astype(int)
        # RGB bearings use the RGB extrinsics; depth points use the depth extrinsics.
        rgb_to_base = self.extrinsic @ np.linalg.inv(adapter.rgb_from_depth)
        used = set()
        for item in sorted(items, key=lambda x: -x['score']):
            mask = np.asarray(item['mask'], bool)
            score = float(item['score'])
            if (mask.shape != frame.rgb.shape[:2] or not np.isfinite(score)
                    or score < self.perception['threshold'] or mask.sum() < self.perception['min_mask_pixels']):
                continue
            y, x = np.nonzero(mask)
            ray = np.linalg.solve(adapter.kr, [np.median(x) + .5, np.median(y) + .5, 1.])
            ray_base = rgb_to_base[:3, :3] @ ray
            points = base[mask[pixels[:, 1], pixels[:, 0]]]
            points = points[np.isfinite(points).all(axis=1)]
            point = np.median(points, axis=0) if len(points) >= self.minimum_points else None
            sight = Sighting(item['label'], source.anchor, np.array(source.odom_pose, float),
                             int(frame.sequence), float(frame.time_s), math.atan2(ray_base[1], ray_base[0]),
                             point, score)
            self.merge(sight, slam, used)

    def merge(self, sight, slam, used):
        origin, heading, center = sight.resolve(slam)
        candidates = []
        for index, old in enumerate(self.entries):
            if index in used or old.label != sight.label:
                continue
            previous, previous_heading, other = old.resolve(slam)
            if center is not None and other is not None:
                distance = np.linalg.norm(center - other)
            elif center is None and other is None:
                # A direction-only hint nominates a past viewpoint, never a metric object.
                # Compare the rays at the usual viewing range. Opposite sides of the same
                # observation point can contain separate out-of-range instances.
                ray_separation = 2*self.view_radius*abs(math.sin((heading-previous_heading)/2))
                distance = max(np.linalg.norm(origin - previous), ray_separation)
            else:
                continue
            if distance <= self.radius:
                candidates.append((distance, index))
        if candidates:
            index = min(candidates)[1]
            old = self.entries[index]
            if sight.sequence > old.sequence:
                sight.observations += old.observations
                self.entries[index] = sight
        else:
            index = len(self.entries)
            self.entries.append(sight)
        used.add(index)
        return index

    def remember_arrival(self, sight, slam, approach, parked):
        index = self.merge(sight, slam, set())
        self.service_poses[index] = (approach, parked)

    def service_view(self, index, slam):
        records = self.service_poses.get(index)
        if records is None:
            return None
        approach, parked = records
        return dict(approach=slam.source_pose(approach['anchor'], np.asarray(approach['pose'])).tolist(),
                    parked=slam.source_pose(parked['anchor'], np.asarray(parked['pose'])).tolist(),
                    sequence=parked['sequence'])

    def snapshot(self, slam):
        rows = []
        for index, sight in enumerate(self.entries):
            origin, bearing, center = sight.resolve(slam)
            rows.append(dict(id=index, label=sight.label, center_xy=None if center is None else center.tolist(),
                             view_xy=origin.tolist(), bearing_rad=bearing, sequence=sight.sequence,
                             time_s=sight.stamp, observations=sight.observations, score=sight.score,
                             anchor=int(sight.anchor), service_view=self.service_view(index, slam)))
        return rows


class SemanticRayMap(DualRayMap):
    def __init__(self, config, slam):
        super().__init__(config, slam)
        self.semantic_memory = ObjectMemory(config)
        self.memory_slam = slam

    def export_temporal(self):
        layers = super().export_temporal()
        layers['v5_semantic_objects_json'] = np.array(json.dumps(self.semantic_memory.snapshot(self.memory_slam)))
        return layers
