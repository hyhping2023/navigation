"""Surface evidence in a fixed local frame, retained through arrival and exit.

This prototype records occupied samples and unknown space. It deliberately has
no volume-free-space certificate and cannot authorize a swept robot footprint.
"""
from dataclasses import dataclass, field
import math
import numpy as np


@dataclass
class SurfaceEvidence:
    point_local_m: list[float]
    first_seen_s: float
    last_seen_s: float
    source_observation_id: int
    source_frame_id: int
    observation_count: int = 1
    pose_position_budget_m: float = .01
    pose_yaw_budget_rad: float = .01
    source_range_m: float = 0.


class NearfieldMemory:
    def __init__(self, episode_id, anchor_id, voxel_m=.02, historical_age_s=3., maximum_voxels=200000,
                 half_extent_m=2.):
        self.episode_id, self.anchor_id = episode_id, anchor_id
        self.voxel_m, self.historical_age_s, self.maximum_voxels = voxel_m, historical_age_s, maximum_voxels
        self.half_extent_m = half_extent_m
        self.cells: dict[tuple, SurfaceEvidence] = {}
        self.trajectory = []
        self.events = []
        self.current_observation_id = -1
        self.last_frame_id = -1
        self.last_time_s = -math.inf
        self.tracking_valid = True
        self.phase = "approach"
        self.visited_goals = []
        self.released = False

    def integrate(self, points_base, local_pose, time_s, observation_id, frame_id, *,
                  anchor_id, tracking_valid, pose_position_budget_m=.01, pose_yaw_budget_rad=.01):
        if self.released:
            raise ValueError("episode_payload_released")
        if anchor_id != self.anchor_id or not tracking_valid:
            self.tracking_valid = False
            raise ValueError("untrusted_local_frame")
        if observation_id <= self.current_observation_id or frame_id <= self.last_frame_id or time_s <= self.last_time_s:
            raise ValueError("duplicate_or_noncausal_observation")
        if not all(math.isfinite(x) and x >= 0 for x in [time_s, pose_position_budget_m, pose_yaw_budget_rad]):
            raise ValueError("invalid_evidence_time_or_budget")
        points = np.asarray(points_base, dtype=float)
        pose = np.asarray(local_pose, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or pose.shape != (3,) or not np.isfinite(points).all() or not np.isfinite(pose).all():
            raise ValueError("nonfinite_geometry")
        c, s = math.cos(pose[2]), math.sin(pose[2])
        local = points.copy()
        local[:, :2] = points[:, :2] @ np.array([[c,s],[-s,c]]) + pose[:2]
        inside = (abs(local[:, :2]) <= self.half_extent_m).all(axis=1)
        local, points = local[inside], points[inside]
        keys = np.floor(local/self.voxel_m).astype(np.int64)
        unique, inverse = np.unique(keys, axis=0, return_inverse=True)
        unique_keys = [tuple(k) for k in unique.tolist()]
        if len(self.cells)+sum(k not in self.cells for k in unique_keys) > self.maximum_voxels:
            self.tracking_valid = False
            raise ValueError("memory_capacity_requires_stop")
        sums = np.zeros((len(unique), 3)); np.add.at(sums, inverse, local)
        counts = np.bincount(inverse)
        means = sums/counts[:,None]
        ranges = np.linalg.norm(points, axis=1)
        max_ranges = np.zeros(len(unique)); np.maximum.at(max_ranges,inverse,ranges)
        for i, key in enumerate(unique_keys):
            old = self.cells.get(key)
            self.cells[key] = SurfaceEvidence(means[i].tolist(), old.first_seen_s if old else time_s,
                time_s, observation_id, frame_id, old.observation_count+1 if old else 1,
                pose_position_budget_m, pose_yaw_budget_rad, float(max_ranges[i]))
        self.current_observation_id, self.last_frame_id, self.last_time_s = observation_id, frame_id, time_s
        self.tracking_valid = True
        self.trajectory.append({"time_s":time_s,"local_pose":pose.tolist(),"observation_id":observation_id,
                                "frame_id":frame_id,"anchor_id":anchor_id,
                                "position_budget_m":pose_position_budget_m,"yaw_budget_rad":pose_yaw_budget_rad})

    def query(self, key, now_s):
        evidence = self.cells.get(tuple(key))
        if evidence is None:
            return {"state":"unknown","last_known_occupancy":None,"motion_authorized":False}
        age = now_s-evidence.last_seen_s
        if age < -1e-7:
            raise ValueError("query_precedes_evidence")
        fresh = self.tracking_valid and age <= self.historical_age_s
        current = fresh and age <= .15 and evidence.source_observation_id == self.current_observation_id
        state = "current" if current else "historical_not_currently_confirmed" if fresh else "unknown"
        return {"state":state,"last_known_occupancy":"occupied", "point_local_m":evidence.point_local_m,
                "last_observed_time_s":evidence.last_seen_s,"evidence_age_s":age,
                "source_observation_id":evidence.source_observation_id,"source_frame_id":evidence.source_frame_id,
                "provisional_position_budget_m":evidence.pose_position_budget_m+
                    evidence.source_range_m*evidence.pose_yaw_budget_rad+max(0.,age)*.002,
                "budget_calibrated":False,"motion_authorized":False}

    def relative_points(self, local_pose):
        if not self.cells:return np.empty((0,3))
        points = np.array([e.point_local_m for e in self.cells.values()])
        c,s=math.cos(local_pose[2]),math.sin(local_pose[2])
        points[:,:2]=(points[:,:2]-local_pose[:2]) @ np.array([[c,-s],[s,c]])
        return points

    def mark_arrived(self, goal_id):
        self.visited_goals.append(goal_id)
        self.phase = "awaiting_exit"

    def retain_event(self, event, source_frame_id, current_frame_id):
        self.events.append({"event":event,"source_frame_id":source_frame_id,"current_frame_id":current_frame_id})

    def release_after_exit(self):
        self.phase = "exit_complete"
        self.cells.clear()
        self.released = True
