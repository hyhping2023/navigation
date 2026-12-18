"""Causal multi-observation target confirmation without world target coordinates."""
from collections import deque
import numpy as np
from scipy.ndimage import binary_erosion
from .geometry import masked_points, camera_intrinsics


class TargetMemory:
    def __init__(self, config):
        self.config = config
        self.K = camera_intrinsics(config["camera"])
        self.reset()

    def reset(self):
        self.observations = deque(maxlen=12)
        self.last_mask = None
        self.last_score = 0.
        self.last_seen = -1e6

    def update(self, detections, geometry, time_s):
        if not geometry.tracked:
            return
        candidates = []
        for detection in detections:
            mask = binary_erosion(detection["mask"], iterations=2)
            points = masked_points(geometry.depth_m, mask, self.K, geometry.map_from_camera, .15, 4., stride=8)
            if len(points) < 20:
                continue
            center = np.median(points, axis=0)
            deviations = np.linalg.norm(points-center, axis=1)
            points = points[deviations <= np.quantile(deviations, .7)]
            center = np.median(points, axis=0)
            if np.max(np.std(points[:, :2], axis=0)) > .6:
                continue
            distance = np.linalg.norm(center[:2] - self.center[:2]) if self.center is not None else 0.
            if distance > self.config["perception"]["association_distance_m"] and time_s-self.last_seen < 2.:
                continue
            candidates.append((detection["score"] - .3*distance, center, detection))
        if not candidates:
            return
        _, center, detection = max(candidates, key=lambda value: value[0])
        if time_s-self.last_seen > self.config["perception"]["max_age_s"]:
            self.observations.clear()
        if self.observations and time_s <= self.observations[-1][0]:
            raise ValueError("Target confirmation requires distinct increasing timestamps")
        self.observations.append((time_s, center))
        self.last_mask = detection["mask"]
        self.last_score = detection["score"]
        self.last_seen = time_s

    @property
    def center(self):
        return np.median([p for _, p in self.observations], axis=0) if self.observations else None

    def confirmed(self, time_s):
        p = self.config["perception"]
        recent = [(t, v) for t, v in self.observations if time_s-t <= p["max_age_s"]]
        return bool(len(recent) >= p["confirmation_observations"] and
                recent[-1][0]-recent[0][0] >= p["confirmation_span_s"]-1e-8 and
                np.max(np.std([v[:2] for _, v in recent], axis=0)) <= .18)

    def diagnostics(self, time_s):
        return {"confirmed": self.confirmed(time_s), "observations": len(self.observations),
                "last_seen_age_s": float(time_s-self.last_seen), "score": self.last_score,
                "center_xyz": self.center.tolist() if self.center is not None else None}
