"""Independent online RGB geometry + semantic approach policy."""
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from .mapping import LocalMap
from .targets import TargetMemory
from .planner import Navigator


class Policy:
    def __init__(self, config, geometry, perception, diagnostics=None):
        self.config, self.geometry, self.perception = config, geometry, perception
        self.grid, self.target, self.navigator = LocalMap(config), TargetMemory(config), Navigator(config)
        self.diagnostics = Path(diagnostics) if diagnostics else None
        self.episode = 0
        self.category = None

    def reset(self, category):
        if category not in self.config["categories"]:
            raise ValueError("Unknown target category")
        self.geometry.reset()
        self.grid.reset()
        self.target.reset()
        self.navigator.reset()
        self.navigator.category = category
        self.category, self.last_perception, self.last_time = category, -1e6, -1.
        self.frame = 0
        self.episode += 1
        return {"ready": True, "config_sha256": hashlib.sha256(json.dumps(self.config, sort_keys=True).encode()).hexdigest()}

    def step(self, observation):
        if self.category is None or observation.time_s <= self.last_time:
            raise ValueError("Reset and strictly increasing RGB timestamps required")
        start = time.perf_counter()
        self.last_time = observation.time_s
        geometry = self.geometry.step(observation)
        geometry_time = time.perf_counter()-start
        if geometry.tracked:
            self.grid.update(geometry, observation.time_s)
        detections = []
        detected = False
        if (self.perception is not None and geometry.tracked and
                observation.time_s-self.last_perception >= self.config["perception"]["period_s"]-1e-8):
            detections = self.perception.detect(observation.rgb, self.category)
            self.target.update(detections, geometry, observation.time_s)
            self.last_perception = observation.time_s
            detected = True
        action, controller = self.navigator.decide(self.grid, geometry, self.target, observation.time_s)
        result = {"action_id": int(action), "action": action.name, "terminal": action.name == "ARRIVE",
                  "reason": controller["reason"], "tracked": geometry.tracked, "inliers": geometry.inliers,
                  "geometry_source": geometry.source, "geometry_wall_s": geometry_time,
                  "controller_state": controller, "mapping_state": self.grid.stats,
                  "target_state": self.target.diagnostics(observation.time_s),
                  "detection_ran": detected, "detection_count": len(detections),
                  "latency_wall_s": time.perf_counter()-start,
                  "oracle_used_for_control": False, "sensor_depth_enabled": False}
        if self.diagnostics:
            folder = self.diagnostics / f"episode_{self.episode:03d}_{self.category}"
            folder.mkdir(parents=True, exist_ok=True)
            known, occupied = self.grid.layers()
            # These are the actual causal outputs used by the policy, never replay.
            arrays = {"known": known, "occupied": occupied, "origin": self.grid.origin,
                      "resolution": np.array(self.grid.resolution),
                      "map_from_base": geometry.map_from_base, "depth_m": geometry.depth_m,
                      "mask": self.target.last_mask if detected and self.target.last_seen == observation.time_s
                      else np.zeros((480, 640), bool)}
            np.savez_compressed(folder/f"frame_{self.frame:06d}.npz", **arrays)
            with (folder/"predictions.jsonl").open("a") as stream:
                stream.write(json.dumps({"frame": self.frame, "time_s": observation.time_s, **result}, allow_nan=False)+"\n")
        self.frame += 1
        return result
