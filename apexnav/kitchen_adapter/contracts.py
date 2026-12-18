"""Public observations deliberately contain no simulator state or sensor depth."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import json
from pathlib import Path
import numpy as np


class Action(IntEnum):
    TURN_LEFT = 0
    TURN_RIGHT = 1
    FORWARD = 2
    BACKWARD = 3
    PAUSE = 4
    ARRIVE = 5


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else Path(__file__).parent / "config/kitchen_l1.json"
    result = json.loads(path.read_text())
    if result["action_contract"] != "differential_six_v1" or result["action_names"] != [a.name for a in Action]:
        raise ValueError("Incompatible action vocabulary")
    return result


@dataclass(frozen=True)
class Observation:
    rgb: np.ndarray
    time_s: float
    previous_action: Action

    def __post_init__(self):
        if self.rgb.shape != (480, 640, 3) or self.rgb.dtype != np.uint8:
            raise ValueError("Expected 640x480 RGB uint8")
        if not np.isfinite(self.time_s) or self.time_s < 0:
            raise ValueError("Invalid simulation timestamp")
        object.__setattr__(self, "previous_action", Action(self.previous_action))


@dataclass(frozen=True)
class Geometry:
    depth_m: np.ndarray
    map_from_camera: np.ndarray
    map_from_base: np.ndarray
    tracked: bool
    inliers: int
    source: str = "rgb_metric_pnp"

    def __post_init__(self):
        object.__setattr__(self,"tracked",bool(self.tracked))
        object.__setattr__(self,"inliers",int(self.inliers))
        if self.depth_m.shape != (480, 640) or self.map_from_camera.shape != (4, 4) or self.map_from_base.shape != (4, 4):
            raise ValueError("Invalid predicted geometry shape")
        if not np.isfinite(self.map_from_camera).all() or not np.isfinite(self.map_from_base).all():
            raise ValueError("Nonfinite pose prediction")
        if self.source not in ("rgb_metric_pnp", "rgb_droid"):
            raise ValueError("Runtime geometry must be derived from RGB")


@dataclass(frozen=True)
class Detection:
    label_index: int
    score: float
    name: str
    mask: np.ndarray


@dataclass(frozen=True)
class Plan:
    path_xy: np.ndarray
    mode: str
    target_xy: np.ndarray | None = None
    terminal_yaw: float | None = None
    target_reliable: bool = False
    clearance_forward_m: float = 0.0
    clearance_backward_m: float = 0.0
    rotation_safe: bool = False
    path_complete: bool = True
    path_version: int = 0
    diagnostics: dict | None = None

    def __post_init__(self):
        if self.mode not in ("explore", "target", "no_frontier", "no_path"):
            raise ValueError("Unknown planning state")
        if self.path_xy.ndim != 2 or self.path_xy.shape[1] != 2 or not np.isfinite(self.path_xy).all():
            raise ValueError("Invalid planner path")
