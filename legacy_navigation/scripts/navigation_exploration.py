"""Maintain depth-based view coverage and choose target-independent observation goals."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import binary_dilation, uniform_filter


class ExplorationMemory:
    """Track observed space using depth and privileged expert localization.

    Args:
        grid: Collision-inflated static expert planning grid.
        calibration: Pinhole intrinsics and camera-to-base transform.
        options: Search distance, scan budget, and coverage parameters.

    The known collision map provides safety constraints. Depth observations provide
    view coverage; this class does not claim to reconstruct an unknown occupancy map.
    """

    def __init__(self, grid: Any, calibration: dict, options: dict) -> None:
        self.grid = grid
        self.options = options
        self.seen = np.zeros_like(grid.safe)
        self.visit_count = np.zeros_like(grid.safe, dtype=np.uint16)
        self.calibration = calibration
        self.camera_from_base = np.linalg.inv(np.asarray(calibration["base_from_camera_usd_row_vector"]))
        self.safe_cells = np.argwhere(grid.safe)
        points = grid.origin + (self.safe_cells[:, ::-1] + 0.5) * grid.resolution
        height = float(options.get("coverage_height_m", 0.65))
        self.points = np.column_stack([points, np.full(len(points), height), np.ones(len(points))])
        self.recent_gain: list[int] = []
        self.observer_history: list[list[float]] = []
        self.updates = 0

    def observe(self, depth: np.ndarray, position: np.ndarray, yaw: float) -> dict:
        """Update line-of-sight coverage using an actual optical-axis depth image."""
        cosine, sine = math.cos(yaw), math.sin(yaw)
        world_from_base = np.array([[cosine, sine, 0, 0], [-sine, cosine, 0, 0], [0, 0, 1, 0], [*position[:3], 1]])
        local = self.points @ np.linalg.inv(world_from_base) @ self.camera_from_base
        forward = -local[:, 2]
        intrinsics = np.asarray(self.calibration["K"])
        height, width = depth.shape
        scale_x, scale_y = width / self.calibration["resolution_hw"][1], height / self.calibration["resolution_hw"][0]
        denominator = np.maximum(forward, 1e-6)
        col = np.rint((intrinsics[0, 0] * local[:, 0] / denominator + intrinsics[0, 2]) * scale_x).astype(int)
        row = np.rint((intrinsics[1, 2] - intrinsics[1, 1] * local[:, 1] / denominator) * scale_y).astype(int)
        inside = (forward > 0.2) & (forward < 5) & (col >= 0) & (col < width) & (row >= 0) & (row < height)
        candidates = np.flatnonzero(inside)
        measured = depth[row[candidates], col[candidates]]
        visible = candidates[np.isfinite(measured) & (measured >= forward[candidates] - 0.06)]
        cells = self.safe_cells[visible]
        before = int(self.seen.sum())
        self.seen[cells[:, 0], cells[:, 1]] = True
        cell_x, cell_y = self.grid.to_cell(position)
        if self.grid.is_safe(position):
            self.seen[cell_y, cell_x] = True
            self.visit_count[cell_y, cell_x] = min(65535, int(self.visit_count[cell_y, cell_x]) + 1)
        gain = int(self.seen.sum()) - before
        self.recent_gain.append(gain)
        self.recent_gain = self.recent_gain[-8:]
        self.updates += 1
        return {"new_cells": gain, "seen_cells": int(self.seen.sum()), "safe_cells": int(self.grid.safe.sum())}

    def should_end_scan(self, angle: float, elapsed_s: float) -> bool:
        """End a short scan when its angular budget or information budget is exhausted."""
        maximum = math.radians(float(self.options.get("scan_max_degrees", 100)))
        minimum = math.radians(float(self.options.get("scan_min_degrees", 30)))
        low_gain = len(self.recent_gain) >= 4 and sum(self.recent_gain[-4:]) <= 2
        return angle >= maximum or elapsed_s >= 4.5 or (angle >= minimum and low_gain)

    def choose(self, position: np.ndarray) -> tuple[list, tuple[int, int], dict] | None:
        """Choose a safe reachable view goal without receiving any hidden target location."""
        unknown = self.grid.safe & ~self.seen
        frontier = unknown & binary_dilation(self.seen, iterations=4)
        candidates = np.argwhere(frontier)
        if len(candidates) < 8:
            candidates = np.argwhere(self.grid.safe)
        points = self.grid.origin + (candidates[:, ::-1] + 0.5) * self.grid.resolution
        distance = np.linalg.norm(points - position[:2], axis=1)
        eligible = (distance >= self.options.get("min_observer_distance_m", 0.65)) & (distance <= 4.5)
        for previous in self.observer_history[-10:]:
            eligible &= np.linalg.norm(points - previous, axis=1) > 0.45
        candidates, points, distance = candidates[eligible], points[eligible], distance[eligible]
        if not len(candidates):
            return None
        window = max(3, int(2.0 / self.grid.resolution) | 1)
        gains = uniform_filter(unknown.astype(float), size=window, mode="constant")
        scores = gains[candidates[:, 0], candidates[:, 1]] / (0.5 + distance)
        if np.max(scores) < 1e-5:
            scores = 1 / (1 + distance) / (1 + self.visit_count[candidates[:, 0], candidates[:, 1]])
        ranked = np.argsort(-scores, kind="stable")
        considered: list[np.ndarray] = []
        best = None
        for index in ranked:
            if any(np.linalg.norm(points[index] - other) < 0.35 for other in considered):
                continue
            considered.append(points[index])
            try:
                path = self.grid.plan(position[:2], points[index])
            except ValueError:
                continue
            length = sum(math.dist(a, b) for a, b in zip(path[:-1], path[1:]))
            utility = float(scores[index] * (0.5 + distance[index]) / (0.5 + length))
            if best is None or utility > best[0]:
                cell = int(candidates[index, 1]), int(candidates[index, 0])
                best = (
                    utility,
                    path,
                    cell,
                    {
                        "goal_xy": points[index].tolist(),
                        "path_length_m": length,
                        "expected_gain_score": utility,
                        "seen_cells": int(self.seen.sum()),
                    },
                )
            if len(considered) >= 10:
                break
        if best is None:
            return None
        return best[1], best[2], best[3]

    def visit(self, position: np.ndarray) -> None:
        """Remember a reached observation location."""
        self.observer_history.append(position[:2].tolist())

    def save(self, output: Path) -> None:
        """Save expert coverage diagnostics separately from learner observations."""
        np.savez_compressed(
            output,
            seen=self.seen,
            visit_count=self.visit_count,
            observer_history=np.asarray(self.observer_history).reshape(-1, 2),
        )


@dataclass(frozen=True)
class VelocityCommand:
    """A bounded body velocity and its control source."""

    linear: float
    angular: float
    source: str = "automatic_expert"


class CommandMux:
    """Resolve optional human velocity commands while retaining one recording format.

    Args:
        path: File replaced atomically by a future keyboard, joystick, or ROS adapter.
        enabled: Permit human commands when explicitly enabled in the run configuration.
        max_linear: Absolute translation speed limit.
        max_angular: Absolute angular speed limit.
    """

    def __init__(self, path: Path, enabled: bool, max_linear: float = 0.18, max_angular: float = 0.6) -> None:
        self.path = path
        self.enabled = enabled
        self.max_linear = max_linear
        self.max_angular = max_angular
        self.active_tasks: set[str] = set()

    def resolve(self, task_id: str, expert: np.ndarray, now_s: float) -> VelocityCommand:
        """Use a fresh addressed human command; stale human commands produce a safe stop."""
        import json

        automatic = VelocityCommand(float(expert[0]), float(expert[1]))
        if not self.enabled:
            return automatic
        if not self.path.exists():
            return VelocityCommand(0, 0, "human_watchdog_stop") if task_id in self.active_tasks else automatic
        try:
            command = json.loads(self.path.read_text())
            if command.get("task_id") != task_id:
                return VelocityCommand(0, 0, "human_watchdog_stop") if task_id in self.active_tasks else automatic
            if not command.get("takeover"):
                self.active_tasks.discard(task_id)
                return automatic
            self.active_tasks.add(task_id)
            expires = float(command["valid_until_unix_s"])
            values = np.array([float(command["v_m_s"]), float(command["w_rad_s"])])
            if not np.isfinite(values).all() or not math.isfinite(expires) or not now_s <= expires <= now_s + 1:
                return VelocityCommand(0, 0, "human_watchdog_stop")
            return VelocityCommand(
                float(np.clip(values[0], -self.max_linear, self.max_linear)),
                float(np.clip(values[1], -self.max_angular, self.max_angular)),
                "human",
            )
        except (OSError, ValueError, KeyError, TypeError):
            return VelocityCommand(0, 0, "human_watchdog_stop")
