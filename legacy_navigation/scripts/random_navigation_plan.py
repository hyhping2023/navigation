"""Prepare seeded, conservatively collision-checked tasks for the L1 pilot batch."""

from __future__ import annotations

import heapq
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt


def wrap_angle(angle: float) -> float:
    """Wrap a yaw difference to [-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


class SafeGrid:
    """Conservative grid for a complete in-place robot rotation."""

    def __init__(self, workspace: Path, radius: float) -> None:
        self.resolution = 0.05
        self.origin = np.array([-2.65, -1.85])
        self.image = np.asarray(Image.open(workspace / "maps/kitchen.pgm"))
        self.free = (self.image[::-1] == 254).copy()
        padded = np.pad(self.free, 1)
        self.clearance = distance_transform_edt(padded)[1:-1, 1:-1] * self.resolution
        # Include half the cell diagonal in addition to the physical robot radius.
        self.safe = self.free & (self.clearance >= radius + 0.03536)

    def to_cell(self, position: list | np.ndarray) -> tuple[int, int]:
        cell = np.floor((np.asarray(position)[:2] - self.origin) / self.resolution).astype(int)
        return int(cell[0]), int(cell[1])

    def to_world(self, cell: tuple[int, int]) -> np.ndarray:
        return self.origin + (np.asarray(cell) + 0.5) * self.resolution

    def is_safe(self, position: list | np.ndarray) -> bool:
        x, y = self.to_cell(position)
        return 0 <= y < self.safe.shape[0] and 0 <= x < self.safe.shape[1] and bool(self.safe[y, x])

    def snap(self, position: list) -> np.ndarray:
        cells = np.argwhere(self.safe)[:, ::-1]
        points = self.origin + (cells + 0.5) * self.resolution
        return points[np.linalg.norm(points - position, axis=1).argmin()]

    def line_is_safe(self, start: np.ndarray, end: np.ndarray) -> bool:
        count = max(2, int(np.linalg.norm(end - start) / 0.015) + 1)
        return all(self.is_safe(p) for p in np.linspace(start, end, count))

    def plan(self, start: list | np.ndarray, goal: list | np.ndarray) -> list:
        first, last = self.to_cell(start), self.to_cell(goal)
        if not self.is_safe(start) or not self.is_safe(goal):
            raise ValueError("Unsafe path endpoint")
        queue = [(0.0, first)]
        cost = {first: 0.0}
        parent = {}
        while queue:
            _, current = heapq.heappop(queue)
            if current == last:
                break
            for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]:
                nxt = current[0] + dx, current[1] + dy
                if not self.is_safe(self.to_world(nxt)):
                    continue
                if dx and dy and (not self.safe[current[1], nxt[0]] or not self.safe[nxt[1], current[0]]):
                    continue
                value = cost[current] + math.hypot(dx, dy)
                if value < cost.get(nxt, math.inf):
                    cost[nxt] = value
                    parent[nxt] = current
                    heapq.heappush(queue, (value + math.dist(nxt, last), nxt))
        if last not in cost:
            raise ValueError("No connected safe path")
        cells = [last]
        while cells[-1] != first:
            cells.append(parent[cells[-1]])
        points = [self.to_world(c) for c in reversed(cells)]
        points[0], points[-1] = np.asarray(start), np.asarray(goal)
        result = [points[0]]
        index = 0
        while index < len(points) - 1:
            candidate = len(points) - 1
            while candidate > index + 1 and not self.line_is_safe(points[index], points[candidate]):
                candidate -= 1
            result.append(points[candidate])
            index = candidate
        if not all(self.line_is_safe(a, b) for a, b in zip(result[:-1], result[1:])):
            raise ValueError("Unsafe simplified path")
        return [p.tolist() for p in result]


def prepare_frozen_robot(workspace: Path, folder: Path) -> Path:
    """Freeze selected SDK visuals so engine switching cannot reactivate their physics."""
    from pxr import Sdf, Usd

    config = json.loads((workspace / "config/recording_demo.json").read_text())
    output = folder / "assets/l1_pilot_frozen_visual.usdc"
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        return output
    mask = Usd.StagePopulationMask([Sdf.Path("/World/L1Air"), Sdf.Path("/World/DemoMaterials")])
    stage = Usd.Stage.OpenMasked(config["scene"], mask)
    stage.SetEditTarget(stage.GetSessionLayer())
    sdk = stage.GetPrimAtPath("/World/L1Air/DemoPhysics/Base/Visual/SDKModel")
    sdk.GetVariantSet("Physics").SetVariantSelection("none")
    stage.Flatten().Export(str(output))
    return output


def prepare_plan(workspace: str, output: str, seed: int = 20261017) -> dict:
    """Derive the authored collision footprint and generate four seeded pilot tasks."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    root, folder = Path(workspace), Path(output)
    folder.mkdir(parents=True, exist_ok=True)
    config = json.loads((root / "config/recording_demo.json").read_text())
    stage = Usd.Stage.Open(config["scene"])
    base = stage.GetPrimAtPath(config["base_path"])
    inverse = UsdGeom.XformCache().GetLocalToWorldTransform(base).GetInverse()
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"], False, True)
    colliders = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(config["robot_root"])):
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:
            continue
        bounds = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        low, high = bounds.GetMin(), bounds.GetMax()
        corners = np.array(
            [
                list(inverse.Transform(Gf.Vec3d(x, y, z)))
                for x in [low[0], high[0]]
                for y in [low[1], high[1]]
                for z in [low[2], high[2]]
            ]
        )
        colliders.append(
            {"path": str(prim.GetPath()), "min": corners.min(axis=0).tolist(), "max": corners.max(axis=0).tolist()}
        )
    radius = max(
        math.hypot(x, y)
        for box in colliders
        for x in [box["min"][0], box["max"][0]]
        for y in [box["min"][1], box["max"][1]]
    )
    safety_margin = 0.05
    grid = SafeGrid(root, radius + safety_margin)
    targets = []
    for name, path, anchor in [
        ("sink", "Sink054", [1.3, 1.2]),
        ("stove", "Stovetop012_01", [0.5, 1.35]),
        ("fridge", "Refrigerator001", [-1.05, 0.6]),
    ]:
        prim = stage.GetPrimAtPath("/World/Kitchen/" + path)
        bounds = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        center = np.array(list(bounds.GetMidpoint()))
        goal = grid.snap(anchor)
        targets.append(
            {
                "name": name,
                "path": str(prim.GetPath()),
                "center_m": center.tolist(),
                "goal_xy": goal.tolist(),
                "goal_yaw": math.atan2(center[1] - goal[1], center[0] - goal[0]),
            }
        )
    rng = np.random.default_rng(seed)
    templates = [
        ("sink", [1.6, 0.2], "heading_aligned"),
        ("fridge", [-1.1, -0.75], "heading_reversed"),
        ("stove", [0.9, -0.95], "opposite_side_of_island"),
        ("sink", [-0.9, 0.9], "around_island"),
    ]
    tasks = []
    for index, (name, anchor, category) in enumerate(templates):
        target = next(t for t in targets if t["name"] == name)
        start = grid.snap((np.asarray(anchor) + rng.uniform(-0.12, 0.12, 2)).tolist())
        bearing = math.atan2(target["center_m"][1] - start[1], target["center_m"][0] - start[0])
        yaw = bearing + (math.pi if category == "heading_reversed" else rng.uniform(-0.25, 0.25))
        if category in ["opposite_side_of_island", "around_island"]:
            yaw = float(rng.uniform(-math.pi, math.pi))
        path = grid.plan(start, target["goal_xy"])
        tasks.append(
            {
                "id": f"pilot_{index:02d}",
                "seed": seed + index,
                "target": target,
                "category": category,
                "start_xy": start.tolist(),
                "start_yaw": wrap_angle(yaw),
                "path": path,
                "planned_distance_m": sum(math.dist(a, b) for a, b in zip(path[:-1], path[1:])),
            }
        )
    observation_points = [
        grid.snap(p).tolist() for p in [[-0.9, -0.95], [1.45, 0.1], [1.35, 1.2], [0.5, 1.35], [-1.05, 0.6]]
    ]
    report = {
        "seed": seed,
        "scene": config["scene"],
        "footprint_colliders": colliders,
        "collision_circumscribed_radius_m": radius,
        "safety_margin_m": safety_margin,
        "grid_cell_diagonal_margin_m": 0.03536,
        "safe_cells": int(grid.safe.sum()),
        "targets": targets,
        "observation_points": observation_points,
        "tasks": tasks,
        "policy": "Bounded physical scan, then nearest unvisited safe observation point; target approach after visible",
        "visibility": "Simulation semantic segmentation oracle, not a learned deployed detector",
        "physics_hz": 120,
        "control_hz": 30,
        "visibility_hz": 5,
        "reference_rgbd_hz": 5,
    }
    report["frozen_robot_asset"] = str(prepare_frozen_robot(root, folder))
    (folder / "tasks.json").write_text(json.dumps(report, indent=2) + "\n")
    canvas = Image.fromarray(grid.image).convert("RGB").resize((654, 552))
    draw = ImageDraw.Draw(canvas)
    colors = [(235, 65, 65), (65, 125, 245), (230, 155, 20), (130, 60, 220)]

    def pixel(point: list) -> tuple:
        col, row = grid.to_cell(point)
        return (col * 6 + 3, (grid.image.shape[0] - 1 - row) * 6 + 3)

    for task, color in zip(tasks, colors):
        draw.line([pixel(p) for p in task["path"]], fill=color, width=4)
        for point in [task["start_xy"], task["target"]["goal_xy"]]:
            x, y = pixel(point)
            draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=color)
        draw.text(pixel(task["start_xy"]), task["id"], fill=color)
    canvas.save(folder / "planned_routes.png")
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = prepare_plan(args.workspace, args.output)
    print(
        json.dumps(
            {
                "radius": result["collision_circumscribed_radius_m"],
                "safe_cells": result["safe_cells"],
                "tasks": result["tasks"],
            },
            indent=2,
        )
    )
