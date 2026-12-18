"""Prepare deterministic task batches and commit resumable, validated recordings."""

from __future__ import annotations

import hashlib
import heapq
import json
import math
import os
import runpy
import shutil
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

RUNTIME_FILES = [
    "random_navigation_plan.py",
    "parallel_navigation_capture.py",
    "rgb_capture_quality.py",
    "navigation_exploration.py",
    "navigation_batch_store.py",
    "bulk_navigation_runtime.py",
    "batch_navigation.py",
    "navigation_io_utils.py",
    "navigation_async_writer.py",
    "navigation_async_runtime.py",
    "archive_navigation_spool.py",
]


def lookup_local_spool(batch: Path) -> Path | None:
    """Find local async controls before touching a potentially unavailable NFS mount."""
    utilities = runpy.run_path(str(Path(__file__).with_name("navigation_io_utils.py")))
    return utilities["lookup_spool"](batch)


def read_json(path: Path) -> dict | list:
    """Read a JSON artifact."""
    return json.loads(path.read_text())


def write_json(path: Path, value: dict | list) -> None:
    """Publish a JSON record atomically after flushing its complete content."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def hash_file(path: Path) -> str:
    """Hash a source or data artifact incrementally."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def folder_bytes(folder: Path) -> int:
    """Count regular file bytes without descending through directory symlinks."""
    return sum((Path(parent) / name).stat().st_size for parent, _, files in os.walk(folder) for name in files)


def compute_distances(grid, goal: list) -> dict:
    """Compute collision-safe geodesic distances from a goal to all reachable cells."""
    start = grid.to_cell(goal)
    distances = {start: 0.0}
    queue = [(0.0, start)]
    while queue:
        cost, cell = heapq.heappop(queue)
        if cost != distances[cell]:
            continue
        for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]:
            x, y = cell[0] + dx, cell[1] + dy
            if not grid.is_safe(grid.to_world((x, y))):
                continue
            if dx and dy and (not grid.safe[cell[1], x] or not grid.safe[y, cell[0]]):
                continue
            value = cost + math.hypot(dx, dy) * grid.resolution
            if value < distances.get((x, y), math.inf):
                distances[x, y] = value
                heapq.heappush(queue, (value, (x, y)))
    return distances


def derive_calibration(asset: Path, config: dict) -> dict:
    """Derive pinhole calibration from the exact frozen asset used for execution."""
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(asset))
    camera = UsdGeom.Camera(stage.GetPrimAtPath(config["camera_path"]))
    cache = UsdGeom.XformCache()
    relative = (
        cache.GetLocalToWorldTransform(camera.GetPrim())
        * cache.GetLocalToWorldTransform(stage.GetPrimAtPath(config["base_path"])).GetInverse()
    )
    focal = camera.GetFocalLengthAttr().Get()
    return {
        "resolution_hw": [480, 640],
        "K": [
            [640 * focal / camera.GetHorizontalApertureAttr().Get(), 0, 320],
            [0, 480 * focal / camera.GetVerticalApertureAttr().Get(), 240],
            [0, 0, 1],
        ],
        "base_from_camera_usd_row_vector": [list(row) for row in relative],
        "camera_axes_usd": "+X right, +Y up, -Z forward",
        "optical_axes": "+X right, +Y down, +Z forward",
        "depth_type": "optical-axis Z, distance_to_image_plane",
        "depth_unit": "uint16 millimeter PNG; invalid=0",
        "valid_depth_range_m": [0.2, 8.0],
        "status": "Uncalibrated simulation pinhole and mounting estimates",
    }


def prepare_batch(
    workspace: Path,
    config_path: Path,
    output: Path,
    *,
    count: int | None = None,
    seed: int | None = None,
    purpose: str = "production",
) -> dict:
    """Create an immutable run manifest, safe random tasks, maps and runtime snapshots.

    Args:
        workspace: Navigation project with authored kitchen and robot assets.
        config_path: Batch configuration with targets, rates, and resource budgets.
        output: New batch directory, which must not already exist.
        count: Override the configured task count.
        seed: Override the configured random seed.
        purpose: Use ``smoke`` to exclude verification recordings from training.
    """
    if output.exists():
        raise FileExistsError(f"Batch directory already exists: {output}")
    config = read_json(config_path)
    config["task_count"] = int(count if count is not None else config["task_count"])
    config["seed"] = int(seed if seed is not None else config["seed"])
    io_options = config.get("io", {})
    if io_options.get("mode", "sync") not in {"sync", "async_ssd"}:
        raise ValueError("Unknown image I/O mode")
    if io_options.get("mode") == "async_ssd":
        if not 0 < io_options.get("ssd_low_gib", 96) < io_options.get("ssd_high_gib", 128):
            raise ValueError("SSD low water must be positive and below high water")
        if (
            min(
                io_options.get("encode_workers", 4),
                io_options.get("max_inflight_frames", 32),
                io_options.get("raw_buffer_bytes", 1024**3),
                io_options.get("checkpoint_frames", 16),
                io_options.get("checkpoint_seconds", 2),
                io_options.get("ssd_min_free_gib", 80),
            )
            <= 0
        ):
            raise ValueError("Invalid asynchronous I/O limits")
        if not 0 <= io_options.get("png_compress_level", 1) <= 9:
            raise ValueError("Invalid PNG compression level")
    if config["task_count"] <= 0 or config["task_count"] > 100000:
        raise ValueError("Task count must be between 1 and 100000")
    if 120 % config["render"]["observation_hz"] or config["physics_concurrency"] not in [1, 2]:
        raise ValueError("Observation rate must divide 120; supported physical concurrency is 1 or 2")
    expected_profile = {
        "concurrency": 1,
        "rgb_native_hw": [1920, 2560],
        "output_hw": [480, 640],
        "rt_subframes": 8,
        "samples_per_pixel": 4,
        "include_overview": False,
    }
    if any(config["render"].get(key) != value for key, value in expected_profile.items()):
        raise ValueError("The validated bulk RGB-D profile is fixed; unsupported render settings were supplied")
    if not 1 <= config["max_attempts"] <= 5 or not 5 <= config["search"]["max_episode_seconds"] <= 300:
        raise ValueError("Invalid retry count or episode duration")
    helpers = runpy.run_path(str(workspace / "scripts/random_navigation_plan.py"))
    output.mkdir(parents=True)
    preparation = helpers["prepare_plan"](str(workspace), str(output), config["seed"])
    grid = helpers["SafeGrid"](
        workspace, preparation["collision_circumscribed_radius_m"] + preparation["safety_margin_m"]
    )
    recording = read_json(workspace / "config/recording_demo.json")
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(recording["scene"])
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"], False, True)
    targets = []
    for specification in config["targets"]:
        prim = stage.GetPrimAtPath(specification["path"])
        if not prim or not prim.IsActive():
            raise ValueError(f"Missing target prim: {specification['path']}")
        center = list(bounds.ComputeWorldBound(prim).ComputeAlignedRange().GetMidpoint())
        goal = grid.snap(specification["approach_anchor_xy"])
        targets.append(
            {
                "name": specification["name"],
                "path": specification["path"],
                "center_m": center,
                "goal_xy": goal.tolist(),
                "goal_yaw": math.atan2(center[1] - goal[1], center[0] - goal[0]),
            }
        )
    distance_maps = {target["name"]: compute_distances(grid, target["goal_xy"]) for target in targets}
    rng = np.random.default_rng(config["seed"])
    assignments = [targets[index % len(targets)] for index in range(config["task_count"])]
    rng.shuffle(assignments)
    target_occurrences = Counter()
    tasks, unique = [], set()
    for index, target in enumerate(assignments):
        distances = distance_maps[target["name"]]
        tier = ["near", "medium", "far", "far", "medium"][target_occurrences[target["name"]] % 5]
        target_occurrences[target["name"]] += 1
        low, high = {"near": (0.65, 1.25), "medium": (1.25, 2.5), "far": (2.5, 6.0)}[tier]
        cells = sorted(cell for cell, distance in distances.items() if low <= distance < high)
        if not cells:
            cells = sorted(cell for cell, distance in distances.items() if distance >= 0.65)
        if not cells:
            raise RuntimeError(f"No valid starts for target {target['name']}")
        for _ in range(1000):
            cell = cells[int(rng.integers(len(cells)))]
            yaw = float(rng.uniform(-math.pi, math.pi))
            key = (target["name"], *cell, int((yaw + math.pi) / (math.pi / 12)))
            if key not in unique:
                unique.add(key)
                break
        else:
            raise RuntimeError("Requested task count exhausts the unique start and heading bins")
        start = grid.to_world(cell)
        path = grid.plan(start, target["goal_xy"])
        block = np.floor((start - grid.origin) / 0.5).astype(int).tolist()
        family = f"{config['layout_id']}:{target['name']}:{block[0]}:{block[1]}"
        fraction = int(hashlib.sha256(family.encode()).hexdigest()[:8], 16) % 100
        split = "train" if fraction < 80 else "validation_same_layout" if fraction < 90 else "test_same_layout"
        tasks.append(
            {
                "id": f"task_{index:06d}",
                "task_id": f"task_{index:06d}",
                "family_id": family,
                "split": split,
                "seed": int(rng.integers(0, 2**31)),
                "target": target,
                "start_xy": start.tolist(),
                "start_yaw": yaw,
                "search_policy": "adaptive_hybrid",
                "category": tier,
                "geodesic_distance_m": distances[cell],
                "expert_reference_path": path,
            }
        )
    assets = output / "assets"
    shutil.copytree(workspace / "maps", assets / "maps")
    runtime = output / "runtime_snapshot"
    runtime.mkdir()
    for name in RUNTIME_FILES:
        shutil.copy2(workspace / "scripts" / name, runtime / name)
    environment_path = (
        Path(read_json(workspace / "config/collection.json")["data_root"]) / "manifests/environment_current.json"
    )
    environment = read_json(environment_path)
    plan = {
        **preparation,
        "targets": targets,
        "tasks": tasks,
        "observation_points": [],
        "recording_config": recording,
        "map_workspace": str(assets),
        "camera_calibration": derive_calibration(Path(preparation["frozen_robot_asset"]), recording),
        "max_episode_seconds": config["search"]["max_episode_seconds"],
        "policy": "Depth coverage memory, bounded adaptive scans, online safe observation goals, confirmed target approach",
    }
    write_json(output / "tasks.json", plan)
    write_json(output / "batch_config.json", config)
    source_hashes = {
        str(path.relative_to(output)): hash_file(path)
        for path in [
            output / "tasks.json",
            output / "batch_config.json",
            Path(preparation["frozen_robot_asset"]),
            *runtime.glob("*.py"),
            *sorted((assets / "maps").glob("*")),
        ]
        if path.is_file()
    }
    source_scenes = {
        str(workspace / "scenes" / name): hash_file(workspace / "scenes" / name)
        for name in ["kitchen_l1_navigation.usda", "kitchen_l1_recording_demo.usda"]
    }
    manifest = {
        "schema_version": config.get("schema_version", 2),
        "prepared_unix_s": time.time(),
        "workspace": str(workspace),
        "purpose": purpose,
        "environment": environment,
        "source_hashes": source_hashes,
        "source_scene_hashes": source_scenes,
        "task_count": len(tasks),
        "target_counts": dict(Counter(task["target"]["name"] for task in tasks)),
        "target_sampling": "Balanced random permutation of static object targets; object locations unchanged",
        "split_counts": dict(Counter(task["split"] for task in tasks)),
        "evaluation_scope": "One fixed kitchen layout; same-layout splits are not unseen-scene evaluation",
        "training_eligible_after_qa": purpose == "production",
        "privileged_expert_inputs": [
            "static collision map",
            "simulation pose",
            "semantic ground truth",
            "goal pose after detection",
        ],
        "learner_inputs": ["front RGB", "front depth", "target category", "previous applied body command"],
        "human_interface": "Optional addressed velocity-command file; disabled by default",
    }
    write_json(output / "manifest.json", manifest)
    write_json(output / "status.json", {"phase": "prepared", "task_count": len(tasks), "started": False})
    return manifest


def validate_sources(batch: Path) -> None:
    """Reject changes to frozen tasks, code, map, robot or source scene layers."""
    manifest = read_json(batch / "manifest.json")
    for relative, expected in manifest["source_hashes"].items():
        if hash_file(batch / relative) != expected:
            raise RuntimeError(f"Immutable batch source changed: {relative}")
    for source, expected in manifest["source_scene_hashes"].items():
        if hash_file(Path(source)) != expected:
            raise RuntimeError(f"Referenced scene changed after preparation: {source}")


def validate_physical(episode: Path, *, position_tolerance: float = 0.08) -> dict:
    """Validate real wheel-driven states and commit eligible physical attempts."""
    info = read_json(episode / "episode.json")
    data = np.load(episode / "trajectory.npz")
    states, commands = data["states"], data["commands"]
    errors = []
    if states.ndim != 2 or states.shape[1] != 21 or len(states) < 2 or not np.isfinite(states).all():
        errors.append("invalid_states")
    elif not np.allclose(np.diff(states[:, 1]), 1 / 120, atol=1e-7):
        errors.append("physics_timestamps")
    if commands.ndim != 2 or commands.shape[1] != 6 or not np.isfinite(commands).all():
        errors.append("invalid_commands")
    if info["outcome"] != "success":
        errors.append(info["outcome"])
    if info["obstacle_contacts"] or info["obstacle_overlap_paths"]:
        errors.append("obstacle_collision")
    if info["position_error_m"] > position_tolerance or info.get("heading_error_rad", math.inf) > 0.12:
        errors.append("goal_error")
    if info["robot_pose_written_during_execution"]:
        errors.append("pose_written")
    if info.get("first_detection_s") is None:
        errors.append("target_never_confirmed")
    hashes = {
        name: hash_file(episode / name)
        for name in [
            "trajectory.npz",
            "episode.json",
            "events.jsonl",
            "observations.jsonl",
            "control_sources.jsonl",
            "expert_coverage.npz",
        ]
    }
    result = {
        "accepted": not errors,
        "errors": sorted(set(errors)),
        "physics_states": len(states),
        "human_takeovers": info.get("human_takeovers", 0),
        "source_hashes": hashes,
    }
    write_json(episode / "qa.json", result)
    write_json(
        episode / "complete.json",
        {
            "committed": True,
            "accepted": not errors,
            "task_id": info["task"]["task_id"],
            "attempt_id": info["id"],
            "outcome": info["outcome"],
            "qa_sha256": hash_file(episode / "qa.json"),
        },
    )
    return result


def collect_attempts(batch: Path, *, verify: bool = True) -> dict[str, list[dict]]:
    """Rebuild task progress from committed artifacts rather than trusting a mutable counter."""
    result: dict[str, list[dict]] = {}
    for episode in sorted((batch / "physics").glob("n*/task_*_a*")):
        info_path = episode / "episode.json"
        task_id = episode.name.rsplit("_a", 1)[0]
        if (episode / "complete.json").exists():
            complete = read_json(episode / "complete.json")
            if hash_file(episode / "qa.json") != complete["qa_sha256"]:
                raise RuntimeError(f"Physical commit checksum failed: {episode}")
            qa = read_json(episode / "qa.json")
            if verify and any(hash_file(episode / name) != digest for name, digest in qa["source_hashes"].items()):
                raise RuntimeError(f"Physical data checksum failed: {episode}")
            item = {**complete, "directory": str(episode)}
        else:
            item = {
                "task_id": task_id,
                "attempt_id": episode.name,
                "accepted": False,
                "committed": False,
                "outcome": "uncommitted_interruption",
                "directory": str(episode),
            }
        if info_path.exists():
            item["human_takeovers"] = read_json(info_path).get("human_takeovers", 0)
        result.setdefault(task_id, []).append(item)
    known = {item["attempt_id"] for values in result.values() for item in values}
    for path in sorted((batch / "attempt_intents").glob("*.json")):
        intent = read_json(path)
        if intent["attempt_id"] not in known:
            result.setdefault(intent["task_id"], []).append(
                {**intent, "committed": False, "accepted": False, "outcome": "uncommitted_interruption"}
            )
    for values in result.values():
        values.sort(key=lambda item: item["attempt_id"])
        if sum(item["accepted"] for item in values) > 1:
            raise RuntimeError("More than one accepted attempt exists for a logical task")
    return result


def attempt_budget_used(attempts: list[dict]) -> int:
    """Count terminal failures and successes while permitting interrupted jobs to resume."""
    return sum(item["outcome"] not in ["interrupted", "uncommitted_interruption"] for item in attempts)


def summarize_status(batch: Path, *, prefer_local: bool = True) -> dict:
    """Report attempts, failures, pending tasks and completed observations."""
    spool = lookup_local_spool(batch) if prefer_local else None
    if spool is not None and (spool / "base_summary.json").exists() and (spool / "status.json").exists():
        summary = read_json(spool / "base_summary.json")
        state = read_json(spool / "status.json")
        base_ids = set(summary.pop("base_rendered_ids", []))
        receipts = [read_json(path) for path in (spool / "receipts").glob("*.json") if path.stem not in base_ids]
        summary.update(
            phase=state.get("phase"),
            current=state,
            spool=str(spool),
            io_mode="async_ssd",
            stop_requested=(spool / "STOP").exists(),
        )
        summary["rendered_episodes"] += len(receipts)
        summary["rendered_frames"] += sum(row["frames"] for row in receipts)
        if (spool / "io_status.json").exists():
            summary["io"] = read_json(spool / "io_status.json")
        if (spool / "archive_status.json").exists():
            summary["archive"] = read_json(spool / "archive_status.json")
        return summary
    manifest = read_json(batch / "manifest.json")
    config = read_json(batch / "batch_config.json")
    status = read_json(batch / "status.json")
    active_ids = set(status.get("active", [])) if status.get("phase") == "recording" else set()
    attempts = collect_attempts(batch, verify=False)
    flat = [item for values in attempts.values() for item in values]
    active = [item for item in flat if item["attempt_id"] in active_ids and not item["committed"]]
    terminal = [item for item in flat if item not in active]
    accepted = [item for values in attempts.values() for item in values if item["accepted"]]
    exhausted = sum(
        not any(item["accepted"] for item in values) and attempt_budget_used(values) >= config["max_attempts"]
        for values in attempts.values()
    )
    rendered = [read_json(path) for path in sorted((batch / "renders").glob("*/complete.json"))]
    return {
        "phase": status.get("phase"),
        "task_count": manifest["task_count"],
        "attempt_count": len(flat),
        "active_attempts": len(active),
        "accepted_tasks": len(accepted),
        "exhausted_tasks": exhausted,
        "pending_tasks": manifest["task_count"] - len(accepted) - exhausted,
        "attempt_success_fraction": len(accepted) / len(terminal) if terminal else None,
        "failure_counts": dict(Counter(item["outcome"] for item in terminal if not item["accepted"])),
        "rendered_episodes": len(rendered),
        "rendered_frames": sum(item["frames"] for item in rendered),
        "autonomous_successes": sum(item.get("human_takeovers", 0) == 0 for item in accepted),
        "human_assisted_successes": sum(item.get("human_takeovers", 0) > 0 for item in accepted),
        "training_eligible": manifest["training_eligible_after_qa"],
        "stop_requested": (batch / "STOP").exists(),
    }


class StorageBudget:
    """Bound batch storage and stop cleanly before filling the shared data volume."""

    def __init__(self, batch: Path, options: dict) -> None:
        self.batch = batch
        self.options = options
        self.used = folder_bytes(batch)

    def check(self, additional_bytes: int = 0) -> None:
        """Check available space and the configured per-batch byte limit."""
        free = shutil.disk_usage(self.batch).free
        if free < self.options["min_free_gib"] * 1024**3:
            raise RuntimeError("Storage budget reached: free space is below min_free_gib")
        if self.used + additional_bytes > self.options["max_batch_gib"] * 1024**3:
            raise RuntimeError("Storage budget reached: batch exceeds max_batch_gib")


def validate_render(episode: Path, source: Path, expected_steps: np.ndarray) -> dict:
    """Validate every PNG and exact image-state alignment before publishing a render commit."""
    frames = [json.loads(line) for line in (episode / "privileged_frames.jsonl").read_text().splitlines()]
    samples = [json.loads(line) for line in (episode / "samples.jsonl").read_text().splitlines()]
    trace = np.load(source / "trajectory.npz")["states"]
    if len(frames) != len(expected_steps) or len(samples) != len(frames):
        raise RuntimeError("Incomplete render sequence")
    for index, step in enumerate(expected_steps):
        frame = frames[index]
        if frame["physics_step"] != int(step) or not np.allclose(
            [*frame["position_m"], *frame["orientation_wxyz"]], trace[step, 2:9], atol=1e-6
        ):
            raise RuntimeError("Render-state alignment failed")
        for modality in ["rgb", "depth_mm"]:
            with Image.open(episode / modality / f"frame_{index:06d}.png") as image:
                if image.size != (640, 480):
                    raise RuntimeError("Unexpected sensor output dimensions")
                image.verify()
        if any(key in samples[index] for key in ["position_m", "distance_to_goal_m", "world_map", "goal_xy"]):
            raise RuntimeError("Privileged fields leaked into learner samples")
    result = {
        "passed": True,
        "frames": len(frames),
        "modalities_complete": True,
        "png_integrity": True,
        "pose_alignment": True,
        "learner_privilege_check": True,
        "minimum_valid_depth_fraction": min(row["valid_depth_fraction"] for row in frames),
    }
    write_json(episode / "qa.json", result)
    return result
