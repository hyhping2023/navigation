"""Execute resumable hybrid-search batches inside a running Isaac Sim process."""

from __future__ import annotations

import asyncio
import copy
import fcntl
import json
import math
import os
import runpy
import time
import traceback
from pathlib import Path

import numpy as np
from PIL import Image


def load_components(batch: Path) -> tuple[dict, dict, dict]:
    """Load this batch's frozen implementation without sharing mutable module globals."""
    runtime = batch / "runtime_snapshot"
    return tuple(
        runpy.run_path(str(runtime / name))
        for name in ["navigation_batch_store.py", "navigation_exploration.py", "parallel_navigation_capture.py"]
    )


def create_worker(batch: Path, store: dict, exploration: dict, capture: dict):
    """Create an expert runner with depth memory and optional addressed human input."""
    base = capture["ParallelPilot"]
    config = store["read_json"](batch / "batch_config.json")
    manifest = store["read_json"](batch / "manifest.json")

    class HybridBatchWorker(base):
        """Specialize the physical executor with online coverage and source logging."""

        def __init__(self) -> None:
            super().__init__(manifest["workspace"], str(batch))
            self.progress = batch / "worker_progress.json"
            self.input_mux = exploration["CommandMux"](
                batch / "teleop_command.json", config["teleoperation"]["enabled"]
            )
            self.active_time_s = 0.0

        async def build_stage(self, count: int, *, physical: bool, semantic: bool = False) -> float:
            """Attach native low-resolution depth to the semantic search products."""
            started = time.perf_counter()
            await super().build_stage(count, physical=physical, semantic=semantic)
            if semantic:
                for sensor in self.sensors:
                    sensor.attach_annotators("distance_to_image_plane")
                await capture["rep"].orchestrator.step_async(delta_time=0, rt_subframes=1, pause_timeline=True)
            return time.perf_counter() - started

        def begin_wave(self, states: list[dict]) -> None:
            """Allocate independent memories for each randomized episode."""
            for state in states:
                state["memory"] = exploration["ExplorationMemory"](
                    self.grid, self.plan["camera_calibration"], config["search"]
                )
                state["control_sources"] = []
                state["source"] = "automatic_expert"
                state["human_takeovers"] = 0
                state["position_history"] = []

        def observe_search(self, state: dict, sensor, position: np.ndarray, q: np.ndarray, time_s: float) -> None:
            """Update coverage from measured depth; retain negatives and phase history."""
            payload, _ = sensor.get_data("distance_to_image_plane")
            if payload is None:
                raise RuntimeError("Search depth did not initialize")
            depth = capture["as_numpy"](payload).squeeze()
            yaw = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
            coverage = state["memory"].observe(depth, position, yaw)
            state["position_history"].append((time_s, position[:2].copy(), float(state["command"][0])))
            state["position_history"] = state["position_history"][-55:]
            if len(state["position_history"]) >= 50 and state["mode"] != "search_scan":
                points = np.array([item[1] for item in state["position_history"]])
                translating = sum(item[2] > 0.05 for item in state["position_history"])
                if translating > 20 and np.max(np.linalg.norm(points - points[0], axis=1)) < 0.025:
                    state["outcome"] = "stuck"
            state["last_coverage"] = coverage

        def choose_observation(self, state: dict, position: np.ndarray) -> bool:
            """Generate an observation goal from current coverage and static safety geometry."""
            choice = state["memory"].choose(position)
            if choice is None:
                return False
            path, cell, diagnostics = choice
            state.update(path=path, waypoint=1, mode="search_move", observer=cell)
            state["events"].append(
                {
                    "time_s": self.active_time_s,
                    "event": "observation_goal_selected",
                    "target_position_used": False,
                    **diagnostics,
                }
            )
            return True

        def scan_finished(self, state: dict, time_s: float) -> bool:
            """Bound each scan using coverage gain and the configured angular budget."""
            self.active_time_s = time_s
            return state["memory"].should_end_scan(state["scan_angle"], time_s - state["scan_start"])

        def visit_observation(self, state: dict, position: np.ndarray) -> None:
            """Mark a reached observation location in this episode's memory."""
            state["memory"].visit(position)

        def select_command(self, state: dict, desired: np.ndarray, time_s: float) -> np.ndarray:
            """Log source transitions and resolve bounded optional takeover commands."""
            self.active_time_s = time_s
            task_id = state["task"]["task_id"]
            command = self.input_mux.resolve(task_id, desired, time.time())
            if command.source != state["source"]:
                state["events"].append(
                    {
                        "time_s": time_s,
                        "event": "control_source_changed",
                        "previous": state["source"],
                        "source": command.source,
                    }
                )
                if command.source == "human":
                    state["human_takeovers"] += 1
                state["source"] = command.source
            state["control_sources"].append({"time_s": time_s, "source": command.source, "task_id": task_id})
            if command.source != "automatic_expert":
                state["stable"] = 0.0
            return np.array([command.linear, command.angular])

        def should_stop(self) -> bool:
            """Stop at a bounded physical checkpoint when the batch stop file is present."""
            return (batch / "STOP").exists()

        def finalize_episode(self, state: dict, episode: Path, report: dict) -> None:
            """Persist exploration diagnostics and explicit control provenance."""
            final = np.asarray(state["rows"])[-1]
            q = final[5:9]
            yaw = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
            report.update(
                heading_error_rad=abs(capture["wrap"](state["task"]["target"]["goal_yaw"] - yaw)),
                human_takeovers=state["human_takeovers"],
                controller_source="automatic_expert",
                automatic_only=state["human_takeovers"] == 0,
                search_policy="adaptive_hybrid",
                preexisting_full_map_used_by_expert=True,
                observation_goals_generated_online=True,
                depth_coverage=state.get("last_coverage"),
                environment_revision=manifest["environment"]["revision"],
            )
            state["memory"].save(episode / "expert_coverage.npz")
            (episode / "control_sources.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in state["control_sources"])
            )

    return HybridBatchWorker()


async def preflight_goals(worker, store: dict, batch: Path, count: int) -> dict:
    """Check all approach poses physically and require actual semantic target visibility."""
    report_path = batch / "goal_preflight.json"
    if report_path.exists() and store["read_json"](report_path).get("passed"):
        return store["read_json"](report_path)
    await worker.build_stage(count, physical=True, semantic=True)
    targets = worker.plan["targets"]
    results = []
    capture = runpy.run_path(str(batch / "runtime_snapshot/parallel_navigation_capture.py"))
    for first in range(0, len(targets), count):
        group = targets[first : first + count]
        tasks = [{"start_xy": item["goal_xy"], "start_yaw": item["goal_yaw"]} for item in group]
        robot = await worker.initialize_wave(tasks)
        positions, orientations = robot.get_world_poses()
        readings = [[] for _ in group]
        for _ in range(2):
            await capture["rep"].orchestrator.step_async(delta_time=0, rt_subframes=1, pause_timeline=False)
            for index, target in enumerate(group):
                pixels, _ = worker.read_visibility(worker.sensors[index], target["name"])
                readings[index].append(pixels)
        for index, target in enumerate(group):
            overlaps = worker.check_overlap(positions.numpy()[index], orientations.numpy()[index])
            results.append(
                {
                    "target": target["name"],
                    "pixels": readings[index],
                    "overlap_paths": overlaps,
                    "passed": min(readings[index]) >= 25 and not overlaps,
                }
            )
        worker.timeline.pause()
        worker.timeline.commit()
    result = {
        "passed": all(row["passed"] for row in results),
        "targets": results,
        "note": "Initial placements only; this preflight is excluded from navigation attempt counts",
    }
    store["write_json"](report_path, result)
    if not result["passed"]:
        raise RuntimeError(f"One or more target approach poses failed preflight: {results}")
    return result


async def record_pending(worker, store: dict, batch: Path, *, limit: int | None = None) -> dict:
    """Record pending tasks with bounded retries and per-wave stage reuse."""
    config = store["read_json"](batch / "batch_config.json")
    attempts = store["collect_attempts"](batch)
    tasks = worker.plan["tasks"]
    selected = [
        task
        for task in tasks
        if not any(item["accepted"] for item in attempts.get(task["id"], []))
        and store["attempt_budget_used"](attempts.get(task["id"], [])) < config["max_attempts"]
    ]
    if limit is not None:
        selected = selected[:limit]
    if not selected:
        return {"attempts_added": 0, "accepted_added": 0, "wall_s": 0}
    budget = store["StorageBudget"](batch, config["storage"])
    budget.check(32 * 1024**2)
    store["write_json"](batch / "status.json", {"phase": "goal_preflight"})
    await preflight_goals(worker, store, batch, config["physics_concurrency"])
    started = time.perf_counter()
    added, accepted = 0, 0
    while not worker.should_stop():
        pending = [
            task
            for task in selected
            if not any(item["accepted"] for item in attempts.get(task["id"], []))
            and store["attempt_budget_used"](attempts.get(task["id"], [])) < config["max_attempts"]
        ]
        if not pending:
            break
        wave = []
        for task in pending[: config["physics_concurrency"]]:
            number = len(attempts.get(task["id"], []))
            runtime_task = copy.deepcopy(task)
            runtime_task["id"] = f"{task['id']}_a{number:02d}"
            runtime_task["attempt"] = number
            if number:
                runtime_task["start_yaw"] = float(
                    np.random.default_rng(task["seed"] + number).uniform(-math.pi, math.pi)
                )
                runtime_task["retry_of"] = task["id"]
            wave.append(runtime_task)
            store["write_json"](
                batch / "attempt_intents" / f"{runtime_task['id']}.json",
                {
                    "task_id": task["id"],
                    "attempt_id": runtime_task["id"],
                    "task": runtime_task,
                    "started_unix_s": time.time(),
                },
            )
        budget.check(32 * 1024**2)
        store["write_json"](
            batch / "status.json",
            {
                "phase": "recording",
                "active": [task["id"] for task in wave],
                "attempts_added": added,
                "accepted_added": accepted,
            },
        )
        result = await worker.record_physics(config["physics_concurrency"], tasks=wave, keep_stage=True)
        for info in result["results"]:
            episode = Path(info["directory"])
            qa = store["validate_physical"](episode)
            commit = store["read_json"](episode / "complete.json")
            attempts.setdefault(info["task"]["task_id"], []).append({**commit, "directory": str(episode)})
            added += 1
            accepted += int(qa["accepted"])
            budget.used += store["folder_bytes"](episode)
            store["write_json"](
                batch / "attempts_index.json", [item for values in attempts.values() for item in values]
            )
        store["write_json"](
            batch / "recording_progress.json",
            {
                "attempts_added": added,
                "accepted_added": accepted,
                "wall_s": time.perf_counter() - started,
                "scope": "Physics, semantic/depth search and physical QA; excludes HQ rendering",
            },
        )
    return {"attempts_added": added, "accepted_added": accepted, "wall_s": time.perf_counter() - started}


async def render_pending(worker, store: dict, capture: dict, batch: Path, *, limit: int | None = None) -> dict:
    """Resume native 10Hz RGB-D export and commit only fully validated episodes."""
    config = store["read_json"](batch / "batch_config.json")
    if config.get("io", {}).get("mode", "sync") == "async_ssd":
        runtime = runpy.run_path(str(batch / "runtime_snapshot/navigation_async_runtime.py"))
        return await runtime["render_pending_async"](worker, store, capture, batch, limit=limit)
    manifest = store["read_json"](batch / "manifest.json")
    attempts = store["collect_attempts"](batch)
    sources = [
        Path(next(item["directory"] for item in values if item["accepted"]))
        for values in attempts.values()
        if any(item["accepted"] for item in values)
    ]
    pending = [source for source in sources if not (batch / "renders" / source.name / "complete.json").exists()]
    if limit is not None:
        pending = pending[:limit]
    if not pending:
        return {"episodes_added": 0, "frames_written": 0, "wall_s": 0}
    budget = store["StorageBudget"](batch, config["storage"])
    budget.check(64 * 1024**2)
    started = time.perf_counter()
    await worker.build_stage(1, physical=False)
    prefix = worker.prefixes[0]
    base_path = prefix + worker.config["base_path"].removeprefix("/World")
    camera_path = prefix + worker.config["camera_path"].removeprefix("/World")
    base = capture["XformPrim"](base_path, reset_xform_op_properties=True)
    with capture["Usd"].EditContext(worker.stage, worker.stage.GetSessionLayer()):
        for resolution, annotation in [((1920, 2560), "rgb"), ((480, 640), "distance_to_image_plane")]:
            sensor = capture["CameraSensor"](
                capture["RtxCamera"](camera_path, tick_rate=0, reset_xform_op_properties=False),
                resolution=resolution,
                annotators=[annotation],
            )
            product = sensor.render_product.GetPrim()
            product.ApplyAPI("OmniRtxPostDebugSettingsAPI_1")
            product.ApplyAPI("OmniRtxSettingsRtAdvancedAPI_1")
            product.GetAttribute("omni:rtx:post:aa:op").Set("none")
            product.GetAttribute("omni:rtx:rtpt:spp").Set(4)
            worker.sensors.append(sensor)
    count, frames_written = 0, 0
    for source in pending:
        if worker.should_stop():
            break
        info = store["read_json"](source / "episode.json")
        states = np.load(source / "trajectory.npz")["states"]
        interval = 120 // config["render"]["observation_hz"]
        selected = np.arange(0, len(states), interval)
        output = batch / "renders" / source.name
        output.mkdir(parents=True, exist_ok=True)
        for modality in ["rgb", "depth_mm"]:
            (output / modality).mkdir(exist_ok=True)
        signature = {
            "source_trajectory_sha256": store["hash_file"](source / "trajectory.npz"),
            "observation_hz": config["render"]["observation_hz"],
            "quality": worker.quality,
            "expected_frames": len(selected),
        }
        signature["expected_frames"] = int(signature["expected_frames"])
        if (output / "render_job.json").exists() and store["read_json"](output / "render_job.json") != signature:
            raise RuntimeError("Partial render does not match its immutable source and quality")
        store["write_json"](output / "render_job.json", signature)
        frames_path, samples_path = output / "privileged_frames.jsonl", output / "samples.jsonl"
        existing = []
        if frames_path.exists():
            for line in frames_path.read_text().splitlines():
                try:
                    existing.append(json.loads(line))
                except json.JSONDecodeError:
                    break
        samples = []
        if samples_path.exists():
            for line in samples_path.read_text().splitlines():
                try:
                    samples.append(json.loads(line))
                except json.JSONDecodeError:
                    break
        resume_index = min(len(existing), len(samples))
        while resume_index:
            last = resume_index - 1
            try:
                for modality in ["rgb", "depth_mm"]:
                    with Image.open(output / modality / f"frame_{last:06d}.png") as image:
                        image.verify()
                break
            except (OSError, ValueError):
                resume_index -= 1
        existing, samples = existing[:resume_index], samples[:resume_index]
        frames_path.write_text("".join(json.dumps(row) + "\n" for row in existing))
        samples_path.write_text("".join(json.dumps(row) + "\n" for row in samples))
        sources_log = [json.loads(line) for line in (source / "control_sources.jsonl").read_text().splitlines()]
        if resume_index < len(selected):
            row = states[selected[resume_index]]
            with capture["Usd"].EditContext(worker.stage, worker.stage.GetSessionLayer()):
                base.set_world_poses(positions=[row[2:5]], orientations=[row[5:9]])
            for _ in range(2):
                await capture["rep"].orchestrator.step_async(delta_time=0, rt_subframes=8, pause_timeline=True)
        with frames_path.open("a") as frame_stream, samples_path.open("a") as sample_stream:
            for index in range(resume_index, len(selected)):
                if worker.should_stop():
                    break
                if index % 10 == 0:
                    budget.check(8 * 1024**2)
                    store["write_json"](
                        batch / "status.json",
                        {"phase": "rendering", "episode": source.name, "frame": index, "total": len(selected)},
                    )
                row = states[selected[index]]
                with capture["Usd"].EditContext(worker.stage, worker.stage.GetSessionLayer()):
                    base.set_world_poses(positions=[row[2:5]], orientations=[row[5:9]])
                    await capture["rep"].orchestrator.step_async(delta_time=0, rt_subframes=8, pause_timeline=True)
                rgb = worker.reconstruct_rgb(capture["as_numpy"](worker.sensors[0].get_data("rgb")[0]), worker.quality)
                depth = capture["as_numpy"](worker.sensors[1].get_data("distance_to_image_plane")[0]).squeeze()
                valid = np.isfinite(depth) & (depth >= 0.2) & (depth <= 8)
                if np.asarray(rgb).mean() < 20 or valid.mean() < 0.15:
                    raise RuntimeError("Invalid RGB-D output")
                depth_mm = np.zeros(depth.shape, dtype=np.uint16)
                depth_mm[valid] = np.rint(depth[valid] * 1000).astype(np.uint16)
                name = f"frame_{index:06d}.png"
                for modality, image in [("rgb", rgb), ("depth_mm", Image.fromarray(depth_mm))]:
                    path = output / modality / name
                    previous_size = path.stat().st_size if path.exists() else 0
                    temporary = path.with_suffix(".png.tmp")
                    image.save(temporary, format="PNG")
                    temporary.replace(path)
                    budget.used += max(0, path.stat().st_size - previous_size)
                frame = {
                    "index": index,
                    "physics_step": int(row[0]),
                    "time_s": float(row[1]),
                    "position_m": row[2:5].tolist(),
                    "orientation_wxyz": row[5:9].tolist(),
                    "valid_depth_fraction": float(valid.mean()),
                }
                previous_command = states[max(0, int(row[0]) - 1), -2:].tolist()
                source_row = sources_log[min(int(row[0]) // 4, len(sources_log) - 1)]
                sample = {
                    "index": index,
                    "time_s": float(row[1]),
                    "rgb": f"rgb/{name}",
                    "depth_mm": f"depth_mm/{name}",
                    "target_category": info["task"]["target"]["name"],
                    "previous_applied_vw": previous_command,
                    "expert_action_vw": row[-2:].tolist(),
                    "action_source": source_row["source"],
                    "stop": index == len(selected) - 1,
                }
                frame_stream.write(json.dumps(frame) + "\n")
                sample_stream.write(json.dumps(sample) + "\n")
                frame_stream.flush()
                sample_stream.flush()
                frames_written += 1
        if worker.should_stop():
            break
        calibration = dict(
            worker.plan["camera_calibration"],
            observation_hz=config["render"]["observation_hz"],
            rgb_reconstruction=worker.quality,
        )
        store["write_json"](output / "calibration.json", calibration)
        store["write_json"](
            output / "episode.json",
            {
                "id": source.name,
                "task_id": info["task"]["task_id"],
                "family_id": info["task"]["family_id"],
                "split": info["task"]["split"],
                "source_physical_episode": str(source),
                "frames": len(selected),
                "observation_hz": config["render"]["observation_hz"],
                "visuals_are_replay": True,
                "environment_revision": manifest["environment"]["revision"],
                "training_eligible": manifest["training_eligible_after_qa"],
                "human_takeovers": info["human_takeovers"],
            },
        )
        store["validate_render"](output, source, selected)
        hashes = {
            str(path.relative_to(output)): store["hash_file"](path)
            for path in sorted(output.rglob("*"))
            if path.is_file() and path.name != "complete.json"
        }
        store["write_json"](
            output / "complete.json",
            {
                "committed": True,
                "frames": len(selected),
                "source_hashes": hashes,
                "training_eligible": manifest["training_eligible_after_qa"],
            },
        )
        count += 1
    return {"episodes_added": count, "frames_written": frames_written, "wall_s": time.perf_counter() - started}


async def run_batch(batch_path: str, phase: str = "all", limit: int | None = None, *,
                    worker_factory=None, record_operation=None, render_operation=None) -> dict:
    """Run one batch phase exclusively and restore serialized pre-batch scene layers."""
    import omni.kit.app
    import omni.timeline
    import omni.usd
    from omni.kit.viewport.utility import get_active_viewport
    from pxr import Sdf, Usd, UsdUtils

    batch = Path(batch_path)
    store, exploration, capture = load_components(batch)
    store["validate_sources"](batch)
    legacy = Path("/tmp/l1_navigation_capture.lock")
    if legacy.exists() and Path("/proc/locks").exists():
        legacy_stat = legacy.stat()
        for line in Path("/proc/locks").read_text().splitlines():
            parts = line.split()
            if len(parts) > 5 and parts[1] == "FLOCK" and parts[4] == str(os.getpid()):
                device = parts[5].split(":")
                if (
                    len(device) == 3
                    and int(device[2]) == legacy_stat.st_ino
                    and (int(device[0], 16), int(device[1], 16))
                    == (os.major(legacy_stat.st_dev), os.minor(legacy_stat.st_dev))
                ):
                    raise RuntimeError("A legacy navigation capture job owns this Isaac process")
    with Path(f"/tmp/l1_navigation_capture_{os.getpid()}.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another navigation capture job owns the Isaac scene") from error
        if (batch / "STOP").exists():
            raise RuntimeError("Batch stop flag is set; use the explicit resume command")
        context = omni.usd.get_context()
        if context.get_stage() is None:
            await context.new_stage_async()
        original_stage = context.get_stage()
        original_layer = original_stage.GetRootLayer()
        root_identifier = original_layer.identifier
        is_anonymous = original_layer.anonymous
        root_text = original_layer.ExportToString()
        session_text = original_stage.GetSessionLayer().ExportToString()
        viewport = get_active_viewport()
        camera = str(viewport.camera_path) if viewport is not None else None
        updates = viewport.updates_enabled if viewport is not None else False
        backup = batch / "session_snapshots" / f"{time.time_ns()}"
        backup.mkdir(parents=True)
        original_layer.Export(str(backup / "root.usda"))
        original_stage.GetSessionLayer().Export(str(backup / "session.usda"))
        store["write_json"](
            backup / "origin.json",
            {
                "root_identifier": root_identifier,
                "camera": camera,
                "relative_references_resolve_at": original_layer.realPath,
            },
        )
        del original_stage
        worker = None
        result = {"phase": phase, "limit": limit, "started_unix_s": time.time()}
        store["write_json"](batch / "status.json", {"phase": "starting", "operation": phase})
        try:
            worker = (worker_factory or create_worker)(batch, store, exploration, capture)
            if phase in ["all", "record"]:
                result["recording"] = await (record_operation or record_pending)(worker, store, batch, limit=limit)
            if phase in ["all", "render"] and not worker.should_stop():
                result["rendering"] = await (render_operation or render_pending)(worker, store, capture, batch, limit=limit)
            control = getattr(worker, "io_control_path", batch)
            final_phase = (
                "stopped"
                if worker.should_stop()
                else ("archive_pending" if result.get("rendering", {}).get("archive_pending") else "phase_complete")
            )
            result["final_phase"] = final_phase
            store["write_json"](control / "status.json", {"phase": "restoring_scene", "operation": phase})
        except BaseException:
            result["error"] = traceback.format_exc()
            store["write_json"](
                getattr(worker, "io_control_path", batch) / "status.json",
                {"phase": "error", "operation": phase, "traceback": result["error"]},
            )
            raise
        finally:
            try:
                if worker is not None:
                    worker.timeline.pause()
                    worker.timeline.commit()
                    worker.clear_sensors()
                # Stage handles may become invalid when the context closes them. Restore
                # serialized layers into a freshly opened stage, preserving relative paths.
                # Closing a Kit stage can invalidate even a retained Sdf.Layer wrapper.
                # Reacquire a live layer before applying the serialized snapshot.
                if is_anonymous:
                    restore_layer = Sdf.Layer.CreateAnonymous("navigation_restore.usda")
                else:
                    restore_layer = Sdf.Layer.FindOrOpen(root_identifier)
                restore_layer.ImportFromString(root_text)
                if is_anonymous:
                    fresh_stage = Usd.Stage.Open(restore_layer)
                    await context.attach_stage_async(fresh_stage)
                else:
                    opened, message = await context.open_stage_async(root_identifier)
                    if not opened:
                        raise RuntimeError(f"Scene restoration failed: {message}")
                restored = context.get_stage()
                restored.GetSessionLayer().ImportFromString(session_text)
                restored.SetEditTarget(restored.GetSessionLayer())
                viewport = get_active_viewport()
                if viewport is not None:
                    if camera is not None:
                        viewport.camera_path = camera
                    viewport.updates_enabled = updates
                for _ in range(5):
                    await omni.kit.app.get_app().next_update_async()
                omni.timeline.get_timeline_interface().pause()
                omni.timeline.get_timeline_interface().commit()
                omni.timeline.get_timeline_interface().set_auto_update(True)
                store["write_json"](
                    getattr(worker, "io_control_path", batch) / "scene_restore.json",
                    {
                        "root": restored.GetRootLayer().identifier,
                        "camera": camera,
                        "timeline_playing": omni.timeline.get_timeline_interface().is_playing(),
                        "composition_errors": [str(error) for error in restored.GetCompositionErrors()],
                        "root_saved_to_disk": False,
                    },
                )
                if "error" not in result:
                    store["write_json"](getattr(worker, "io_control_path", batch) / "status.json",
                                        {"phase": result["final_phase"], "operation": phase})
                    result["status"] = store["summarize_status"](batch)
            except BaseException:
                result["restore_error"] = traceback.format_exc()
                store["write_json"](
                    getattr(worker, "io_control_path", batch) / "status.json",
                    {"phase": "restore_error", "traceback": result["restore_error"]},
                )
                raise
            finally:
                result["finished_unix_s"] = time.time()
                control = getattr(worker, "io_control_path", batch)
                store["write_json"](control / "last_run.json", result)
                if control == batch:
                    store["write_json"](backup / "run_result.json", result)
                else:
                    store["write_json"](control / "run_finished.json", {"finished_unix_s": time.time()})
        return result
