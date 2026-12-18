"""Six exclusive differential-drive actions and RGB-only replay inside Isaac Sim."""

from __future__ import annotations

import asyncio
import fcntl
import json
import math
import runpy
import shutil
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image


def create_worker(batch: Path, store: dict, exploration: dict, capture: dict):
    actions = runpy.run_path(str(batch / "runtime_snapshot/discrete_navigation_actions.py"))
    Action = actions["Action"]
    discrete = store["read_json"](batch / "batch_config.json")["discrete"]
    actions["validate_action_contract"](discrete)
    manifest = store["read_json"](batch / "manifest.json")

    class DiscreteWorker(capture["ParallelPilot"]):
        def __init__(self):
            super().__init__(manifest["workspace"], str(batch))
            self.progress = batch / "worker_progress.json"

        async def build_stage(self, count, *, physical, semantic=False):
            started = time.perf_counter()
            await super().build_stage(count, physical=physical, semantic=semantic)
            for _ in range(120):
                await self.app.next_update_async()
            return time.perf_counter() - started

        def begin_wave(self, states):
            for state in states:
                state["controller"] = actions["ExclusiveController"](discrete)
                state["action_rows"] = []
                state["control_sources"] = []
                state["visited_cells"] = np.zeros_like(self.grid.safe, dtype=bool)

        def observe_search(self, state, sensor, position, q, time_s):
            x, y = self.grid.to_cell(position[:2])
            if 0 <= y < self.grid.safe.shape[0] and 0 <= x < self.grid.safe.shape[1]:
                state["visited_cells"][y, x] = True

        def scan_finished(self, state, time_s):
            return state["scan_angle"] >= math.radians(100) or time_s - state["scan_start"] >= 5.5

        def drive_path(self, state, position, yaw):
            action, reached = actions["select_path_action"](state, position, yaw, discrete)
            return actions["primitive_command"](action, discrete["linear_speed_m_s"],
                                                  discrete["angular_speed_rad_s"]), reached

        def select_command(self, state, desired, time_s):
            # Delay the terminal commit to the next exact 10 Hz observation.
            # ARRIVE therefore has a real measured pose and its own RGB frame.
            if state["outcome"] == "success" and round(time_s * 120) % 12:
                state["outcome"] = None
                desired = np.zeros(2)
            if state["outcome"] == "success":
                requested = Action.ARRIVE
            elif state["outcome"] or np.max(np.abs(desired)) < 1e-10:
                requested = Action.PAUSE
            elif abs(desired[1]) > 1e-10:
                requested = Action.TURN_LEFT if desired[1] > 0 else Action.TURN_RIGHT
            else:
                requested = Action.FORWARD if desired[0] > 0 else Action.BACKWARD
            velocity = np.asarray(state["rows"][-1][9:15]) if state["rows"] else np.zeros(6)
            # Policy decisions share the RGB clock. The original 30 Hz motor
            # ramp remains active between decisions, with no hidden 30 Hz
            # token switches between two 10 Hz training observations.
            if not state["outcome"] and round(time_s * 120) % 12 and "held_token" in state:
                token, command = state["held_token"], state["held_command"].copy()
            else:
                token, command = state["controller"].step(requested, time_s, state["command"], velocity)
                state["held_token"], state["held_command"] = token, command.copy()
            if np.max(np.abs(command)) > 1e-10:
                state["stable"] = 0.0
            state["action_rows"].append({"physics_step": round(time_s * 120), "time_s": time_s,
                "action_id": int(token), "action": token.name, "requested_action": requested.name,
                "desired_vw": command.tolist(), "controller_source": "automatic_discrete_expert"})
            state["control_sources"].append({"time_s": time_s, "source": "automatic_discrete_expert"})
            return command

        def should_stop(self):
            return (batch / "STOP").exists()

        def finalize_episode(self, state, episode, report):
            rows = np.asarray(state["rows"])
            q = rows[-1, 5:9]
            yaw = math.atan2(2 * (q[0]*q[3] + q[1]*q[2]), 1 - 2 * (q[2]**2 + q[3]**2))
            report.update(heading_error_rad=abs(actions["wrap"](state["task"]["target"]["goal_yaw"] - yaw)),
                human_takeovers=0, automatic_only=True, controller_source="automatic_discrete_expert",
                action_vocabulary=discrete["action_names"], action_contract=discrete["action_contract"],
                drive_model=discrete["drive_model"],
                lateral_actions_executed=False, record_depth=False,
                preexisting_full_map_used_by_expert=True, search_policy="discrete_bounded_scan",
                environment_revision=manifest["environment"]["revision"],
                depth_used_by_expert=False, minimum_action_seconds=discrete["minimum_action_seconds"],
                arrival_alignment="Final successful state is exactly on the 10 Hz RGB clock")
            for name, values in [("actions.jsonl", state["action_rows"]),
                                 ("control_sources.jsonl", state["control_sources"])]:
                (episode / name).write_text("".join(json.dumps(row) + "\n" for row in values))
            np.savez_compressed(episode / "expert_coverage.npz", visited_cells=state["visited_cells"],
                                meaning="Robot visited cells only; no depth-derived coverage")

    legacy_validate = store["validate_physical"]

    def validate(episode):
        result = legacy_validate(episode)
        trajectory = np.load(episode / "trajectory.npz")
        commands = trajectory["commands"]
        states = trajectory["states"]
        labels = [json.loads(s) for s in (episode / "actions.jsonl").read_text().splitlines()]
        errors = result["errors"]
        if any(a["action_id"] not in range(len(Action)) or a["action"] != Action(a["action_id"]).name for a in labels):
            errors.append("invalid_six_action_label")
        if np.any(np.abs(commands[:, 2] * commands[:, 3]) > 1e-10) or np.any(np.abs(commands[:, 4] * commands[:, 5]) > 1e-10):
            errors.append("simultaneous_turn_translation_command")
        if len(labels) != len(commands) or any(a["physics_step"] != int(c[0]) for a, c in zip(labels, commands)):
            errors.append("action_control_misalignment")
        if len(labels) and result["accepted"] and (labels[-1]["action"] != "ARRIVE" or int(states[-1, 0]) % 12):
            errors.append("missing_aligned_terminal_action")
        if result["accepted"] and any(a["action_id"] != labels[i-i%3]["action_id"] for i, a in enumerate(labels)):
            errors.append("action_changed_between_rgb_observations")
        result.update(accepted=not errors, errors=sorted(set(errors)),
            action_counts=dict(Counter(a["action"] for a in labels)),
            measured_cross_axis_fraction=float(np.mean((np.linalg.norm(states[:, 9:11], axis=1) > .005) & (np.abs(states[:, 14]) > .02))),
            mixed_command_count=int(np.sum(np.abs(commands[:, 4] * commands[:, 5]) > 1e-10)))
        result["source_hashes"]["actions.jsonl"] = store["hash_file"](episode / "actions.jsonl")
        store["write_json"](episode / "qa.json", result)
        commit = store["read_json"](episode / "complete.json")
        commit.update(accepted=result["accepted"], qa_sha256=store["hash_file"](episode / "qa.json"))
        store["write_json"](episode / "complete.json", commit)
        return result

    store["validate_physical"] = validate
    return DiscreteWorker()


async def record_pending(worker, store, batch, *, limit=None):
    """Stop after the accepted quota, using same-category reserve starts for failures."""
    base = runpy.run_path(str(batch / "runtime_snapshot/bulk_navigation_runtime.py"))
    manifest = store["read_json"](batch / "manifest.json")
    config = store["read_json"](batch / "batch_config.json")
    tasks = list(worker.plan["tasks"])
    started = time.perf_counter()
    attempted = 0
    try:
        while not worker.should_stop() and (limit is None or attempted < limit):
            attempts = store["collect_attempts"](batch)
            accepted_tasks = {key for key, group in attempts.items() if any(a["accepted"] for a in group)}
            counts = Counter(t["target"]["name"] for t in tasks if t["id"] in accepted_tasks)
            if all(counts[name] >= quota for name, quota in manifest["accepted_category_quotas"].items()):
                break
            pending = [t for t in tasks if t["id"] not in accepted_tasks
                and counts[t["target"]["name"]] < manifest["accepted_category_quotas"][t["target"]["name"]]
                and store["attempt_budget_used"](attempts.get(t["id"], [])) < config["max_attempts"]]
            if not pending:
                raise RuntimeError("Reserve starts exhausted before the accepted-category quotas were met")
            pending.sort(key=lambda t: t["candidate_role"] != "primary")
            worker.plan["tasks"] = pending[:1]
            await base["record_pending"](worker, store, batch, limit=1)
            attempted += 1
            updated = store["collect_attempts"](batch)
            accepted_ids = {key for key, group in updated.items() if any(a["accepted"] for a in group)}
            counts = Counter(t["target"]["name"] for t in tasks if t["id"] in accepted_ids)
            store["write_json"](batch / "quota_progress.json", {
                "accepted_by_category": counts, "accepted_target": manifest["accepted_episode_target"],
                "logical_tasks_attempted_this_run": attempted, "wall_s": time.perf_counter()-started})
    finally:
        worker.plan["tasks"] = tasks
    return {"logical_tasks_attempted": attempted, "wall_s": time.perf_counter()-started}


def encode_video(ffmpeg, folder, count):
    result = subprocess.run([str(ffmpeg), "-hide_banner", "-loglevel", "error", "-y",
        "-nostdin", "-filter_threads", "1", "-filter_complex_threads", "1",
        "-framerate", "10", "-i", str(folder / "rgb/frame_%05d.png"), "-frames:v", str(count),
        "-an", "-c:v", "libx264", "-profile:v", "high", "-level:v", "3.1", "-preset", "veryfast",
        "-crf", "16", "-pix_fmt", "yuv420p", "-g", "16", "-keyint_min", "16", "-sc_threshold", "0",
        "-bf", "0", "-threads", "4", "-color_range", "tv",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
        "-vf", "scale=in_range=full:out_range=tv:out_color_matrix=bt709",
        "-movflags", "+faststart", "-video_track_timescale", "10000",
        str(folder / "rgb.mp4")], capture_output=True, text=True, timeout=180)
    if result.returncode:
        raise RuntimeError(result.stderr[-4000:])
    check = subprocess.run([str(ffmpeg), "-v", "error", "-i", str(folder / "rgb.mp4"),
        "-map", "0:v:0", "-f", "framemd5", "-"], capture_output=True, text=True, check=True, timeout=180)
    decoded = sum(bool(s) and not s.startswith("#") for s in check.stdout.splitlines())
    if decoded != count:
        raise RuntimeError(f"Video/frame label mismatch: {decoded} vs {count}")


async def render_pending(worker, store, capture, batch, *, limit=None):
    """Render one RGB product, bounded asynchronous PNG writes, and atomic NFS commits."""
    from pxr import Usd

    config = store["read_json"](batch / "batch_config.json")["discrete"]
    pause_id = config["action_names"].index("PAUSE")
    manifest = store["read_json"](batch / "manifest.json")
    attempts = store["collect_attempts"](batch)
    sources = [Path(a["directory"]) for group in attempts.values() for a in group if a["accepted"]]
    sources = [p for p in sources if not (batch / "renders" / p.name / "complete.json").exists()]
    if limit is not None:
        sources = sources[:limit]
    if not sources:
        return {"episodes_added": 0, "frames_written": 0}
    ffmpeg = shutil.which("ffmpeg") or next(iter(Path("/tmp/navigation-train-tools").glob("lib/python*/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux*")), None)
    if not ffmpeg:
        raise RuntimeError("No ffmpeg encoder is available")
    await worker.build_stage(1, physical=False)
    prefix = worker.prefixes[0]
    base = capture["XformPrim"](prefix + worker.config["base_path"].removeprefix("/World"), reset_xform_op_properties=True)
    with Usd.EditContext(worker.stage, worker.stage.GetSessionLayer()):
        sensor = capture["CameraSensor"](capture["RtxCamera"](
            prefix + worker.config["camera_path"].removeprefix("/World"), tick_rate=0, reset_xform_op_properties=False),
            resolution=(1920, 2560), annotators=["rgb"])
        product = sensor.render_product.GetPrim()
        product.ApplyAPI("OmniRtxPostDebugSettingsAPI_1")
        product.ApplyAPI("OmniRtxSettingsRtAdvancedAPI_1")
        product.GetAttribute("omni:rtx:post:aa:op").Set("none")
        product.GetAttribute("omni:rtx:rtpt:spp").Set(4)
        worker.sensors.append(sensor)
    for _ in range(120):
        await worker.app.next_update_async()
    started = time.perf_counter()
    frames_written = 0
    count = 0
    archive_budget = store["StorageBudget"](batch, store["read_json"](batch / "batch_config.json")["storage"])
    spool = Path("/home/ubuntu/navigation_spool") / batch.name / "rgb"
    spool.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for source in sources:
            if worker.should_stop():
                break
            folder = spool / source.name
            (folder / "rgb").mkdir(parents=True, exist_ok=True)
            report = store["read_json"](source / "episode.json")
            trace = np.load(source / "trajectory.npz")["states"]
            selected = np.arange(0, len(trace), 12)
            if selected[-1] != len(trace)-1:
                raise RuntimeError("Accepted trajectory has no exact terminal RGB sample")
            controls = [json.loads(s) for s in (source / "actions.jsonl").read_text().splitlines()]
            steps = np.array([a["physics_step"] for a in controls])
            labels = [controls[max(0, int(np.searchsorted(steps, step, side="right"))-1)] for step in selected]
            frames = []
            if (folder / "frames.jsonl").exists():
                saved = [json.loads(s) for s in (folder / "frames.jsonl").read_text().splitlines()]
                for i, frame in enumerate(saved):
                    image = folder / f"rgb/frame_{i:05d}.png"
                    if frame["physics_step"] != int(selected[i]) or store["hash_file"](image) != frame["rgb_sha256"]:
                        raise RuntimeError("Partial replay checkpoint failed validation")
                frames = saved
            pending = []

            def write_frame(image, path):
                temporary = path.with_suffix(".part.png")
                image.save(temporary, compress_level=config["png_compress_level"])
                temporary.replace(path)
                return store["hash_file"](path)

            def flush():
                for row, future in pending:
                    row["rgb_sha256"] = future.result()
                    frames.append(row)
                pending.clear()
                temporary = folder / "frames.jsonl.tmp"
                temporary.write_text("".join(json.dumps(f) + "\n" for f in frames))
                temporary.replace(folder / "frames.jsonl")

            for i in range(len(frames), len(selected)):
                if worker.should_stop():
                    flush()
                    return {"episodes_added": count, "frames_written": frames_written, "stopped": True}
                if shutil.disk_usage(spool).free < 20*1024**3:
                    raise RuntimeError("RGB local spool has less than 20 GiB free")
                row = trace[selected[i]]
                with Usd.EditContext(worker.stage, worker.stage.GetSessionLayer()):
                    base.set_world_poses(positions=[row[2:5]], orientations=[row[5:9]])
                    await capture["rep"].orchestrator.step_async(delta_time=0, rt_subframes=8, pause_timeline=True)
                payload, _ = sensor.get_data("rgb")
                if payload is None:
                    raise RuntimeError("RGB product has no payload")
                image = worker.reconstruct_rgb(capture["as_numpy"](payload), worker.quality)
                if np.asarray(image).mean() < 20:
                    raise RuntimeError("Invalid dark RGB frame")
                action = labels[i]
                record = {"index": i, "physics_step": int(row[0]), "time_s": float(row[1]),
                    "action_id": action["action_id"], "action": action["action"],
                    "previous_action_id": labels[i-1]["action_id"] if i else pause_id,
                    "position_m": row[2:5].tolist(), "orientation_wxyz": row[5:9].tolist(),
                    "applied_command_vw": row[-2:].tolist(), "desired_command_vw": action["desired_vw"]}
                pending.append((record, pool.submit(write_frame, image, folder / f"rgb/frame_{i:05d}.png")))
                frames_written += 1
                if len(pending) >= 16 or i == len(selected)-1:
                    await asyncio.to_thread(flush)
                    worker.publish(phase="rgb_replay", episode=source.name, frame=i+1, total=len(selected),
                                   rgb_frames_written_this_run=frames_written)
            action_ids = np.array([f["action_id"] for f in frames], dtype=np.int64)
            np.savez_compressed(folder / "labels.npz", action=action_ids,
                previous_action=np.r_[pause_id, action_ids[:-1]], physics_step=selected,
                time_s=trace[selected, 1], position_m=trace[selected, 2:5],
                orientation_wxyz=trace[selected, 5:9], applied_command_vw=trace[selected, -2:])
            for name in ["trajectory.npz", "actions.jsonl", "observations.jsonl", "events.jsonl", "qa.json"]:
                shutil.copy2(source / name, folder / name)
            report.update(source_physical_episode=str(source), observation_hz=10, frames=len(frames),
                render_profile=worker.quality, modalities=["RGB"],
                learner_inputs=config["learner_inputs"], learner_label="action_id",
                production_training_data=manifest["training_eligible_after_qa"],
                render_provenance="Replay of PhysX measured states; physical execution used wheel targets only",
                action_timing="Observation at t, token issued/held from t; 30 Hz action log authoritative",
                action_duration="10 Hz token decisions, 30 Hz actuator ramps, movement held >=0.2 s except mandatory braking/terminal")
            store["write_json"](folder / "episode.json", report)
            await asyncio.to_thread(encode_video, ffmpeg, folder, len(frames))
            archive_bytes = store["folder_bytes"](folder)
            archive_budget.check(archive_bytes)
            hashes = {str(p.relative_to(folder)): store["hash_file"](p)
                      for p in sorted(folder.rglob("*")) if p.is_file() and not p.name.endswith(".tmp")}
            destination = batch / "renders" / source.name
            await asyncio.to_thread(shutil.copytree, folder, destination, dirs_exist_ok=True)
            if any(store["hash_file"](destination / name) != digest for name, digest in hashes.items()):
                raise RuntimeError("RGB archive checksum failed")
            store["write_json"](destination / "complete.json", {"committed": True, "frames": len(frames),
                "source_hashes": hashes, "source_qa_sha256": store["hash_file"](source / "qa.json"),
                "training_eligible": manifest["training_eligible_after_qa"], "video_decoded_frames": len(frames)})
            await asyncio.to_thread(shutil.rmtree, folder)
            archive_budget.used += archive_bytes
            count += 1
    worker.clear_sensors()
    return {"episodes_added": count, "frames_written": frames_written, "wall_s": time.perf_counter()-started}


async def run_batch(batch_path: str, phase="all", limit=None):
    batch = Path(batch_path)
    manifest = json.loads((batch / "manifest.json").read_text())
    if manifest.get("action_contract") != "differential_six_v1" or manifest.get("readiness") != "ready":
        raise ValueError("Runtime requires a ready differential_six_v1 batch")
    runtime = runpy.run_path(str(batch / "runtime_snapshot/bulk_navigation_runtime.py"))
    with (batch / "worker.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another Isaac instance already owns this batch") from error
        return await runtime["run_batch"](batch_path, phase=phase, limit=limit,
            worker_factory=create_worker, record_operation=record_pending, render_operation=render_pending)
