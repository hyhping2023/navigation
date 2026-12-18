"""Connect Isaac RGB-D replay to a bounded SSD writer and an isolated NFS archiver."""

from __future__ import annotations

import asyncio
import fcntl
import json
import os
import runpy
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

IO = runpy.run_path(str(Path(__file__).with_name("navigation_io_utils.py")))
WRITER = runpy.run_path(str(Path(__file__).with_name("navigation_async_writer.py")))


def prepare_spool(batch: Path, options: dict, sources: list[Path], store: dict) -> tuple[Path, list[Path]]:
    """Cache immutable replay inputs and register local-only controls before rendering."""
    digest = IO["hash_file"](batch / "manifest.json")
    root = Path(options.get("spool_root", str(IO["default_spool_root"]()))).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    # Linux NFS filesystems use these mount types; reject a misleading shared-data symlink.
    mounts = []
    for line in Path("/proc/mounts").read_text().splitlines():
        fields = line.split()
        mounts.append((Path(fields[1].replace("\\040", " ")), fields[2]))
    matches = [(mount, kind) for mount, kind in mounts if root.resolve().is_relative_to(mount)]
    if matches and max(matches, key=lambda row: len(str(row[0])))[1] in {"nfs", "nfs4", "cifs"}:
        raise ValueError("The navigation spool must be on local storage")
    spool = root / f"{IO['check_name'](batch.name)}.{digest[:12]}"
    spool.mkdir(exist_ok=True)
    local = spool / "inputs"
    local.mkdir(exist_ok=True)
    input_bytes = sum(
        path.stat().st_size
        for name in ("assets", "runtime_snapshot")
        for path in (batch / name).rglob("*")
        if path.is_file()
    )
    input_bytes += sum(
        (source / name).stat().st_size
        for source in sources
        for name in ("trajectory.npz", "episode.json", "control_sources.jsonl", "qa.json")
    )
    if input_bytes >= options.get("ssd_low_gib", 96) * 1024**3:
        raise RuntimeError("Replay inputs alone exceed the SSD low-water budget")
    if shutil.disk_usage(root).free < options.get("ssd_min_free_gib", 80) * 1024**3 + input_bytes:
        raise RuntimeError("Insufficient SSD space to cache replay inputs and retain the reserve")
    for name in ("assets", "runtime_snapshot"):
        shutil.copytree(batch / name, local / name, dirs_exist_ok=True)
    for name in ("manifest.json", "tasks.json", "batch_config.json"):
        shutil.copy2(batch / name, local / name)
    if IO["hash_file"](local / "manifest.json") != digest:
        raise RuntimeError("Source manifest changed while preparing the local replay cache")
    for name, artifact_digest in store["read_json"](batch / "manifest.json").get("source_hashes", {}).items():
        target = IO["safe_child"](local, name)
        if not target.is_file() or IO["hash_file"](target) != artifact_digest:
            raise RuntimeError(f"Cached immutable input checksum failed: {name}")
    copied = []
    for source in sources:
        target = local / "physics" / source.parent.name / source.name
        target.mkdir(parents=True, exist_ok=True)
        source_hashes = store["read_json"](source / "qa.json")["source_hashes"]
        for name in ("trajectory.npz", "episode.json", "control_sources.jsonl", "qa.json"):
            original = source / name
            if not (target / name).exists() or IO["hash_file"](target / name) != IO["hash_file"](original):
                shutil.copy2(original, target / name)
            if IO["hash_file"](target / name) != IO["hash_file"](original):
                raise RuntimeError("Replay input copy failed its checksum")
            if name in source_hashes and IO["hash_file"](target / name) != source_hashes[name]:
                raise RuntimeError("Cached physical input does not match its QA commit")
        copied.append(target)
    IO["write_json"](
        spool / "job.json",
        {
            "batch": str(batch),
            "manifest_sha256": digest,
            "producer_pid": os.getpid(),
            "options": options,
            "storage": store["read_json"](batch / "batch_config.json")["storage"],
        },
    )
    for name in ("producer_done.json", "run_finished.json", "ARCHIVE_STOP"):
        (spool / name).unlink(missing_ok=True)
    IO["register_spool"](batch, spool)
    IO["write_json"](batch / "io_registry.json", {"spool": str(spool), "manifest_sha256": digest})
    baseline = store["summarize_status"](batch, prefer_local=False)
    baseline["base_rendered_ids"] = [path.parent.name for path in (batch / "renders").glob("*/complete.json")]
    IO["write_json"](spool / "base_summary.json", baseline)
    return spool, copied


def launch_archiver(spool: Path, batch: Path, options: dict) -> subprocess.Popen:
    """Launch a stdlib-only archive process without forking the embedded Kit runtime."""
    script = spool / "inputs/runtime_snapshot/archive_navigation_spool.py"
    command = [
        options.get("archive_python", "/usr/bin/python3"),
        str(script),
        "--spool",
        str(spool),
        "--batch",
        str(batch),
        "--watch",
    ]
    if options.get("keep_local", False):
        command.append("--keep-local")
    environment = os.environ.copy()
    for name in ("PYTHONHOME", "PYTHONPATH", "LD_LIBRARY_PATH", "LD_PRELOAD"):
        environment.pop(name, None)
    with (spool / "archive.log").open("a") as log:
        return subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=environment,
            start_new_session=True,
        )


async def render_pending_async(worker, store: dict, capture: dict, batch: Path, *, limit: int | None = None) -> dict:
    """Overlap replay rendering with local frame persistence and verified NFS archival."""
    options = store["read_json"](batch / "batch_config.json")["io"]
    root = Path(options.get("spool_root", str(IO["default_spool_root"]()))).expanduser()
    spool = root / f"{IO['check_name'](batch.name)}.{IO['hash_file'](batch / 'manifest.json')[:12]}"
    spool.mkdir(parents=True, exist_ok=True)
    with (spool / ".producer.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another renderer owns this SSD spool") from error
        return await _render_pending_owned(worker, store, capture, batch, limit=limit)


async def _render_pending_owned(worker, store: dict, capture: dict, batch: Path, *, limit: int | None = None) -> dict:
    """Execute one replay operation under its exclusive SSD producer lease."""
    started = time.perf_counter()
    config = store["read_json"](batch / "batch_config.json")
    options = config["io"]
    manifest = store["read_json"](batch / "manifest.json")
    attempts = store["collect_attempts"](batch)
    sources = [
        Path(next(item["directory"] for item in values if item["accepted"]))
        for values in attempts.values()
        if any(item["accepted"] for item in values)
    ]
    sources = [source for source in sources if not (batch / "renders" / source.name / "complete.json").exists()]
    if limit is not None:
        sources = sources[:limit]
    if not sources:
        return {"episodes_added": 0, "frames_written": 0, "wall_s": 0}
    spool, local_sources = await asyncio.to_thread(prepare_spool, batch, options, sources, store)
    worker.io_control_path = spool
    worker.should_stop = lambda: (spool / "STOP").exists()
    worker.folder = spool / "inputs"
    worker.progress = spool / "worker_progress.json"
    IO["write_json"](spool / "status.json", {"phase": "rendering", "io_mode": "async_ssd"})
    writer = WRITER["AsyncFrameWriter"](spool, options, worker.quality)
    finalizers = []
    requested = []
    frame_count = 0
    stage_timings = {"render_s": 0.0, "readback_s": 0.0, "backpressure_s": 0.0}
    try:
        archiver = launch_archiver(spool, batch, options)
        worker.archive_process = archiver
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
        high, low = options.get("ssd_high_gib", 128) * 1024**3, options.get("ssd_low_gib", 96) * 1024**3
        last_space_check = 0.0
        for source, original in zip(local_sources, sources):
            if worker.should_stop():
                break
            requested.append(source.name)
            if (spool / "episodes" / source.name / "local_complete.json").exists() or (
                spool / "receipts" / f"{source.name}.json"
            ).exists():
                continue
            info = store["read_json"](source / "episode.json")
            states = np.load(source / "trajectory.npz")["states"]
            selected = np.arange(0, len(states), 120 // config["render"]["observation_hz"])
            signature = {
                "source_trajectory_sha256": IO["hash_file"](source / "trajectory.npz"),
                "observation_hz": config["render"]["observation_hz"],
                "quality": worker.quality,
                "expected_frames": int(len(selected)),
                "png_compress_level": writer.compression,
                "io_schema_version": 1,
            }
            known = await writer.prepare_episode(source.name, signature)
            commands = [json.loads(line) for line in (source / "control_sources.jsonl").read_text().splitlines()]
            missing = [index for index in range(len(selected)) if index not in known]
            if missing:
                row = states[selected[missing[0]]]
                with capture["Usd"].EditContext(worker.stage, worker.stage.GetSessionLayer()):
                    base.set_world_poses(positions=[row[2:5]], orientations=[row[5:9]])
                for _ in range(2):
                    await capture["rep"].orchestrator.step_async(delta_time=0, rt_subframes=8, pause_timeline=True)
            for index in missing:
                if worker.should_stop():
                    break
                if time.monotonic() - last_space_check >= 2:
                    last_space_check = time.monotonic()
                    if (spool / "archive_status.json").exists() and IO["read_json"](spool / "archive_status.json").get(
                        "state"
                    ) == "failed":
                        raise RuntimeError("Archive integrity verification failed; retained the local SSD data")
                    used = await asyncio.to_thread(IO["folder_bytes"], spool)
                    if used >= high:
                        wait_started = time.perf_counter()
                        while used > low and not worker.should_stop():
                            IO["write_json"](spool / "status.json", {"phase": "ssd_backpressure", "ssd_bytes": used})
                            await asyncio.sleep(0.25)
                            used = await asyncio.to_thread(IO["folder_bytes"], spool)
                        stage_timings["backpressure_s"] += time.perf_counter() - wait_started
                    if worker.should_stop():
                        break
                for task in finalizers:
                    if task.done():
                        task.result()
                row = states[selected[index]]
                begin = time.perf_counter()
                with capture["Usd"].EditContext(worker.stage, worker.stage.GetSessionLayer()):
                    base.set_world_poses(positions=[row[2:5]], orientations=[row[5:9]])
                    await capture["rep"].orchestrator.step_async(delta_time=0, rt_subframes=8, pause_timeline=True)
                stage_timings["render_s"] += time.perf_counter() - begin
                begin = time.perf_counter()
                rgb = capture["as_numpy"](worker.sensors[0].get_data("rgb")[0])
                depth = capture["as_numpy"](worker.sensors[1].get_data("distance_to_image_plane")[0]).squeeze()
                stage_timings["readback_s"] += time.perf_counter() - begin
                frame = {
                    "index": index,
                    "physics_step": int(row[0]),
                    "time_s": float(row[1]),
                    "position_m": row[2:5].tolist(),
                    "orientation_wxyz": row[5:9].tolist(),
                }
                name = f"frame_{index:06d}.png"
                provenance = commands[min(int(row[0]) // 4, len(commands) - 1)]
                sample = {
                    "index": index,
                    "time_s": float(row[1]),
                    "rgb": f"rgb/{name}",
                    "depth_mm": f"depth_mm/{name}",
                    "target_category": info["task"]["target"]["name"],
                    "previous_applied_vw": states[max(0, int(row[0]) - 1), -2:].tolist(),
                    "expert_action_vw": row[-2:].tolist(),
                    "action_source": provenance["source"],
                    "stop": index == len(selected) - 1,
                }
                await writer.submit(source.name, rgb, depth, frame, sample)
                frame_count += 1
                if index % 10 == 0:
                    state = {
                        "phase": "rendering",
                        "episode": source.name,
                        "frame": index,
                        "total": len(selected),
                        "io_mode": "async_ssd",
                    }
                    IO["write_json"](spool / "status.json", state)
                    IO["write_json"](spool / "io_status.json", writer.status())
            if worker.should_stop():
                break
            calibration = dict(
                worker.plan["camera_calibration"],
                observation_hz=config["render"]["observation_hz"],
                rgb_reconstruction=worker.quality,
            )
            metadata = {
                "id": source.name,
                "task_id": info["task"]["task_id"],
                "family_id": info["task"]["family_id"],
                "split": info["task"]["split"],
                "source_physical_episode": str(original),
                "frames": int(len(selected)),
                "observation_hz": config["render"]["observation_hz"],
                "visuals_are_replay": True,
                "environment_revision": manifest["environment"]["revision"],
                "training_eligible": manifest["training_eligible_after_qa"],
                "human_takeovers": info["human_takeovers"],
            }
            validate = lambda output, trace=source, steps=selected.copy(): store["validate_render"](
                output, trace, steps
            )
            finalizers.append(
                asyncio.create_task(writer.finalize_episode(source.name, calibration, metadata, validate))
            )
        await asyncio.gather(*finalizers)
        await writer.flush()
        IO["write_json"](spool / "producer_done.json", {"episodes": requested, "stopped": worker.should_stop()})
        if not worker.should_stop():
            wait_started = time.monotonic()
            while not all((spool / "receipts" / f"{name}.json").exists() for name in requested):
                if worker.should_stop() or time.monotonic() - wait_started > options.get("archive_wait_seconds", 600):
                    break
                if archiver.poll() is not None and archiver.returncode != 0:
                    raise RuntimeError(f"Archive process exited; inspect {spool / 'archive.log'}")
                if archiver.poll() is not None:
                    archiver = launch_archiver(spool, batch, options)
                IO["write_json"](spool / "status.json", {"phase": "archiving", "requested_episodes": len(requested)})
                await asyncio.sleep(0.25)
        archived = sum((spool / "receipts" / f"{name}.json").exists() for name in requested)
        result = {
            "episodes_added": archived,
            "frames_written": frame_count,
            "wall_s": time.perf_counter() - started,
            "archive_pending": archived != len(requested),
            "spool": str(spool),
            "writer": writer.status(),
            "stage_timings": stage_timings,
        }
        IO["write_json"](spool / "io_result.json", result)
        return result
    except BaseException:
        (spool / "ARCHIVE_STOP").touch()
        raise
    finally:
        if finalizers:
            await asyncio.gather(*finalizers, return_exceptions=True)
        try:
            await writer.close()
        finally:
            IO["write_json"](spool / "io_status.json", writer.status())
