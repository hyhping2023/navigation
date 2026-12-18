"""Compare synchronous NFS and asynchronous SSD capture using real kitchen camera replay."""

from __future__ import annotations

import argparse
import asyncio
import copy
import faulthandler
import json
import runpy
import shutil
import statistics
import time
import traceback
from pathlib import Path


def parse_arguments() -> argparse.Namespace:
    """Parse explicit paths before bootstrapping the standalone renderer."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-batch", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--local-output", required=True, type=Path)
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--gpu-frametime", action="store_true", required=True)
    parser.add_argument("--canary-batch", type=Path)
    return parser.parse_args()


def validate_output(output: Path, expected: list, cases: list, quality: dict, helpers: dict) -> dict:
    """Check all metadata and PNGs plus pixel-exact reference encoding of actual sensor buffers."""
    import numpy as np
    from PIL import Image

    samples = [json.loads(line) for line in (output / "samples.jsonl").read_text().splitlines()]
    frames = [json.loads(line) for line in (output / "privileged_frames.jsonl").read_text().splitlines()]
    if len(samples) != len(expected) or len(frames) != len(expected):
        raise RuntimeError("Benchmark frame count changed")
    for index, ((frame, sample), saved_frame, saved_sample) in enumerate(zip(expected, frames, samples)):
        if saved_sample != sample or any(saved_frame.get(key) != value for key, value in frame.items()):
            raise RuntimeError("Benchmark image metadata or source pose changed")
        for modality in ("rgb", "depth_mm"):
            with Image.open(output / modality / f"frame_{index:06d}.png") as image:
                if image.size != (640, 480):
                    raise RuntimeError("Benchmark image dimensions changed")
                image.verify()
    for index, rgb, depth in cases:
        reference_rgb = np.array(helpers["reconstruct_rgb"](rgb, quality))
        valid = np.isfinite(depth) & (depth >= 0.2) & (depth <= 8)
        reference_depth = np.zeros(depth.shape, dtype=np.uint16)
        reference_depth[valid] = np.rint(depth[valid] * 1000).astype(np.uint16)
        for modality, reference in (("rgb", reference_rgb), ("depth_mm", reference_depth)):
            with Image.open(output / modality / f"frame_{index:06d}.png") as image:
                if not np.array_equal(np.array(image), reference):
                    raise RuntimeError(f"Decoded {modality} differs from its exact sensor-buffer reference")
    result = {
        "passed": True,
        "frames": len(frames),
        "png_integrity": True,
        "pose_alignment": True,
        "sample_metadata_equal": True,
        "pixel_reference_frames": len(cases),
        "pixel_reference_equal": True,
        "minimum_valid_depth_fraction": min(row["valid_depth_fraction"] for row in frames),
    }
    helpers["write_json"](output / "qa.json", result)
    return result


async def run_benchmark(args: argparse.Namespace, benchmark) -> dict:
    """Run balanced-order trials with shared camera quality and complete archive accounting."""
    if (args.output / "renders").exists() and any((args.output / "renders").iterdir()):
        raise FileExistsError("Use a fresh benchmark output directory")
    if (args.local_output / "benchmark_results.json").exists():
        raise FileExistsError("Use a fresh local benchmark directory")
    import numpy as np
    from PIL import Image

    scripts = Path(__file__).parent
    io = runpy.run_path(str(scripts / "navigation_io_utils.py"))
    writer_api = runpy.run_path(str(scripts / "navigation_async_writer.py"))
    async_api = runpy.run_path(str(scripts / "navigation_async_runtime.py"))
    archive_api = runpy.run_path(str(scripts / "archive_navigation_spool.py"))
    quality_api = runpy.run_path(str(scripts / "rgb_capture_quality.py"))
    runtime = runpy.run_path(str(args.source_batch / "runtime_snapshot/bulk_navigation_runtime.py"))
    store, exploration, capture = runtime["load_components"](args.source_batch)
    worker = runtime["create_worker"](args.source_batch, store, exploration, capture)
    globals()["_active_validation_worker"] = worker
    args.output.mkdir(parents=True, exist_ok=True)
    args.local_output.mkdir(parents=True, exist_ok=True)
    shutil.copytree(args.source_batch / "assets", args.local_output / "assets", dirs_exist_ok=True)
    worker.folder = args.local_output
    print("Building independent validation scene", flush=True)
    await worker.build_stage(1, physical=False)
    print("Validation scene loaded", flush=True)
    prefix = worker.prefixes[0]
    base = capture["XformPrim"](
        prefix + worker.config["base_path"].removeprefix("/World"), reset_xform_op_properties=True
    )
    camera_path = prefix + worker.config["camera_path"].removeprefix("/World")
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
    if benchmark is None:
        from isaacsim.benchmark.services import DEFAULT_RECORDERS, BaseIsaacBenchmark

        benchmark = BaseIsaacBenchmark(
            benchmark_name="navigation_async_io",
            backend_type="JSONFileMetrics",
            recorders=DEFAULT_RECORDERS + ["gpu_frametime"],
        )
    sources = []
    for episode in ("task_000000_a00", "task_000073_a00", "task_000149_a00"):
        path = args.source_batch / "physics/n2" / episode
        states = np.load(path / "trajectory.npz")["states"]
        info = json.loads((path / "episode.json").read_text())
        commands = [json.loads(line) for line in (path / "control_sources.jsonl").read_text().splitlines()]
        sources.append((path, states, info, commands))
    helpers = {**io, **quality_api}
    results = []
    orderings = [("sync6", "async6", "async1"), ("async1", "sync6", "async6"), ("async6", "async1", "sync6")]
    for repeat in range(args.repeats):
        for mode in orderings[repeat % len(orderings)]:
            run_id = f"r{repeat}_{mode}"
            spool = args.local_output / run_id
            options = {
                "encode_workers": 4,
                "max_inflight_frames": 32,
                "raw_buffer_bytes": 1024**3,
                "png_compress_level": 1 if mode == "async1" else 6,
                "checkpoint_frames": 16,
                "checkpoint_seconds": 2,
                "ssd_min_free_gib": 80,
            }
            writer = None
            archive_process = None
            if mode != "sync6":
                spool.mkdir()
                shutil.copytree(
                    scripts, spool / "inputs/runtime_snapshot", ignore=shutil.ignore_patterns("__pycache__")
                )
                io["write_json"](spool / "job.json", {"storage": {"min_free_gib": 20, "max_batch_gib": 200}})
                writer = writer_api["AsyncFrameWriter"](spool, options, worker.quality)
                archive_process = async_api["launch_archiver"](spool, args.output, options)
            first_row = sources[0][1][0]
            with capture["Usd"].EditContext(worker.stage, worker.stage.GetSessionLayer()):
                base.set_world_poses(positions=[first_row[2:5]], orientations=[first_row[5:9]])
            for _ in range(3):
                await capture["rep"].orchestrator.step_async(delta_time=0, rt_subframes=8, pause_timeline=True)
            benchmark.set_phase(run_id)
            started = time.perf_counter()
            finalizers, episodes = [], []
            count = 0
            try:
                for part, (source, states, info, commands) in enumerate(sources):
                    size = args.frames // 3 + (part < args.frames % 3)
                    choices = np.arange(0, len(states), 12)
                    selected = choices[np.linspace(0, len(choices) - 1, size, dtype=int)]
                    episode = f"bench_{run_id}_s{part}"
                    episodes.append(episode)
                    expected, pixel_cases = [], []
                    signature = {
                        "benchmark_only": True,
                        "source": str(source),
                        "quality": worker.quality,
                        "selected_steps": selected.tolist(),
                        "png_compress_level": options["png_compress_level"],
                    }
                    if writer:
                        await writer.prepare_episode(episode, signature)
                    else:
                        output = args.output / "renders" / episode
                        for modality in ("rgb", "depth_mm"):
                            (output / modality).mkdir(parents=True, exist_ok=True)
                        io["write_json"](output / "render_job.json", signature)
                    sync_frames, sync_samples = [], []
                    for index, step in enumerate(selected):
                        row = states[step]
                        with capture["Usd"].EditContext(worker.stage, worker.stage.GetSessionLayer()):
                            base.set_world_poses(positions=[row[2:5]], orientations=[row[5:9]])
                            await capture["rep"].orchestrator.step_async(
                                delta_time=0, rt_subframes=8, pause_timeline=True
                            )
                        rgb = capture["as_numpy"](worker.sensors[0].get_data("rgb")[0])
                        depth = capture["as_numpy"](worker.sensors[1].get_data("distance_to_image_plane")[0]).squeeze()
                        frame = {
                            "index": index,
                            "physics_step": int(row[0]),
                            "time_s": float(row[1]),
                            "position_m": row[2:5].tolist(),
                            "orientation_wxyz": row[5:9].tolist(),
                            "source_episode": source.name,
                        }
                        name = f"frame_{index:06d}.png"
                        sample = {
                            "index": index,
                            "time_s": float(row[1]),
                            "rgb": f"rgb/{name}",
                            "depth_mm": f"depth_mm/{name}",
                            "target_category": info["task"]["target"]["name"],
                            "previous_applied_vw": states[max(0, int(row[0]) - 1), -2:].tolist(),
                            "expert_action_vw": row[-2:].tolist(),
                            "action_source": commands[min(int(row[0]) // 4, len(commands) - 1)]["source"],
                            "stop": index == size - 1,
                        }
                        expected.append((copy.deepcopy(frame), copy.deepcopy(sample)))
                        if index in {0, size // 2, size - 1}:
                            pixel_cases.append((index, rgb.copy(), depth.copy()))
                        if writer:
                            await writer.submit(episode, rgb, depth, frame, sample)
                        else:
                            image = quality_api["reconstruct_rgb"](rgb, worker.quality)
                            valid = np.isfinite(depth) & (depth >= 0.2) & (depth <= 8)
                            encoded = np.zeros(depth.shape, dtype=np.uint16)
                            encoded[valid] = np.rint(depth[valid] * 1000).astype(np.uint16)
                            frame["valid_depth_fraction"] = float(valid.mean())
                            for modality, value in (("rgb", image), ("depth_mm", Image.fromarray(encoded))):
                                path = output / modality / name
                                temporary = path.with_suffix(".png.tmp")
                                value.save(temporary, format="PNG", compress_level=6)
                                temporary.replace(path)
                            sync_frames.append(frame)
                            sync_samples.append(sample)
                            # Match the original per-frame flushes on both metadata streams.
                            for path, value in (
                                (output / "privileged_frames.jsonl", frame),
                                (output / "samples.jsonl", sample),
                            ):
                                with path.open("a") as stream:
                                    stream.write(json.dumps(value) + "\n")
                                    stream.flush()
                        count += 1
                        if count % 10 == 0:
                            io["write_json"](
                                args.local_output / "benchmark_progress.json",
                                {"run": run_id, "frame": count, "total": args.frames},
                            )
                    metadata = {"frames": size, "training_eligible": False, "benchmark_only": True}
                    validate = lambda output, plan=expected, cases=pixel_cases: validate_output(
                        output, plan, cases, worker.quality, helpers
                    )
                    if writer:
                        finalizers.append(
                            asyncio.create_task(
                                writer.finalize_episode(episode, worker.plan["camera_calibration"], metadata, validate)
                            )
                        )
                    else:
                        io["write_json"](output / "calibration.json", worker.plan["camera_calibration"])
                        io["write_json"](output / "episode.json", metadata)
                        validate(output)
                        hashes = {
                            str(path.relative_to(output)): io["hash_file"](path)
                            for path in output.rglob("*")
                            if path.is_file()
                        }
                        io["write_json"](
                            output / "complete.json",
                            {"committed": True, "frames": size, "training_eligible": False, "source_hashes": hashes},
                        )
                if writer:
                    await asyncio.gather(*finalizers)
                    await writer.flush()
                    while not all((spool / "receipts" / f"{episode}.json").exists() for episode in episodes):
                        if archive_process.poll() is not None:
                            raise RuntimeError((spool / "archive.log").read_text())
                        await asyncio.sleep(0.1)
                wall = time.perf_counter() - started
                benchmark.store_measurements()
                for episode in episodes:
                    archive_api["verify_commit"](args.output / "renders" / episode)
                report = {
                    "mode": mode,
                    "repeat": repeat,
                    "frames": count,
                    "wall_s_including_qa_and_archive": wall,
                    "rgbd_pairs_per_s": count / wall,
                    "quality": worker.quality,
                    "all_qa_passed": True,
                    "pixel_reference_frames": 9,
                    "training_eligible": False,
                    "writer": writer.status() if writer else None,
                }
                results.append(report)
                io["write_json"](args.local_output / "benchmark_results.json", {"runs": results})
                io["write_json"](args.output / "benchmark_results.json", {"runs": results})
                print(
                    "Trial completed",
                    json.dumps({k: v for k, v in report.items() if k not in {"writer", "quality"}}),
                    flush=True,
                )
            finally:
                if finalizers:
                    await asyncio.gather(*finalizers, return_exceptions=True)
                if writer:
                    await writer.close()
                if archive_process:
                    io["write_json"](spool / "run_finished.json", {})
                    await asyncio.to_thread(archive_process.wait, 20)
    worker.clear_sensors()
    globals().pop("_active_validation_worker", None)
    medians = {
        mode: statistics.median(row["rgbd_pairs_per_s"] for row in results if row["mode"] == mode)
        for mode in ("sync6", "async6", "async1")
    }
    summary = {
        "runs": results,
        "median_rgbd_pairs_per_s": medians,
        "speedup_async6": medians["async6"] / medians["sync6"],
        "speedup_async1": medians["async1"] / medians["sync6"],
        "scope": "Real RTX pose replay, readback, reconstruction, PNG encoding, metadata, complete QA and verified NFS publication; same 3 physical traces and 100 sampled frames per trial. Independent production renderer may concurrently use the same GPU.",
        "different_renders_can_have_stochastic_pixel_variation": True,
        "same_buffer_pixel_reference_checks": args.repeats * 3 * 9,
        "training_eligible": False,
    }
    io["write_json"](args.output / "benchmark_results.json", summary)
    io["write_json"](args.local_output / "benchmark_results.json", summary)
    benchmark.stop()
    benchmark = None
    if args.canary_batch is not None:
        summary["canary"] = await run_canary(args.canary_batch, io)
        io["write_json"](args.output / "benchmark_results.json", summary)
        io["write_json"](args.local_output / "benchmark_results.json", summary)
    return summary


async def run_canary(batch: Path, io: dict) -> dict:
    """Test full production runtime STOP, resume, pixel hashes and scene restoration."""
    runtime = runpy.run_path(str(batch / "runtime_snapshot/bulk_navigation_runtime.py"))
    store = runtime["load_components"](batch)[0]
    task = asyncio.create_task(runtime["run_batch"](str(batch), phase="render"))
    while not task.done():
        spool = io["lookup_spool"](batch)
        if spool is not None and (spool / "io_status.json").exists():
            progress = io["read_json"](spool / "io_status.json")
            if progress["locally_durable_frames"] >= 3:
                (spool / "STOP").touch()
                break
        await asyncio.sleep(0.1)
    first = await task
    spool = io["lookup_spool"](batch)
    if spool is None or first["status"]["phase"] != "stopped":
        raise RuntimeError("Real renderer did not honor the controlled STOP")
    saved = {
        str(path.relative_to(spool / "episodes")): {
            "sha256": io["hash_file"](path),
            "mtime_ns": path.stat().st_mtime_ns,
        }
        for path in (spool / "episodes").glob("*/rgb/*.png")
    }
    if len(saved) < 3:
        raise RuntimeError("Insufficient durable prefix for resume validation")
    await asyncio.sleep(1.5)
    (spool / "STOP").unlink(missing_ok=True)
    (batch / "STOP").unlink(missing_ok=True)
    second = await runtime["run_batch"](str(batch), phase="render")
    if second["status"]["phase"] != "phase_complete":
        raise RuntimeError("Real renderer did not complete resumed archive")
    for name, proof in saved.items():
        if io["hash_file"](batch / "renders" / name) != proof["sha256"]:
            raise RuntimeError("A retained frame changed on real STOP/resume")
    restore = io["read_json"](spool / "scene_restore.json")
    if restore["composition_errors"] or restore["timeline_playing"]:
        raise RuntimeError("Real scene restoration failed")
    third = await runtime["run_batch"](str(batch), phase="render")
    if third["rendering"]["frames_written"] != 0:
        raise RuntimeError("Completed real replay generated duplicate frames")
    result = {
        "passed": True,
        "prefix_frames_preserved": len(saved),
        "stop_frames": first["rendering"]["frames_written"],
        "resumed_new_frames": second["rendering"]["frames_written"],
        "repeat_new_frames": 0,
        "source_attempts": len(store["collect_attempts"](batch)),
        "scene_restore": restore,
        "training_eligible": False,
    }
    io["write_json"](batch / "stop_resume_proof.json", result)
    return result


def main() -> None:
    """Run a dedicated headless Kit process and propagate asynchronous test failures."""
    args = parse_arguments()
    faulthandler.enable()
    faulthandler.dump_traceback_later(90, repeat=True)
    if args.frames < 100 or args.repeats < 1:
        raise ValueError("Use at least 100 frames and one repetition")
    from isaacsim import SimulationApp

    app = SimulationApp(
        {
            "headless": True,
            "width": 640,
            "height": 480,
            "renderer": "RayTracedLighting",
            "limit_cpu_threads": 8,
            "multi_gpu": False,
            "disable_viewport_updates": True,
        }
    )
    try:
        import carb
        from isaacsim.core.experimental.utils.app import enable_extension

        enable_extension("isaacsim.benchmark.services")

        args.local_output.mkdir(parents=True, exist_ok=True)
        carb.settings.get_settings().set(
            "/exts/isaacsim.benchmark.services/metrics/metrics_output_folder", str(args.local_output)
        )
        task = asyncio.ensure_future(run_benchmark(args, None))
        while not task.done():
            app.update()
        task.result()
    except BaseException:
        args.local_output.mkdir(parents=True, exist_ok=True)
        (args.local_output / "validation_error.txt").write_text(traceback.format_exc())
        traceback.print_exc()
        raise
    finally:
        faulthandler.cancel_dump_traceback_later()
        app.close()


if __name__ == "__main__":
    main()
