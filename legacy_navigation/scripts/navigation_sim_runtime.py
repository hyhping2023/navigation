"""Execute frozen test cases inside Isaac Sim using live RGB-D and wheel actuation."""

from __future__ import annotations

import asyncio
import fcntl
import hashlib
import json
import math
import os
import runpy
import shutil
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from scripts.navigation_policy_ipc import PolicyClient
from training.sim_evaluation import (
    classify_stop, compare_trajectories, export_csv, initial_state_errors, read_json,
    sha256, summarize, wrap, write_json, yaw,
)


def measured_state(robot, step: int, command: np.ndarray) -> np.ndarray:
    position, orientation = robot.get_world_poses()
    linear, angular = robot.get_velocities()
    return np.asarray([step, step / 120, *position.numpy()[0], *orientation.numpy()[0],
                       *linear.numpy()[0], *angular.numpy()[0], *robot.get_dof_positions().numpy()[0],
                       *robot.get_dof_velocities().numpy()[0], *command], dtype=np.float64)


def save_observation(folder: Path, index: int, rgb: np.ndarray, depth: np.ndarray) -> None:
    for name, data in (("rgb", rgb), ("depth_mm", depth)):
        target = folder / name / f"frame_{index:06d}.png"
        temporary = target.with_suffix(".png.tmp")
        Image.fromarray(data).save(temporary, format="PNG", compress_level=1)
        temporary.replace(target)


async def configure_sensors(worker, capture: dict, manifest: dict) -> None:
    import carb

    settings = carb.settings.get_settings()
    settings.set("/rtx/rendermode", "RealTimePathTracing")
    settings.set("/rtx/post/tonemap/op", 4)
    settings.set("/rtx/post/tonemap/filmIso", 200)
    settings.set("/rtx/rtpt/maxBounces", 3)
    # The dataset's sensor products use no post-AA. Disable global DLSS as well:
    # the headless low-resolution semantic product otherwise enters the DLSS path.
    settings.set("/rtx/post/aa/op", 0)
    await worker.build_stage(1, physical=True, semantic=False)
    camera_path = worker.prefixes[0] + worker.config["camera_path"].removeprefix("/World")
    with capture["Usd"].EditContext(worker.stage, worker.stage.GetSessionLayer()):
        for resolution, annotator in (((1920, 2560), "rgb"), ((480, 640), "distance_to_image_plane"),
                                      ((240, 320), "semantic_segmentation")):
            options = {"annotator_init_params": {annotator: {"colorize": False}}} if annotator == "semantic_segmentation" else {}
            sensor = capture["CameraSensor"](
                capture["RtxCamera"](camera_path, tick_rate=0, reset_xform_op_properties=False),
                resolution=resolution, annotators=[annotator], **options,
            )
            product = sensor.render_product.GetPrim()
            product.ApplyAPI("OmniRtxPostDebugSettingsAPI_1")
            product.ApplyAPI("OmniRtxSettingsRtAdvancedAPI_1")
            product.GetAttribute("omni:rtx:post:aa:op").Set("none")
            product.GetAttribute("omni:rtx:rtpt:spp").Set(4)
            worker.sensors.append(sensor)
    for _ in range(120):
        await worker.app.next_update_async()
    for _ in range(2):
        await capture["rep"].orchestrator.step_async(delta_time=0, rt_subframes=8, pause_timeline=True)


async def run_case(worker, capture: dict, client: PolicyClient, evaluation: Path, case: dict,
                   manifest: dict, executor: ThreadPoolExecutor) -> dict:
    import omni.physx

    protocol = manifest["protocol"]
    folder = evaluation / "episodes" / case["id"]
    if folder.exists():
        archived = evaluation / "interrupted" / f"{case['id']}_{time.time_ns()}"
        archived.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(folder), str(archived))
    for modality in ("rgb", "depth_mm"):
        (folder / modality).mkdir(parents=True, exist_ok=False)
    write_json(folder / "initialization.json", {"task": case["task"], "expected_physical_state": case["initial_state"]})
    started = time.perf_counter()
    robot = await worker.initialize_wave([case["task"]])
    indices = robot.get_dof_indices(["LeftWheelJoint", "RightWheelJoint"])
    expected = np.asarray(case["initial_state"], dtype=np.float64)
    robot.set_world_poses(positions=[expected[2:5]], orientations=[expected[5:9]])
    robot.set_dof_positions([expected[15:17]])
    robot.set_dof_velocities([expected[17:19]])
    robot.set_velocities(linear_velocities=[expected[9:12]], angular_velocities=[expected[12:15]])
    command = expected[19:21].copy()
    robot.set_dof_velocity_targets(np.zeros((1, 2)), dof_indices=indices)
    initial = measured_state(robot, 0, command)
    agreement = initial_state_errors(initial, expected)
    if not agreement["passed"]:
        write_json(folder / "initialization_error.json", agreement)
        raise RuntimeError(f"Cannot reproduce test initial state: {case['id']}: {agreement}")
    client.reset(manifest["categories"].index(case["task"]["target"]["name"]))
    contacts = {}
    overlaps = set()
    current_time = 0.0

    def on_contacts(headers, data):
        for header in headers:
            pair = tuple(str(capture["PhysicsSchemaTools"].intToSdfPath(actor)) for actor in (header.actor0, header.actor1))
            if any(path.startswith(worker.prefixes[0] + "/L1Air/") for path in pair) and any(
                "/Kitchen/" in path and "Kitchen_Ground" not in path for path in pair
            ):
                contacts.setdefault(pair, current_time)

    subscription = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(on_contacts)
    rows, commands, observations, futures = [], [], [], []
    desired = np.zeros(2)
    stop_time = None
    target_visible = False
    unstable = False
    interrupted = False
    frame_index = 0
    try:
        with (folder / "observations.jsonl").open("w") as stream:
            for step in range(int(protocol["max_episode_seconds"] * 120) + 1):
                current_time = step / 120
                if step % 120 == 0 and (evaluation / "STOP").exists():
                    interrupted = True
                    break
                state = measured_state(robot, step, command)
                if not np.isfinite(state).all() or abs(state[4]) > 0.05:
                    unstable = True
                    if not np.isfinite(state).all():
                        break
                if step % 12 == 0:
                    before = capture["SimulationManager"].get_simulation_time()
                    with capture["Usd"].EditContext(worker.stage, worker.stage.GetSessionLayer()):
                        await capture["rep"].orchestrator.step_async(delta_time=0, rt_subframes=8, pause_timeline=False)
                    if abs(capture["SimulationManager"].get_simulation_time() - before) > 1e-6:
                        raise RuntimeError("RGB-D render advanced physics; rejecting the rollout")
                    rgb_payload = worker.sensors[0].get_data("rgb")[0]
                    depth_payload = worker.sensors[1].get_data("distance_to_image_plane")[0]
                    if rgb_payload is None or depth_payload is None:
                        raise RuntimeError("Missing live RGB-D observations")
                    rgb = np.asarray(worker.reconstruct_rgb(capture["as_numpy"](rgb_payload), worker.quality)).copy()
                    depth = capture["as_numpy"](depth_payload).squeeze()
                    valid = np.isfinite(depth) & (depth >= 0.2) & (depth <= 8.0)
                    if rgb.shape != (480, 640, 3) or depth.shape != (480, 640) or rgb.mean() < 20 or valid.mean() < 0.15:
                        raise RuntimeError("Invalid live RGB-D capture")
                    depth_mm = np.zeros((480, 640), dtype=np.uint16)
                    depth_mm[valid] = np.rint(depth[valid] * 1000).astype(np.uint16)
                    pixels, _ = worker.read_visibility(worker.sensors[2], case["task"]["target"]["name"])
                    target_visible = pixels >= protocol["target_min_pixels_320"]
                    prediction = client.step(rgb, depth_mm, command)
                    desired = np.asarray(prediction["action"], dtype=np.float64)
                    if stop_time is None and prediction["stop_probability"] >= protocol["stop_threshold"]:
                        stop_time = current_time
                    if stop_time is not None or current_time < protocol["startup_hold_seconds"]:
                        desired[:] = 0
                    observation = {
                        "index": frame_index, "physics_step": step, "time_s": current_time,
                        "rgb": f"rgb/frame_{frame_index:06d}.png", "depth_mm": f"depth_mm/frame_{frame_index:06d}.png",
                        "previous_applied_vw": command.tolist(), "policy_action_vw": prediction["action"],
                        "desired_vw": desired.tolist(), "stop_probability": prediction["stop_probability"],
                        "stop_latched": stop_time is not None, "target_pixels_oracle_320": pixels,
                        "valid_depth_fraction": float(valid.mean()),
                    }
                    observations.append(observation)
                    stream.write(json.dumps(observation, allow_nan=False) + "\n")
                    stream.flush()
                    futures.append(executor.submit(save_observation, folder, frame_index, rgb, depth_mm))
                    if len(futures) >= 24:
                        await asyncio.to_thread(futures.pop(0).result)
                    frame_index += 1
                    if frame_index % 10 == 0 or frame_index == 1:
                        write_json(evaluation / "status.json", {"phase": "rollout", "case": case["id"],
                                   "simulation_time_s": current_time, "frames": frame_index,
                                   "wall_seconds": time.perf_counter() - started})
                if step % 4 == 0:
                    overlaps.update(worker.check_overlap(state[2:5], state[5:9]))
                    delta = np.asarray(protocol["max_command_delta_per_control"])
                    command += np.clip(desired - command, -delta, delta)
                    commands.append([step, current_time, *desired, *command])
                state[-2:] = command
                rows.append(state)
                v, w = command
                wheels = [[(v - w * worker.config["wheel_track_m"] / 2) / worker.config["wheel_radius_m"],
                           (v + w * worker.config["wheel_track_m"] / 2) / worker.config["wheel_radius_m"]]]
                robot.set_dof_velocity_targets(wheels, dof_indices=indices)
                if contacts or overlaps or unstable:
                    break
                if stop_time is not None and current_time - stop_time >= protocol["stop_settle_seconds"] - 1e-9:
                    break
                if step < int(protocol["max_episode_seconds"] * 120):
                    capture["SimulationManager"].step(update_fabric=True)
    finally:
        robot.set_dof_velocity_targets(np.zeros((1, 2)), dof_indices=indices)
        worker.timeline.pause()
        worker.timeline.commit()
        subscription = None
        for future in futures:
            await asyncio.to_thread(future.result)
    if interrupted:
        write_json(folder / "interrupted.json", {"simulation_time_s": current_time})
        raise InterruptedError("Evaluation STOP requested; uncommitted case retained for resume")
    if not rows:
        raise RuntimeError("No finite measured physical states")
    states = np.asarray(rows)
    reference = np.load(evaluation / case["reference"] / "trajectory.npz", allow_pickle=False)["states"]
    comparison, aligned = compare_trajectories(states, reference)
    position_error = float(np.linalg.norm(states[-1, 2:4] - case["task"]["target"]["goal_xy"]))
    heading_error = float(abs(wrap(float(yaw(states[-1, 5:9])) - case["task"]["target"]["goal_yaw"])))
    settled_stop = stop_time is not None and states[-1, 1] - stop_time >= protocol["stop_settle_seconds"] - 1e-9
    outcome = classify_stop(stopped=settled_stop, collision=bool(contacts or overlaps), unstable=unstable,
                            position_error=position_error, heading_error=heading_error, target_visible=target_visible,
                            speed=float(np.linalg.norm(states[-1, 9:11])), angular_speed=float(abs(states[-1, 14])), protocol=protocol)
    optimal = float(case["task"]["geodesic_distance_m"])
    result = {
        "id": case["id"], "target_category": case["task"]["target"]["name"], "outcome": outcome,
        "duration_sim_s": float(states[-1, 1]), "wall_seconds": time.perf_counter() - started,
        "physics_states": len(states), "frames": frame_index, "policy_stop_time_s": stop_time,
        "position_error_m": position_error, "heading_error_rad": heading_error,
        "initial_state_agreement": agreement, "obstacle_contacts": [{"paths": list(pair), "first_time_s": value} for pair, value in contacts.items()],
        "obstacle_overlap_paths": sorted(overlaps), "final_target_visible_oracle": target_visible,
        "robot_pose_written_during_execution": False, "control_source": "learned_policy_only",
        "oracle_used_for_control": False, "physics_hz": 120, "policy_hz": 10, "control_hz": 30,
        "reference_geodesic_distance_m": optimal,
        "spl": float(outcome == "success") * optimal / max(optimal, comparison["path_length_m"]), **comparison,
    }
    np.savez_compressed(folder / "trajectory.npz", states=states, commands=np.asarray(commands))
    export_csv(folder / "trajectory.csv", states)
    export_csv(folder / "aligned_comparison.csv", aligned,
               ("time_s", "policy_x_m", "policy_y_m", "expert_x_m", "expert_y_m", "position_error_m", "heading_error_rad"))
    write_json(folder / "calibration.json", manifest["calibration"])
    write_json(folder / "result.json", result)
    names = ("trajectory.npz", "trajectory.csv", "aligned_comparison.csv", "result.json", "observations.jsonl", "calibration.json")
    write_json(folder / "complete.json", {"committed": True, "id": case["id"], "frames": frame_index,
                                         "sha256": {name: sha256(folder / name) for name in names}})
    print("EVALUATION_CASE " + json.dumps(result, allow_nan=False), flush=True)
    return result


async def run_evaluation(evaluation_path: str, policy_python: str = "/tmp/navigation-train-tools/bin/python",
                         limit: int | None = None, quit_app: bool = False) -> dict:
    """Run or resume complete episodes; interrupted rollouts never become test successes."""
    import omni.kit.app

    evaluation = Path(evaluation_path).resolve()
    manifest = read_json(evaluation / "manifest.json")
    lock = (evaluation / ".runtime.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    process = None
    client = None
    worker = None
    log_stream = None
    socket_path = Path(f"/tmp/nav_eval_{hashlib.sha256(str(evaluation).encode()).hexdigest()[:10]}_{os.getpid()}.sock")
    try:
        if sha256(evaluation / manifest["policy"]) != manifest["policy_sha256"]:
            raise ValueError("Frozen policy checksum changed")
        for relative, expected in manifest.get("evaluation_source_sha256", {}).items():
            if sha256(PROJECT / relative) != expected:
                raise ValueError(f"Evaluation code changed since preparation: {relative}")
        for path, expected in manifest["source_scene_hashes"].items():
            if sha256(Path(manifest["workspace"]) / "scenes" / Path(path).name) != expected:
                raise ValueError("Scene changed since the test data was collected")
        write_json(evaluation / "status.json", {"phase": "policy_startup"})
        ready = evaluation / f"policy_ready_{os.getpid()}.json"
        environment = os.environ.copy()
        for key in ("PYTHONPATH", "PYTHONHOME", "LD_PRELOAD", "LD_LIBRARY_PATH"):
            environment.pop(key, None)
        environment["PYTHONUNBUFFERED"] = "1"
        log_stream = (evaluation / "policy_server.log").open("a")
        process = subprocess.Popen([policy_python, str(PROJECT / "scripts/navigation_policy_server.py"),
                                    "--policy", str(evaluation / manifest["policy"]), "--socket", str(socket_path),
                                    "--ready", str(ready), "--stop-threshold", str(manifest["protocol"]["stop_threshold"])],
                                   env=environment, cwd=str(PROJECT), stdin=subprocess.DEVNULL,
                                   stdout=log_stream, stderr=subprocess.STDOUT, start_new_session=True)
        for _ in range(1800):
            if ready.exists():
                break
            if process.poll() is not None:
                raise RuntimeError("Policy server failed; inspect policy_server.log")
            await asyncio.sleep(0.1)
        else:
            raise TimeoutError("Policy server startup timeout")
        client = PolicyClient(str(socket_path))
        capture = runpy.run_path(str(Path(manifest["source_batch"]) / "runtime_snapshot/parallel_navigation_capture.py"))
        worker = capture["ParallelPilot"](manifest["workspace"], manifest["source_batch"])
        worker.progress = evaluation / "worker_progress.json"
        write_json(evaluation / "status.json", {"phase": "scene_setup"})
        await configure_sensors(worker, capture, manifest)
        selected = [case for case in manifest["cases"] if not (evaluation / "episodes" / case["id"] / "complete.json").exists()]
        if limit is not None:
            selected = selected[:limit]
        with ThreadPoolExecutor(max_workers=4) as executor:
            for case in selected:
                if (evaluation / "STOP").exists():
                    raise InterruptedError("Evaluation STOP requested")
                await run_case(worker, capture, client, evaluation, case, manifest, executor)
                summarize(evaluation)
        result = summarize(evaluation)
        write_json(evaluation / "status.json", {"phase": result["status"], "completed_episodes": result["completed_episodes"],
                                               "expected_episodes": result["expected_episodes"]})
        return result
    except BaseException:
        write_json(evaluation / "status.json", {"phase": "error", "traceback": traceback.format_exc()})
        print(traceback.format_exc(), flush=True)
        raise
    finally:
        if worker is not None:
            worker.timeline.stop()
            worker.timeline.commit()
            worker.clear_sensors()
        if client is not None:
            client.close()
        if process is not None:
            try:
                await asyncio.to_thread(process.wait, timeout=10)
            except subprocess.TimeoutExpired:
                process.terminate()
                await asyncio.to_thread(process.wait, timeout=10)
        if log_stream is not None:
            log_stream.close()
        socket_path.unlink(missing_ok=True)
        lock.close()
        if quit_app:
            omni.kit.app.get_app().post_quit()
