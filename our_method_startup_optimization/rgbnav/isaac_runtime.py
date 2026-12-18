"""Actual wheel-driven Isaac rollouts with our RGB-only method.

Physics/capture substrate adapted from the archived evaluator; all policy, action
execution and inputs are replaced. Semantic pixels and world poses stay in scoring.
"""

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
from rgbnav.server import PolicyClient
from rgbnav.contracts import Action, Observation
from rgbnav.actions import ExclusiveExecutor,ContinuousExecutor,CurvatureExecutor,action_label
from rgbnav.rendering import render_settings, capture_profile
from rgbnav.evaluation import (
    classify_stop, compare_trajectories, export_csv, initial_state_errors, read_json,
    sha256, summarize, wrap, write_json, yaw,
    motion_statistics,
)


def measured_state(robot, step: int, command: np.ndarray) -> np.ndarray:
    position, orientation = robot.get_world_poses()
    linear, angular = robot.get_velocities()
    return np.asarray([step, step / 120, *position.numpy()[0], *orientation.numpy()[0],
                       *linear.numpy()[0], *angular.numpy()[0], *robot.get_dof_positions().numpy()[0],
                       *robot.get_dof_velocities().numpy()[0], *command], dtype=np.float64)


def save_observation(folder: Path, index: int, rgb: np.ndarray) -> None:
    for name, data in (("rgb", rgb),):
        target = folder / name / f"frame_{index:06d}.png"
        temporary = target.with_suffix(".png.tmp")
        Image.fromarray(data).save(temporary, format="PNG", compress_level=1)
        temporary.replace(target)


async def configure_sensors(worker, capture: dict, manifest: dict) -> None:
    import carb

    rendering = render_settings(manifest["adapter_config"])
    worker.quality = capture_profile(worker.quality, rendering)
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
        for resolution, annotator in (((rendering["height"], rendering["width"]), "rgb"), ((240, 320), "semantic_segmentation")):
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
        await capture["rep"].orchestrator.step_async(delta_time=0, rt_subframes=rendering["rt_subframes"], pause_timeline=True)


async def run_case(worker, capture: dict, client: PolicyClient, evaluation: Path, case: dict,
                   manifest: dict, executor: ThreadPoolExecutor) -> dict:
    import omni.physx

    protocol = manifest["protocol"]
    rendering = render_settings(manifest["adapter_config"])
    raw_rgb_shape = None
    folder = evaluation / "episodes" / case["id"]
    if folder.exists():
        archived = evaluation / "interrupted" / f"{case['id']}_{time.time_ns()}"
        archived.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(folder), str(archived))
    for modality in ("rgb",):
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
    laser=None
    if manifest['adapter_config'].get('lidar',{}).get('enabled'):
        from rgbnav.isaac_lidar import C1Simulator
        base_path=worker.prefixes[0]+worker.config['base_path'].removeprefix('/World')
        with capture['Usd'].EditContext(worker.stage,worker.stage.GetSessionLayer()):
            laser=C1Simulator(worker.stage,base_path,manifest['adapter_config'])
        # Register new rigid-body child shapes without advancing physical time.
        (folder/'lidar').mkdir(exist_ok=True)
        write_json(folder/'lidar_sensor.json',laser.receipt)
    reset = client.reset(case["task"]["target"]["name"])
    expected_config = hashlib.sha256(json.dumps(manifest["adapter_config"],sort_keys=True).encode()).hexdigest()
    if reset.get("config_sha256") != expected_config:
        raise RuntimeError("Running policy config does not match frozen evaluation")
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
    laser_files={}
    desired = np.zeros(2)
    requested = applied_token = Action.PAUSE
    continuous=manifest["adapter_config"]["action_contract"] in ("continuous_goal_exclusive_v1","continuous_curvature_v1")
    curved=manifest["adapter_config"]["action_contract"]=="continuous_curvature_v1"
    controller = (CurvatureExecutor if curved else ContinuousExecutor if continuous else ExclusiveExecutor)(manifest["adapter_config"]["execution"])
    leased=bool(manifest['adapter_config'].get('practical_motion',{}).get('enabled'))
    if leased:
        from rgbnav.motion_lease import LeasedExecutor
        controller=LeasedExecutor(manifest['adapter_config']['execution'],reset['command_epoch'])
    requested_vw=np.zeros(2)
    policy_failure = None
    stop_time = None
    target_visible = False
    visible_checks = 0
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
                        await capture["rep"].orchestrator.step_async(delta_time=0, rt_subframes=rendering["rt_subframes"], pause_timeline=False)
                    if abs(capture["SimulationManager"].get_simulation_time() - before) > 1e-6:
                        raise RuntimeError("RGB-D render advanced physics; rejecting the rollout")
                    rgb_payload = worker.sensors[0].get_data("rgb")[0]
                    if rgb_payload is None:
                        raise RuntimeError("Missing live RGB observation")
                    raw_rgb = capture["as_numpy"](rgb_payload)
                    raw_rgb_shape = list(raw_rgb.shape)
                    rgb = np.asarray(worker.reconstruct_rgb(raw_rgb, worker.quality)).copy()
                    if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8 or rgb.mean() < 20:
                        raise RuntimeError("Invalid live RGB capture")
                    # Privileged semantic pixels are scoring-only and never enter client.step.
                    pixels, _ = worker.read_visibility(worker.sensors[1], case["task"]["target"]["name"])
                    visible_checks = visible_checks + 1 if pixels >= protocol["target_min_pixels_320"] else 0
                    target_visible = visible_checks >= 2
                    if policy_failure is None:
                        inference_started = time.perf_counter()
                        try:
                            if laser is not None:
                                from rgbnav.lidar_contracts import LidarObservation
                                laser_points,scan=laser.capture(robot,current_time)
                                np.savez_compressed(folder/'lidar'/f'frame_{frame_index:06d}.npz',points=laser_points,**scan)
                                relative=f'lidar/frame_{frame_index:06d}.npz'
                                laser_files[relative]=sha256(folder/relative)
                                observation_input=LidarObservation(rgb,current_time,applied_token,laser_points,current_time)
                            else:observation_input=Observation(rgb,current_time,applied_token)
                            prediction = client.step(observation_input)
                            if continuous:
                                value=np.asarray(prediction.get("command_vw"),float)
                                limits=manifest["adapter_config"]["execution"]
                                if (value.shape!=(2,) or not np.isfinite(value).all() or
                                    not curved and abs(value[0]*value[1])>1e-12 or
                                    abs(value[0])>limits["linear_speed_m_s"]+1e-8 or
                                    abs(value[1])>limits["angular_speed_rad_s"]+1e-8 or
                                    prediction.get("terminal",False) and np.any(value)):
                                    raise RuntimeError("Invalid continuous policy command")
                                if leased:
                                    packet=prediction.get('command_lease')
                                    if (not isinstance(packet,dict) or packet.get('observation_time_s')!=current_time
                                            or packet.get('command_vw')!=value.tolist()
                                            or not controller.lease.offer(packet,current_time)):
                                        raise RuntimeError('Missing, expired or mismatched command lease')
                        except (RuntimeError, EOFError, OSError) as error:
                            # A failed policy is a failed test trial, not a reason
                            # to discard it or stop the rest of the test split.
                            failure = "policy_error" if isinstance(error, RuntimeError) else "policy_unavailable"
                            prediction = {"action_id":int(Action.PAUSE),"action":"PAUSE",
                                "reason":failure,"failure":failure,"terminal":False,
                                "error":type(error).__name__+": "+str(error),
                                "latency_wall_s":time.perf_counter()-inference_started,
                                "oracle_used_for_control":False}
                    else:
                        prediction = {"action_id":int(Action.PAUSE),"action":"PAUSE",
                            "reason":"failure_latched","failure":policy_failure,"terminal":False,
                            "latency_wall_s":0.,"oracle_used_for_control":False}
                    requested = Action(prediction["action_id"])
                    if continuous:
                        requested_vw=np.asarray(prediction.get("command_vw",[0.,0.]),float)
                    if policy_failure is None and prediction.get("failure"):
                        policy_failure = prediction["failure"]
                    if stop_time is None and (requested == Action.ARRIVE or policy_failure is not None):
                        stop_time = current_time
                    if policy_failure is not None or current_time < protocol["startup_hold_seconds"]:
                        requested = Action.PAUSE
                        requested_vw=np.zeros(2)
                        if leased:controller.lease.cancel()
                    observation = {
                        "index": frame_index, "physics_step": step, "time_s": current_time,
                        "rgb": f"rgb/frame_{frame_index:06d}.png",
                        "previous_action_token": int(applied_token), "requested_action_token": int(requested),
                        "previous_applied_vw": command.tolist(), "policy_prediction": prediction,
                        "stop_latched": stop_time is not None, "target_pixels_oracle_320": pixels,
                        "oracle_sent_to_policy": False,
                    }
                    observations.append(observation)
                    stream.write(json.dumps(observation, allow_nan=False) + "\n")
                    stream.flush()
                    futures.append(executor.submit(save_observation, folder, frame_index, rgb))
                    if len(futures) >= 24:
                        await asyncio.to_thread(futures.pop(0).result)
                    frame_index += 1
                    if frame_index % 10 == 0 or frame_index == 1:
                        write_json(evaluation / "status.json", {"phase": "rollout", "case": case["id"],
                                   "simulation_time_s": current_time, "frames": frame_index,
                                   "wall_seconds": time.perf_counter() - started,
                                   "rendering": rendering, "raw_rgb_shape": raw_rgb_shape})
                if step % 4 == 0:
                    overlaps.update(worker.check_overlap(state[2:5], state[5:9]))
                    delta = np.asarray(protocol["max_command_delta_per_control"])
                    applied_token, desired = controller.step(requested_vw if continuous else requested, current_time, command,
                        float(np.linalg.norm(state[9:11])), float(state[14]))
                    command += np.clip(desired - command, -delta, delta)
                    if not curved and abs(command[0] * command[1]) > 1e-12:
                        raise RuntimeError("Mixed-axis wheel command rejected")
                    commands.append([step, current_time, int(requested), int(applied_token), *desired, *command])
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
    reference = np.load(case["reference_trajectory"], allow_pickle=False)["states"]
    comparison, aligned = compare_trajectories(states, reference)
    position_error = float(np.linalg.norm(states[-1, 2:4] - case["task"]["target"]["goal_xy"]))
    heading_error = float(abs(wrap(float(yaw(states[-1, 5:9])) - case["task"]["target"]["goal_yaw"])))
    settled_stop = stop_time is not None and states[-1, 1] - stop_time >= protocol["stop_settle_seconds"] - 1e-9
    outcome = classify_stop(stopped=settled_stop, collision=bool(contacts or overlaps), unstable=unstable,
                            position_error=position_error, heading_error=heading_error, target_visible=target_visible,
                            speed=float(np.linalg.norm(states[-1, 9:11])), angular_speed=float(abs(states[-1, 14])), protocol=protocol)
    if policy_failure is not None and outcome not in ("collision", "unstable"):
        outcome = policy_failure
    optimal = float(case["task"]["geodesic_distance_m"])
    result = {
        "id": case["id"], "target_category": case["task"]["target"]["name"], "outcome": outcome,
        "duration_sim_s": float(states[-1, 1]), "wall_seconds": time.perf_counter() - started,
        "physics_states": len(states), "frames": frame_index, "policy_stop_time_s": stop_time,
        "position_error_m": position_error, "heading_error_rad": heading_error,
        "initial_state_agreement": agreement, "obstacle_contacts": [{"paths": list(pair), "first_time_s": value} for pair, value in contacts.items()],
        "obstacle_overlap_paths": sorted(overlaps), "final_target_visible_oracle": target_visible,
        "robot_pose_written_during_execution": False, "control_source": "our_method_rgb_only", "action_contract": manifest["adapter_config"]["action_contract"], "sensor_depth_enabled": False,
        "continuous_commands":continuous,"action_labels_are_telemetry_only":continuous,
        "rendering": {**rendering, "raw_rgb_shape": raw_rgb_shape,
                      "captured_frames": frame_index, "capture_profile": worker.quality,
                      "all_rgb_shapes_checked_by_reconstruction": True},
        "oracle_used_for_control": False, "physics_hz": 120, "policy_hz": 10, "control_hz": 30,
        "reference_geodesic_distance_m": optimal,
        "spl": float(outcome == "success") * optimal / max(optimal, comparison["path_length_m"]), **comparison, **motion_statistics(states),
    }
    if laser is not None:
        result.update(control_source='our_method_rgb_lidar',lidar_enabled=True,lidar_backend=laser.receipt['backend'],
            occupancy_source=('C1_laser_with_RGB_low_obstacle_veto' if manifest['adapter_config'].get('rgb_height_guard',{}).get('enabled') else 'physx_c1_laser_only'),lidar_sensor_receipt=laser.receipt)
    np.savez_compressed(folder / "trajectory.npz", states=states, commands=np.asarray(commands))
    export_csv(folder / "trajectory.csv", states)
    export_csv(folder / "aligned_comparison.csv", aligned,
               ("time_s", "policy_x_m", "policy_y_m", "expert_x_m", "expert_y_m", "position_error_m", "heading_error_rad"))
    write_json(folder / "calibration.json", manifest["calibration"])
    write_json(folder / "result.json", result)
    names = ("trajectory.npz", "trajectory.csv", "aligned_comparison.csv", "result.json", "observations.jsonl", "calibration.json")
    if laser is not None:
        write_json(folder/'lidar_manifest.json',dict(scans=len(laser_files),sha256=laser_files,frame='sensor local',
            timestamps='same current physics capture; no simulator pose in sensor payload'))
        names=names+('lidar_sensor.json','lidar_manifest.json')
    write_json(folder / "complete.json", {"committed": True, "id": case["id"], "frames": frame_index,
                                         "sha256": {name: sha256(folder / name) for name in names}})
    print("EVALUATION_CASE " + json.dumps(result, allow_nan=False), flush=True)
    return result


async def run_evaluation(evaluation_path: str, policy_port: int = 19553,
                         limit: int | None = None, quit_app: bool = False) -> dict:
    """Run in a dedicated Isaac instance; formal results require complete episodes."""
    import omni.kit.app
    evaluation = Path(evaluation_path).resolve()
    manifest = read_json(evaluation / "manifest.json")
    lock = (evaluation / ".runtime.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    client = worker = None
    try:
        for relative, expected in manifest["evaluation_source_sha256"].items():
            if sha256(PROJECT / relative) != expected:
                raise RuntimeError("Frozen evaluation source changed: " + relative)
        for path, expected in manifest["source_scene_hashes"].items():
            if sha256(Path(path)) != expected:
                raise RuntimeError("Source scene changed: " + path)
        for case in manifest["cases"]:
            if sha256(Path(case["reference_trajectory"])) != case["reference_sha256"]:
                raise RuntimeError("Expert reference changed")
        client = PolicyClient(port=policy_port,continuous=manifest["adapter_config"]["action_contract"] in ("continuous_goal_exclusive_v1","continuous_curvature_v1"))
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
        write_json(evaluation / "status.json", {"phase": result["status"],
            "completed_episodes": result["completed_episodes"], "expected_episodes": result["expected_episodes"]})
        return result
    except BaseException:
        write_json(evaluation / "status.json", {"phase": "error", "traceback": traceback.format_exc()})
        raise
    finally:
        try:
            if worker is not None:
                worker.timeline.stop()
                worker.timeline.commit()
                await worker.app.next_update_async()
                worker.clear_sensors()
                for _ in range(3):
                    await worker.app.next_update_async()
                # Stage replacement can stall PhysX after a failed sensor run.
                # A dedicated exiting instance does not need a replacement stage.
                if not quit_app:
                    await asyncio.wait_for(worker.context.close_stage_async(),timeout=15)
        except Exception:
            write_json(evaluation / "cleanup_error.json", {"traceback":traceback.format_exc()})
        finally:
            if client is not None:
                client.close()
            lock.close()
            if quit_app:
                import carb
                # The evaluation stage is generated in memory; scene sources are
                # never saved. Avoid a hidden unsaved-stage dialog in headless Kit.
                carb.settings.get_settings().set_bool("/app/file/ignoreUnsavedOnExit",True)
                omni.kit.app.get_app().post_quit()
