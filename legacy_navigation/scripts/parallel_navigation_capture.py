"""Physical multi-environment pilot capture and separate RGB-D replay benchmarks."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import runpy
import time
import traceback
from pathlib import Path

import carb
import numpy as np
import omni.kit.app
import omni.physx
import omni.replicator.core as rep
import omni.timeline
import omni.usd
from isaacsim.core.experimental.prims import Articulation, XformPrim
from isaacsim.core.experimental.utils import semantics
from isaacsim.core.experimental.utils import stage as stage_utils
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera
from omni.kit.viewport.utility import get_active_viewport
from PIL import Image
from pxr import Gf, PhysicsSchemaTools, PhysxSchema, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics


def write_json(path: Path, value: dict | list) -> None:
    """Atomically publish progress and completed metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def wrap(angle: float) -> float:
    """Wrap an angular difference."""
    return math.atan2(math.sin(angle), math.cos(angle))


def as_numpy(value) -> np.ndarray:
    """Read a sensor or tensor payload into host memory."""
    return value.numpy() if hasattr(value, "numpy") else np.asarray(value)


class ParallelPilot:
    """Run isolated kitchen copies sharing one physics time authority and GPU."""

    def __init__(self, workspace: str, batch: str) -> None:
        self.root, self.folder = Path(workspace), Path(batch)
        self.plan = json.loads((self.folder / "tasks.json").read_text())
        self.config = self.plan.get("recording_config") or json.loads(
            (self.root / "config/recording_demo.json").read_text()
        )
        self.script_root = (
            self.folder / "runtime_snapshot" if (self.folder / "runtime_snapshot").exists() else self.root / "scripts"
        )
        helpers = runpy.run_path(str(self.script_root / "random_navigation_plan.py"))
        self.grid = helpers["SafeGrid"](
            Path(self.plan.get("map_workspace", self.root)),
            self.plan["collision_circumscribed_radius_m"] + self.plan["safety_margin_m"],
        )
        quality = runpy.run_path(str(self.script_root / "rgb_capture_quality.py"))
        self.reconstruct_rgb = quality["reconstruct_rgb"]
        self.quality = dict(quality["SPATIAL_CAPTURE_QUALITY"])
        self.timeline = omni.timeline.get_timeline_interface()
        self.context = omni.usd.get_context()
        self.app = omni.kit.app.get_app()
        self.sensors = []
        self.offsets = None
        self.prefixes = []
        self.stage = None
        self.progress = self.folder / "progress.json"

    def publish(self, **value) -> None:
        """Publish the currently active phase."""
        write_json(self.progress, value)

    def begin_wave(self, states: list[dict]) -> None:
        """Initialize optional stateful search and recording adapters."""

    def observe_search(self, state: dict, sensor, position: np.ndarray, q: np.ndarray, time_s: float) -> None:
        """Process optional expert observations before target confirmation."""

    def scan_finished(self, state: dict, time_s: float) -> bool:
        """Check the legacy full-scan budget."""
        return state["scan_angle"] > 2 * math.pi - 0.08 or time_s - state["scan_start"] > 14

    def visit_observation(self, state: dict, position: np.ndarray) -> None:
        """Record a reached observer for optional stateful exploration."""

    def select_command(self, state: dict, desired: np.ndarray, time_s: float) -> np.ndarray:
        """Resolve the automatic command or an explicitly enabled input adapter."""
        return desired

    def should_stop(self) -> bool:
        """Check an optional external stop condition."""
        return False

    def finalize_episode(self, state: dict, episode: Path, report: dict) -> None:
        """Commit optional per-episode diagnostics and batch bookkeeping."""

    def destroy_sensor(self, sensor) -> None:
        """Destroy a render product and remove stale USD targets."""
        if sensor is None:
            return
        product = sensor.render_product.GetPath()
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            sensor.__del__()
        for layer in (self.stage.GetRootLayer(), self.stage.GetSessionLayer()):
            with Usd.EditContext(self.stage, layer):
                settings = self.stage.GetPrimAtPath("/Render/OmniverseGlobalRenderSettings")
                if settings:
                    settings.GetRelationship("products").RemoveTarget(product)

    def clear_sensors(self) -> None:
        """Release all products before switching scene or workload."""
        for sensor in self.sensors:
            self.destroy_sensor(sensor)
        self.sensors = []

    async def build_stage(self, count: int, *, physical: bool, semantic: bool = False) -> float:
        """Reference independent kitchens with one shared global lighting environment."""
        start = time.perf_counter()
        self.clear_sensors()
        self.timeline.stop()
        self.timeline.commit()
        await self.context.close_stage_async()
        await self.context.new_stage_async()
        self.stage = self.context.get_stage()
        stage = self.stage
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.SetStageUpAxis(stage, "Z")
        stage_utils.define_prim("/World", type_name="Xform")
        stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
        physics_scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
        physics_scene.CreateGravityMagnitudeAttr(9.81)
        physics_scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
        PhysxSchema.PhysxSceneAPI.Apply(stage.GetPrimAtPath("/World/PhysicsScene")).CreateSolverTypeAttr("TGS")
        self.offsets = np.array([[100.0 * i, 0, 0] for i in range(count)])
        self.prefixes = []
        for index in range(count):
            prefix = f"/World/Envs/env_{index:03d}"
            self.prefixes.append(prefix)
            stage_utils.define_prim(prefix, type_name="Xform")
            stage.GetPrimAtPath(prefix).GetReferences().AddReference(
                str(self.folder / "assets/l1_pilot_frozen_visual.usdc"), "/World"
            )
            for name in ["Kitchen", "Cameras", "FloorCollider", "NavigationDome", "NavigationKey"]:
                stage_utils.define_prim(prefix + "/" + name)
                stage.GetPrimAtPath(prefix + "/" + name).GetReferences().AddReference(
                    self.config["scene"], "/World/" + name
                )
            XformPrim(prefix, reset_xform_op_properties=True).set_local_poses(translations=[self.offsets[index]])
            if not stage.GetPrimAtPath(prefix + "/Kitchen/Kitchen_Wall002").IsActive():
                raise RuntimeError("Front wall missing from batch environment")
            # Domes and distant lights are global, so duplicating them changes exposure.
            for prim in list(Usd.PrimRange(stage.GetPrimAtPath(prefix))):
                if index and (prim.IsA(UsdLux.DomeLight) or prim.IsA(UsdLux.DistantLight)):
                    prim.SetActive(False)
                if not physical and prim.GetPath().HasPrefix(prefix + "/L1Air"):
                    if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                        UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
                    if prim.IsA(UsdPhysics.Joint):
                        prim.SetActive(False)
                    if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                        prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
            for target in self.plan["targets"]:
                path = prefix + target["path"].removeprefix("/World")
                semantics.add_labels(stage.GetPrimAtPath(path), labels=target["name"])
        viewport = get_active_viewport()
        if viewport is not None:
            viewport.camera_path = self.prefixes[0] + "/Cameras/Overview"
            viewport.updates_enabled = False
        rep.orchestrator.set_capture_on_play(False)
        if stage.GetCompositionErrors():
            raise RuntimeError(str(stage.GetCompositionErrors()))
        if physical:
            SimulationManager.switch_physics_engine("physx")
            SimulationManager.setup_simulation(dt=1 / 120, device="cpu")
            SimulationManager.enable_fabric(True)
        for _ in range(8):
            await self.app.next_update_async()
        if physical:
            # Keep the flattened upper-body visual free of accidental physics APIs.
            for prefix in self.prefixes:
                visual = stage.GetPrimAtPath(prefix + "/L1Air/DemoPhysics/Base/Visual")
                for _ in range(4):
                    instances = [p for p in Usd.PrimRange(visual) if p.IsInstance()]
                    if not instances:
                        break
                    for prim in instances:
                        prim.SetInstanceable(False)
                for prim in list(Usd.PrimRange(visual)):
                    if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                        prim.RemoveAPI(UsdPhysics.RigidBodyAPI)
                    if prim.HasAPI(UsdPhysics.CollisionAPI):
                        UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
                    if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                        prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
                    if prim.IsA(UsdPhysics.Joint):
                        prim.SetActive(False)
        if semantic:
            for index in range(count):
                path = self.prefixes[index] + self.config["camera_path"].removeprefix("/World")
                with Usd.EditContext(stage, stage.GetSessionLayer()):
                    self.sensors.append(
                        CameraSensor(
                            RtxCamera(path, tick_rate=0, reset_xform_op_properties=False),
                            resolution=(240, 320),
                            annotators=["semantic_segmentation"],
                            annotator_init_params={"semantic_segmentation": {"colorize": False}},
                        )
                    )
            for _ in range(2):
                await rep.orchestrator.step_async(delta_time=0, rt_subframes=1, pause_timeline=True)
        return time.perf_counter() - start

    async def initialize_wave(self, tasks: list[dict]) -> Articulation:
        """Set initial placements before execution, then let all robots settle physically."""
        self.timeline.stop()
        self.timeline.commit()
        await self.app.next_update_async()
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            for index, task in enumerate(tasks):
                yaw = task["start_yaw"]
                position = [*task["start_xy"], 0.0] + self.offsets[index]
                XformPrim(self.prefixes[index] + "/L1Air", reset_xform_op_properties=True).set_world_poses(
                    positions=[position], orientations=[[math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]]
                )
        paths = [self.prefixes[i] + self.config["robot_root"].removeprefix("/World") for i in range(len(tasks))]
        robot = Articulation(paths)
        for prefix in self.prefixes[: len(tasks)]:
            for name in ["Base", "LeftWheel", "RightWheel"]:
                prim = self.stage.GetPrimAtPath(prefix + "/L1Air/DemoPhysics/" + name)
                PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.0)
        self.timeline.set_auto_update(False)
        self.timeline.play()
        self.timeline.commit()
        await self.app.next_update_async()
        SimulationManager.initialize_physics()
        indices = robot.get_dof_indices(["LeftWheelJoint", "RightWheelJoint"])
        robot.set_dof_velocity_targets(np.zeros((len(tasks), 2)), dof_indices=indices)
        for _ in range(120):
            SimulationManager.step(update_fabric=True)
        positions = robot.get_world_poses()[0].numpy() - self.offsets[: len(tasks)]
        if any(np.linalg.norm(p[:2] - t["start_xy"]) > 0.05 or abs(p[2]) > 0.04 for p, t in zip(positions, tasks)):
            raise RuntimeError(f"Robot initialization drift or unsupported pose: {positions.tolist()}")
        return robot

    def read_visibility(self, sensor, target: str) -> tuple[int, dict]:
        """Count only target pixels surviving actual renderer occlusion."""
        value, info = sensor.get_data("semantic_segmentation")
        if value is None:
            raise RuntimeError("Missing semantic visibility payload")
        labels = info.get("idToLabels", {})
        ids = [int(key) for key, label in labels.items() if target in str(label.get("class", "")).split(",")]
        array = as_numpy(value).squeeze()
        count = int(np.isin(array, ids).sum()) if ids else 0
        return count, labels

    def choose_observation(self, state: dict, position: np.ndarray) -> bool:
        """Select by travel distance and visitation only, without hidden target coordinates."""
        points = self.plan["observation_points"]
        for i, point in enumerate(points):
            if np.linalg.norm(position[:2] - point) < 0.35:
                state["visited"].add(i)
        candidates = sorted(
            (np.linalg.norm(position[:2] - p), i) for i, p in enumerate(points) if i not in state["visited"]
        )
        for _, index in candidates:
            try:
                path = self.grid.plan(position[:2], points[index])
            except ValueError:
                state["visited"].add(index)
                continue
            state.update(path=path, waypoint=1, mode="search_move", observer=index)
            return True
        return False

    def drive_path(self, state: dict, position: np.ndarray, yaw: float) -> tuple[np.ndarray, bool]:
        """Track a validated piecewise-linear path with wheel velocity commands."""
        path = state["path"]
        while state["waypoint"] < len(path) - 1:
            if np.linalg.norm(np.asarray(path[state["waypoint"]]) - position[:2]) >= 0.065:
                break
            state["waypoint"] += 1
        delta = np.asarray(path[min(state["waypoint"], len(path) - 1)]) - position[:2]
        distance = float(np.linalg.norm(delta))
        if distance < 0.055:
            return np.zeros(2), True
        error = wrap(math.atan2(delta[1], delta[0]) - yaw)
        if abs(error) > 0.14:
            return np.array([0, np.clip(1.8 * error, -0.6, 0.6)]), False
        return np.array([min(0.18, 0.9 * distance), np.clip(2 * error, -0.5, 0.5)]), False

    def check_overlap(self, position: np.ndarray, q: np.ndarray) -> list[str]:
        """Check body and upper-body proxy boxes against enabled kitchen colliders."""
        query = omni.physx.get_physx_scene_query_interface()
        matrix = Gf.Matrix4d().SetRotate(Gf.Quatd(float(q[0]), Gf.Vec3d(*map(float, q[1:]))))
        matrix.SetRow(3, Gf.Vec4d(*map(float, position), 1))
        hits = set()

        def on_hit(hit) -> bool:
            path = str(hit.collision)
            if "/Kitchen/" in path and "Kitchen_Ground" not in path:
                hits.add(path)
            return True

        for center, half in [((-0.0105, 0, 0.15), (0.288, 0.228, 0.09)), ((-0.03, 0, 0.65), (0.125, 0.2375, 0.385))]:
            query.overlap_box(
                carb.Float3(*half),
                carb.Float3(*matrix.Transform(Gf.Vec3d(*center))),
                carb.Float4(float(q[1]), float(q[2]), float(q[3]), float(q[0])),
                on_hit,
                False,
            )
        return sorted(hits)

    async def record_physics(
        self, concurrency: int, *, limit: int | None = None, tasks: list[dict] | None = None, keep_stage: bool = False
    ) -> dict:
        """Execute the same task manifest with a specified number of independent environments."""
        self.publish(phase="physics_setup", concurrency=concurrency)
        start = time.perf_counter()
        reuse = (
            keep_stage
            and self.stage is not None
            and len(self.prefixes) == concurrency
            and len(self.sensors) == concurrency
        )
        setup = 0.0 if reuse else await self.build_stage(concurrency, physical=True, semantic=True)
        tasks = (self.plan["tasks"] if tasks is None else tasks)[:limit]
        result = []
        rollout_start = time.perf_counter()
        for first in range(0, len(tasks), concurrency):
            wave = tasks[first : first + concurrency]
            if self.should_stop():
                break
            robot = await self.initialize_wave(wave)
            indices = robot.get_dof_indices(["LeftWheelJoint", "RightWheelJoint"])
            states = [
                {
                    "task": task,
                    "mode": "search_scan",
                    "path": None,
                    "waypoint": 1,
                    "visited": set(),
                    "observer": None,
                    "scan_angle": 0.0,
                    "scan_start": 0.0,
                    "last_yaw": None,
                    "found": False,
                    "visible": False,
                    "visible_count": 0,
                    "command": np.zeros(2),
                    "stable": 0.0,
                    "outcome": None,
                    "rows": [],
                    "commands": [],
                    "observations": [],
                    "events": [],
                    "contacts": [],
                    "overlaps": [],
                    "initially_visible": None,
                    "first_detection_s": None,
                    "contact_reports": 0,
                }
                for task in wave
            ]
            for state in states:
                if state["task"].get("search_policy") == "move_first":
                    position = np.array([*state["task"]["start_xy"], 0.0])
                    preferred = state["task"].get("initial_observer_index")
                    if preferred is None:
                        self.choose_observation(state, position)
                    else:
                        state.update(
                            mode="search_move",
                            observer=preferred,
                            waypoint=1,
                            path=self.grid.plan(position[:2], self.plan["observation_points"][preferred]),
                        )
            self.begin_wave(states)

            def on_contacts(headers, data) -> None:
                for header in headers:
                    paths = [
                        str(PhysicsSchemaTools.intToSdfPath(header.actor0)),
                        str(PhysicsSchemaTools.intToSdfPath(header.actor1)),
                    ]
                    for i, state in enumerate(states):
                        if any(p.startswith(self.prefixes[i] + "/L1Air/") for p in paths):
                            state["contact_reports"] += 1
                            if any("/Kitchen/" in p and "Kitchen_Ground" not in p for p in paths):
                                state["contacts"].append(paths)

            subscription = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(on_contacts)
            for step in range(int(120 * self.plan.get("max_episode_seconds", 100)) + 1):
                t = step / 120
                if step > 0 and step % 120 == 0 and self.should_stop():
                    for state in states:
                        if state["outcome"] is None:
                            state["outcome"] = "interrupted"
                wp_position, wp_q = robot.get_world_poses()
                positions, quaternions = wp_position.numpy(), wp_q.numpy()
                linear, angular = robot.get_velocities()
                velocities = np.concatenate([linear.numpy(), angular.numpy()], axis=1)
                joints = robot.get_dof_positions().numpy()
                joint_velocities = robot.get_dof_velocities().numpy()
                if step % 24 == 0:
                    before = SimulationManager.get_simulation_time()
                    with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
                        await rep.orchestrator.step_async(delta_time=0, rt_subframes=1, pause_timeline=False)
                    if abs(SimulationManager.get_simulation_time() - before) > 1e-6:
                        raise RuntimeError("Sensor render unexpectedly advanced physics")
                    for i, state in enumerate(states):
                        if state["outcome"]:
                            continue
                        self.observe_search(state, self.sensors[i], positions[i] - self.offsets[i], quaternions[i], t)
                        count, label_map = self.read_visibility(self.sensors[i], state["task"]["target"]["name"])
                        state["visible"] = count >= 25
                        state["visible_count"] = state["visible_count"] + 1 if state["visible"] else 0
                        if state["initially_visible"] is None:
                            state["initially_visible"] = state["visible"]
                            state["label_map"] = label_map
                        state["observations"].append(
                            {
                                "step": step,
                                "time_s": t,
                                "target_pixels": count,
                                "target_visible": state["visible"],
                                "phase": state["mode"],
                            }
                        )
                        if state["visible_count"] >= 2 and not state["found"]:
                            local = positions[i] - self.offsets[i]
                            try:
                                approach_path = self.grid.plan(local[:2], state["task"]["target"]["goal_xy"])
                            except ValueError as error:
                                state["outcome"] = "planning_failure"
                                state["events"].append({"time_s": t, "event": "planning_failure", "reason": str(error)})
                                continue
                            state.update(
                                found=True, first_detection_s=t, mode="approach", path=approach_path, waypoint=1
                            )
                            state["events"].append({"time_s": t, "event": "target_found"})
                commands = []
                for i, state in enumerate(states):
                    if state["outcome"]:
                        commands.append([0.0, 0.0])
                        continue
                    position, q = positions[i] - self.offsets[i], quaternions[i]
                    yaw = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
                    if state["last_yaw"] is not None and state["mode"] == "search_scan":
                        state["scan_angle"] += max(0.0, wrap(yaw - state["last_yaw"]))
                    state["last_yaw"] = yaw
                    if step % 4 == 0:
                        overlaps = self.check_overlap(positions[i], q)
                        state["overlaps"].extend(overlaps)
                        if overlaps or state["contacts"]:
                            state["outcome"] = "collision"
                        elif not np.isfinite(position).all() or abs(position[2]) > 0.05:
                            state["outcome"] = "unstable"
                        desired = np.zeros(2)
                        if not state["outcome"] and t >= 0.3:
                            if state["mode"] == "search_scan":
                                desired = np.array([0, 0.55])
                                if self.scan_finished(state, t):
                                    if not self.choose_observation(state, position):
                                        state["outcome"] = "target_not_found"
                                    desired = np.zeros(2)
                            else:
                                desired, reached = self.drive_path(state, position, yaw)
                                if reached and state["mode"] == "search_move":
                                    self.visit_observation(state, position)
                                    state["visited"].add(state["observer"])
                                    state.update(mode="search_scan", scan_angle=0.0, scan_start=t)
                                    state["events"].append({"time_s": t, "event": "observation_point_reached"})
                                elif reached and state["mode"] == "approach":
                                    error = wrap(state["task"]["target"]["goal_yaw"] - yaw)
                                    if abs(error) > 0.06:
                                        desired = np.array([0, np.clip(1.8 * error, -0.6, 0.6)])
                                    elif (
                                        np.linalg.norm(velocities[i, :2]) < 0.02
                                        and abs(velocities[i, 5]) < 0.05
                                        and state["visible"]
                                    ):
                                        state["stable"] += 1 / 30
                                        if state["stable"] >= 0.6:
                                            state["outcome"] = "success"
                                    else:
                                        state["stable"] = 0.0
                        desired = self.select_command(state, desired, t)
                        if state["outcome"]:
                            state["command"][:] = 0
                        else:
                            state["command"] += np.clip(desired - state["command"], [-0.02, -0.05], [0.02, 0.05])
                        state["commands"].append([step, t, *desired.tolist(), *state["command"].tolist()])
                    state["rows"].append(
                        [
                            step,
                            t,
                            *position.tolist(),
                            *q.tolist(),
                            *velocities[i].tolist(),
                            *joints[i].tolist(),
                            *joint_velocities[i].tolist(),
                            *state["command"].tolist(),
                        ]
                    )
                    v, w = state["command"]
                    commands.append(
                        [
                            (v - w * self.config["wheel_track_m"] / 2) / self.config["wheel_radius_m"],
                            (v + w * self.config["wheel_track_m"] / 2) / self.config["wheel_radius_m"],
                        ]
                    )
                robot.set_dof_velocity_targets(commands, dof_indices=indices)
                if step % 120 == 0:
                    self.publish(
                        phase="physics_recording",
                        concurrency=concurrency,
                        wave=first // concurrency,
                        simulation_time_s=t,
                        tasks=[
                            {"id": s["task"]["id"], "phase": s["mode"], "outcome": s["outcome"], "found": s["found"]}
                            for s in states
                        ],
                    )
                if all(s["outcome"] for s in states):
                    break
                SimulationManager.step(update_fabric=True)
            robot.set_dof_velocity_targets(np.zeros((len(wave), 2)), dof_indices=indices)
            self.timeline.pause()
            self.timeline.commit()
            subscription = None
            for state in states:
                task = state["task"]
                episode = self.folder / "physics" / f"n{concurrency}" / task["id"]
                episode.mkdir(parents=True, exist_ok=False)
                rows = np.asarray(state["rows"])
                np.savez_compressed(episode / "trajectory.npz", states=rows, commands=np.asarray(state["commands"]))
                (episode / "observations.jsonl").write_text(
                    "".join(json.dumps(o) + "\n" for o in state["observations"])
                )
                (episode / "events.jsonl").write_text("".join(json.dumps(o) + "\n" for o in state["events"]))
                report = {
                    "id": task["id"],
                    "task": task,
                    "outcome": state["outcome"] or "timeout",
                    "duration_sim_s": float(rows[-1, 1]),
                    "physics_states": len(rows),
                    "position_error_m": float(np.linalg.norm(rows[-1, 2:4] - task["target"]["goal_xy"])),
                    "initially_visible": state["initially_visible"],
                    "first_detection_s": state["first_detection_s"],
                    "contact_reports": state["contact_reports"],
                    "obstacle_contacts": state["contacts"],
                    "obstacle_overlap_paths": sorted(set(state["overlaps"])),
                    "visibility_label_map": state.get("label_map", {}),
                    "robot_pose_written_during_execution": False,
                    "concurrency": concurrency,
                    "path_length_m": float(np.linalg.norm(np.diff(rows[:, 2:4], axis=0), axis=1).sum()),
                    "visibility_source": "Simulator semantic pixels at 320x240, 5Hz; oracle, not learned perception",
                    "hidden_target_coordinates_used_before_detection": False,
                    "directory": str(episode),
                    "physics_hz": 120,
                    "control_hz": 30,
                    "visibility_hz": 5,
                }
                self.finalize_episode(state, episode, report)
                write_json(episode / "episode.json", report)
                result.append(report)
        rollout_wall = time.perf_counter() - rollout_start
        report = {
            "concurrency": concurrency,
            "environment_setup_wall_s": setup,
            "rollout_wall_s": rollout_wall,
            "total_wall_s": time.perf_counter() - start,
            "episodes": len(result),
            "successes": sum(r["outcome"] == "success" for r in result),
            "robot_sim_seconds": sum(r["duration_sim_s"] for r in result),
            "episodes_per_minute": len(result) / rollout_wall * 60,
            "scope": "Physics, 320x240 semantic oracle at 5Hz, control, QA and trace writing; excludes high-quality RGB-D replay",
            "results": result,
        }
        write_json(self.folder / "benchmarks" / f"physics_n{concurrency}.json", report)
        if not keep_stage:
            self.clear_sensors()
        return report

    async def render_sequences(
        self, sources: list[Path], concurrency: int, destination: Path, *, benchmark: bool = False
    ) -> dict:
        """Replay physical poses; never report this visual replay as a new navigation trial."""
        start = time.perf_counter()
        self.publish(phase="render_setup", concurrency=concurrency, destination=str(destination))
        setup = await self.build_stage(concurrency, physical=False)
        groups = []
        bases = []
        for i in range(concurrency):
            prefix = self.prefixes[i]
            bases.append(
                XformPrim(prefix + self.config["base_path"].removeprefix("/World"), reset_xform_op_properties=True)
            )
            front_path = prefix + self.config["camera_path"].removeprefix("/World")
            specifications = [
                (front_path, (1920, 2560), "rgb", "none"),
                (front_path, (480, 640), "distance_to_image_plane", "none"),
                (prefix + "/Cameras/Overview", (480, 640), "rgb", "dlss"),
            ]
            group = []
            with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
                for path, resolution, annotator, aa in specifications:
                    sensor = CameraSensor(
                        RtxCamera(path, tick_rate=0, reset_xform_op_properties=False),
                        resolution=resolution,
                        annotators=[annotator],
                    )
                    product = sensor.render_product.GetPrim()
                    product.ApplyAPI("OmniRtxPostDebugSettingsAPI_1")
                    product.ApplyAPI("OmniRtxSettingsRtAdvancedAPI_1")
                    product.GetAttribute("omni:rtx:post:aa:op").Set(aa)
                    product.GetAttribute("omni:rtx:post:dlss:execMode").Set("quality")
                    product.GetAttribute("omni:rtx:rtpt:spp").Set(4)
                    group.append(sensor)
                    self.sensors.append(sensor)
            groups.append(group)
        measured = 0.0
        rendered = 0
        per_episode = []
        for first in range(0, len(sources), concurrency):
            wave = sources[first : first + concurrency]
            jobs = []
            for i, source in enumerate(wave):
                report = json.loads((source / "episode.json").read_text())
                trace = np.load(source / "trajectory.npz")["states"]
                observations = [json.loads(x) for x in (source / "observations.jsonl").read_text().splitlines()]
                if benchmark:
                    selected = np.linspace(0, len(trace) - 1, 12).round().astype(int)
                else:
                    selected = np.arange(0, len(trace), 48)
                output = destination / report["id"]
                for name in ["rgb", "depth_mm", "third_person"]:
                    (output / name).mkdir(parents=True, exist_ok=False)
                jobs.append(
                    {
                        "source": source,
                        "report": report,
                        "trace": trace,
                        "selected": selected,
                        "observations": observations,
                        "output": output,
                        "frames": [],
                    }
                )
                row = trace[selected[0]]
                with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
                    bases[i].set_world_poses(positions=[row[2:5] + self.offsets[i]], orientations=[row[5:9]])
            for _ in range(2):
                await rep.orchestrator.step_async(delta_time=0, rt_subframes=8, pause_timeline=True)
            measured_start = time.perf_counter()
            for index in range(max(len(j["selected"]) for j in jobs)):
                with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
                    for i, job in enumerate(jobs):
                        if index >= len(job["selected"]):
                            continue
                        row = job["trace"][job["selected"][index]]
                        bases[i].set_world_poses(positions=[row[2:5] + self.offsets[i]], orientations=[row[5:9]])
                    await rep.orchestrator.step_async(delta_time=0, rt_subframes=8, pause_timeline=True)
                for i, job in enumerate(jobs):
                    if index >= len(job["selected"]):
                        continue
                    values = [sensor.get_data(sensor.annotators[0])[0] for sensor in groups[i]]
                    if any(value is None for value in values):
                        raise RuntimeError("Missing RGB-D replay output")
                    rgb = self.reconstruct_rgb(as_numpy(values[0]), self.quality)
                    depth = as_numpy(values[1]).squeeze()
                    overview = Image.fromarray(as_numpy(values[2])[..., :3].astype(np.uint8))
                    valid = np.isfinite(depth) & (depth >= 0.2) & (depth <= 8)
                    if np.asarray(rgb).mean() < 20 or valid.mean() < 0.15:
                        raise RuntimeError("Invalid replay RGB-D frame")
                    encoded = np.zeros(depth.shape, dtype=np.uint16)
                    encoded[valid] = np.rint(depth[valid] * 1000).astype(np.uint16)
                    name = f"frame_{index:05d}.png"
                    rgb.save(job["output"] / "rgb" / name)
                    Image.fromarray(encoded).save(job["output"] / "depth_mm" / name)
                    overview.save(job["output"] / "third_person" / name)
                    row = job["trace"][job["selected"][index]]
                    obs = job["observations"][min(int(round(row[1] * 5)), len(job["observations"]) - 1)]
                    job["frames"].append(
                        {
                            "index": index,
                            "physics_step": int(row[0]),
                            "time_s": float(row[1]),
                            "position_m": row[2:5].tolist(),
                            "orientation_wxyz": row[5:9].tolist(),
                            "command_vw": row[-2:].tolist(),
                            "phase": obs["phase"],
                            "target_visible": obs["target_visible"],
                            "target_pixels_oracle_320": obs["target_pixels"],
                            "distance_to_goal_m": float(
                                np.linalg.norm(row[2:4] - job["report"]["task"]["target"]["goal_xy"])
                            ),
                            "valid_depth_fraction": float(valid.mean()),
                        }
                    )
                    rendered += 1
                if index % 5 == 0:
                    self.publish(
                        phase="rgbd_replay",
                        concurrency=concurrency,
                        destination=str(destination),
                        wave=first // concurrency,
                        frame=index,
                        total=max(len(j["selected"]) for j in jobs),
                        rendered_rgbd_samples=rendered,
                    )
            measured += time.perf_counter() - measured_start
            for job in jobs:
                (job["output"] / "frames.jsonl").write_text("".join(json.dumps(v) + "\n" for v in job["frames"]))
                episode = dict(job["report"])
                episode.update(
                    source_physical_episode=str(job["source"]),
                    frames=len(job["frames"]),
                    observation_hz=2.5 if not benchmark else None,
                    render_profile=self.quality,
                    render_provenance="Replay of physically executed wheel-driven trajectory; no new trial",
                    production_training_data=False,
                )
                write_json(job["output"] / "episode.json", episode)
                if not benchmark:
                    import shutil

                    shutil.copy2(job["source"] / "trajectory.npz", job["output"] / "trajectory.npz")
                write_json(job["output"] / "render_ready.json", {"ready": True, "frames": len(job["frames"])})
                per_episode.append({"id": episode["id"], "frames": len(job["frames"]), "directory": str(job["output"])})
        report = {
            "concurrency": concurrency,
            "samples": rendered,
            "measured_wall_s": measured,
            "rgbd_samples_per_second": rendered / measured,
            "environment_setup_wall_s": setup,
            "total_wall_s": time.perf_counter() - start,
            "profile": self.quality,
            "modalities": ["RGB 640x480 from 2560x1920", "native depth 640x480", "overview 640x480"],
            "scope": "Pose replay, rendering, readback, reconstruction and all three PNG writes; excludes physics",
            "benchmark": benchmark,
            "episodes": per_episode,
        }
        write_json(destination / "render_report.json", report)
        self.clear_sensors()
        return report


async def smoke(workspace: str, batch: str) -> dict:
    """Exercise a full physical task before starting the whole comparison."""
    pilot = ParallelPilot(workspace, batch)
    try:
        result = await pilot.record_physics(1, limit=1)
        pilot.publish(phase="physics_smoke_complete", result=result)
        return result
    except Exception:
        pilot.publish(phase="error", traceback=traceback.format_exc())
        raise
    finally:
        pilot.clear_sensors()
        pilot.timeline.pause()
        pilot.timeline.commit()
        pilot.timeline.set_auto_update(True)
