"""Run inside Kit via --exec. Actual PhysX stepping drives the fridge door."""
import asyncio
import json
import math
import os
from pathlib import Path
import traceback


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2)+"\n")


async def run():
    import carb
    import omni.kit.app
    import omni.physx
    import omni.timeline
    import omni.usd
    from isaacsim.core.experimental.prims import Articulation
    from isaacsim.core.simulation_manager import SimulationManager
    from omni.kit.viewport.utility import get_active_viewport, capture_viewport_to_file
    from pxr import Gf, PhysicsSchemaTools, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdUtils
    import numpy as np

    output = Path(os.environ["CLASSROOM_OUTPUT"])
    scene_path = Path(os.environ["CLASSROOM_SCENE"])
    app = omni.kit.app.get_app()
    settings = carb.settings.get_settings()
    try:
        for _ in range(30):
            await app.next_update_async()
        write(output / "progress.json", {"status": "loading_scene"})
        timeline = omni.timeline.get_timeline_interface()
        timeline.stop()
        timeline.commit()
        context = omni.usd.get_context()
        ok, error = await context.open_stage_async(str(scene_path))
        if not ok:
            raise RuntimeError(error)
        stage = context.get_stage()
        stage.SetEditTarget(stage.GetSessionLayer())
        errors = [str(e) for e in stage.GetCompositionErrors()]
        if errors:
            raise RuntimeError(errors)
        snapshot = Sdf.Layer.CreateAnonymous()
        snapshot.TransferContent(stage.GetRootLayer())
        def snapshot_asset(path):
            candidate = (scene_path.parent / path).resolve()
            return os.path.relpath(candidate, output) if candidate.is_file() else path
        UsdUtils.ModifyAssetPaths(snapshot, snapshot_asset)
        snapshot.Export(str(output / "classroom_snapshot.usda"))
        settings.set("/rtx/rendermode", "RealTimePathTracing")
        settings.set("/rtx/post/tonemap/op", 4)
        settings.set("/rtx/post/tonemap/filmIso", 200)
        settings.set("/rtx/rtpt/maxBounces", 4)
        settings.set("/rtx/post/aa/op", 3)
        settings.set("/rtx/post/dlss/execMode", 2)
        settings.set("/app/runLoops/main/rateLimitEnabled", False)
        settings.set("/physics/updateToUsd", True)
        physics = PhysxSchema.PhysxSceneAPI.Apply(stage.GetPrimAtPath("/World/PhysicsScene"))
        physics.CreateTimeStepsPerSecondAttr(120)
        physics.CreateEnableGPUDynamicsAttr(False)
        physics.CreateEnableCCDAttr(True)
        root_path = "/World/Workstations/MiniFridge/Asset"
        door_path = root_path + "/door"
        body_path = root_path + "/body"
        PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(door_path)).CreateThresholdAttr(0.)
        PhysxSchema.PhysxRigidBodyAPI.Apply(stage.GetPrimAtPath(door_path)).CreateEnableCCDAttr(True)
        view = get_active_viewport()
        view.fill_frame = True
        view.camera_path = "/World/Cameras/Classroom"
        view.texture_resolution = (1600, 1000)
        for _ in range(120):
            await app.next_update_async()

        async def capture(camera_name, path, warmup=24):
            view.camera_path = f"/World/Cameras/{camera_name}"
            for _ in range(warmup):
                await app.next_update_async()
            request = capture_viewport_to_file(view, str(path))
            await request.wait_for_result()
            for _ in range(240):
                if path.exists() and path.stat().st_size > 0:
                    break
                await app.next_update_async()
                await asyncio.sleep(.01)
            if not path.exists():
                raise RuntimeError(f"Capture failed: {path}")

        write(output / "progress.json", {"status": "capturing_room"})
        await capture("Classroom", output / "classroom_closed.png", 80)
        await capture("Overview", output / "overview.png", 40)
        await capture("Workstations", output / "workstations_closed.png", 40)
        await capture("Sink", output / "sink_stand.png", 40)
        SimulationManager.setup_simulation(dt=1/120, device="cpu")
        SimulationManager.enable_fabric(True)
        timeline.set_auto_update(False)
        timeline.play()
        timeline.commit()
        await app.next_update_async()
        fridge = Articulation(root_path)
        SimulationManager.initialize_physics()
        indices = fridge.get_dof_indices(["door_hinge"])
        initial_base = fridge.get_world_poses()[0].numpy()[0].copy()
        contacts = []
        simulation_time = 0.
        def on_contacts(headers, data):
            for header in headers:
                paths = [str(PhysicsSchemaTools.intToSdfPath(header.actor0)), str(PhysicsSchemaTools.intToSdfPath(header.actor1))]
                if door_path in paths and any(not p.startswith(root_path) for p in paths):
                    contacts.append({"sim_time_s": simulation_time, "actors": paths})
        subscription = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(on_contacts)
        for _ in range(120):
            SimulationManager.step(update_fabric=True)
        frames = output / "door_frames"
        frames.mkdir()
        rows = []
        write(output / "progress.json", {"status": "simulating_fridge", "frames": 0})
        view.camera_path = "/World/Cameras/Fridge"
        for _ in range(50):
            await app.next_update_async()
        # Hold closed, open smoothly to 90 degrees, hold, and close again.
        # Stepping is explicit; renderer updates never advance physical time.
        for frame in range(91):
            t = frame / 10.
            if t < .7:
                target = 0.
            elif t < 3.2:
                u = (t-.7)/2.5
                target = 90.*(u*u*(3.-2.*u))
            elif t < 5.4:
                target = 90.
            elif t < 7.9:
                u = (t-5.4)/2.5
                target = 90.*(1.-u*u*(3.-2.*u))
            else:
                target = 0.
            fridge.set_dof_position_targets([[math.radians(target)]], dof_indices=indices)
            for _ in range(12):
                SimulationManager.step(update_fabric=True)
                simulation_time += 1/120
            angle = float(fridge.get_dof_positions(dof_indices=indices).numpy()[0, 0]) * 180/math.pi
            base = fridge.get_world_poses()[0].numpy()[0]
            drift = float(np.linalg.norm(base-initial_base))
            rows.append({"frame": frame, "sim_time_s": simulation_time, "target_deg": target,
                         "actual_deg": angle, "base_drift_m": drift})
            await capture("Fridge", frames / f"frame_{frame:04d}.png", 2)
            if frame == 49:
                await capture("Fridge", output / "fridge_open.png", 35)
                await capture("Workstations", output / "workstations_open.png", 35)
                await capture("Classroom", output / "classroom_open.png", 35)
                await capture("Fridge", output / "fridge_open.png", 12)
            if frame % 10 == 0:
                write(output / "progress.json", {"status": "simulating_fridge", "frames": frame+1,
                                                 "angle_deg": angle})
        await capture("Fridge", output / "fridge_closed.png", 25)
        write(output / "door_trajectory.json", rows)
        query = omni.physx.get_physx_scene_query_interface()
        floor = query.raycast_closest((3.6, 2.0, 1.0), (0, 0, -1), 2.)
        held_open = [r["actual_deg"] for r in rows if 4.5 <= r["sim_time_s"] <= 5.3]
        final_closed = rows[-1]["actual_deg"]
        report = {
            "status": "complete", "simulator": "Isaac Sim 6.1.0-rc.26 / PhysX",
            "scene": str(scene_path), "room_size_m": [8, 6, 3], "student_desks": 6,
            "worktables": 2, "composition_errors": errors,
            "physics_hz": 120, "simulated_duration_s": simulation_time,
            "capture_fps": 10, "frame_count": len(rows),
            "maximum_actual_open_deg": max(r["actual_deg"] for r in rows),
            "held_open_min_deg": min(held_open), "held_open_max_deg": max(held_open),
            "final_closed_deg": final_closed,
            "maximum_base_drift_m": max(r["base_drift_m"] for r in rows),
            "external_door_contacts": contacts,
            "floor_probe": {k: str(v) for k, v in floor.items()},
            "checks": {"door_opens": min(held_open)>85, "door_closes": abs(final_closed)<2,
                       "base_stable": max(r["base_drift_m"] for r in rows)<.002,
                       "no_reported_door_external_contacts": not contacts,
                       "floor_supported": bool(floor.get("hit"))},
            "scope": "Scene assembly and motor-driven fridge demo; no robot manipulation or navigation evaluation",
            "timing": "Explicit physics stepping; rendering pauses physics. No real-time control claim.",
        }
        write(output / "simulation_result.json", report)
        write(output / "progress.json", {"status": "complete"})
        print("CLASSROOM_PREVIEW_COMPLETE", json.dumps(report), flush=True)
        timeline.stop()
        timeline.set_auto_update(True)
        subscription = None
        for _ in range(5):
            await app.next_update_async()
    except Exception:
        error = {"status": "error", "traceback": traceback.format_exc()}
        write(output / "error.json", error)
        print(error["traceback"], flush=True)
    finally:
        app.post_quit()


if __name__ == "__main__":
    _classroom_preview_task = asyncio.ensure_future(run())
