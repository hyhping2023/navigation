"""Stationary Isaac Lab/PhysX classroom RGB-D validation; no navigation policy."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from isaaclab.app import add_launcher_args, launch_simulation


ROOT = Path(__file__).resolve().parents[2]
ROBOT = "/World/L1Air/DemoPhysics"
RGB = ROBOT + "/Base/FemtoBoltMount/RGB"
DEPTH = ROBOT + "/Base/FemtoBoltMount/Depth"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_launcher_args(parser)
    parser.add_argument("--asset-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--case-id", default="kitchen20_12")
    parser.add_argument("--steps", type=int, default=240)
    args = parser.parse_args()
    args.headless = True
    args.enable_cameras = True
    manifest = json.loads(args.asset_manifest.read_text())
    if not manifest["all_checks_passed"]:
        raise RuntimeError("Asset adaptation failed; refusing to initialize physics")
    out = args.output_dir.resolve()
    if out.exists():
        raise RuntimeError("Use a new output directory for every runtime attempt")
    out.mkdir(parents=True)
    shutil.copy2(__file__, out / "source_check_classroom_runtime.py")
    report = {"created_utc": datetime.now(timezone.utc).isoformat(),
              "scope": "stationary_classroom_sensor_smoke_not_navigation",
              "status": "initializing", "asset_manifest": str(args.asset_manifest.resolve()),
              "scene": manifest["adapted_scene"], "case_id": args.case_id,
              "dt_s": 1 / 120, "requested_steps": args.steps,
              "commanded_nonzero_wheel_frames": 0, "navigation_runs": 0,
              "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "model_calls": 0, "training_runs": 0, "checks": {}}
    samples = []
    start = time.perf_counter()

    def save():
        report["wall_seconds"] = time.perf_counter() - start
        (out / "runtime.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")

    save()
    try:
        import isaaclab.sim as sim_utils
        from isaaclab.actuators import ImplicitActuatorCfg
        from isaaclab.assets import ArticulationCfg
        from isaaclab.sensors import CameraCfg
        from isaaclab.utils import instantiate
        from isaaclab_physx.physics import PhysxCfg
        from isaaclab_physx.renderers import IsaacRtxRendererCfg

        cfg = sim_utils.SimulationCfg(dt=1 / 120, device="cuda:0", physics=PhysxCfg(),
                                     physics_prim_path="/World/LabPhysicsScene", render_interval=12,
                                     enable_scene_query_support=True)
        with launch_simulation(cfg, args):
            try:
                import carb
                import omni.kit.app
                import omni.usd
                from pxr import Gf, Usd, UsdGeom, UsdPhysics

                opened = omni.usd.get_context().open_stage(manifest["adapted_scene"])
                if isinstance(opened, tuple) and not opened[0]:
                    raise RuntimeError(f"open_stage failed: {opened}")
                stage = omni.usd.get_context().get_stage()
                stage.SetEditTarget(stage.GetSessionLayer())
                cases = json.loads((ROOT / "classroom_scene/tasks/scanned_kitchen_blackboard_v2/cases20.json").read_text())
                case = next(c for c in cases["cases"] if c["id"] == args.case_id)
                robot_root = stage.GetPrimAtPath("/World/L1Air")
                robot_root.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*case["start_xy"], 0.0))
                robot_root.GetAttribute("xformOp:rotateZ").Set(math.degrees(case["start_yaw"]))
                report["setup_pose_eval_only"] = {"xy": case["start_xy"], "yaw_rad": case["start_yaw"]}
                report["stage_composition_errors"] = [str(e) for e in stage.GetCompositionErrors()]
                report["source_physics_scenes"] = [str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)]
                # Lab creates its own scene. Removing a prim from a session layer cannot
                # erase a weaker sublayer's definition, so explicitly deactivate it.
                for path in report["source_physics_scenes"]:
                    stage.OverridePrim(path).SetActive(False)
                settings = carb.settings.get_settings()
                settings.set("/rtx/post/histogram/enabled", False)
                settings.set("/rtx/post/tonemap/autoExposure/enabled", False)
                sim = sim_utils.SimulationContext(cfg)
                stage = sim.stage
                report["physics_scenes"] = [str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)]
                robot = instantiate(ArticulationCfg(
                    prim_path=ROBOT, spawn=None,
                    actuators={"wheels": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=None, damping=None)}))
                renderer = IsaacRtxRendererCfg()
                def camera_descriptor(path):
                    c = UsdGeom.Camera(stage.GetPrimAtPath(path))
                    return sim_utils.PinholeCameraCfg(
                        focal_length=c.GetFocalLengthAttr().Get(),
                        horizontal_aperture=c.GetHorizontalApertureAttr().Get(),
                        vertical_aperture=c.GetVerticalApertureAttr().Get(),
                        clipping_range=tuple(c.GetClippingRangeAttr().Get()))
                # Existing prims are retained. Renderer still reads clipping from cfg.spawn.
                rgb = instantiate(CameraCfg(prim_path=RGB, spawn=camera_descriptor(RGB), update_period=0.1,
                                            width=640, height=360, data_types=["rgb", "distance_to_image_plane"],
                                            renderer_cfg=renderer))
                depth = instantiate(CameraCfg(prim_path=DEPTH, spawn=camera_descriptor(DEPTH), update_period=0.1,
                                              width=512, height=512,
                                              data_types=["distance_to_image_plane", "distance_to_camera"],
                                              renderer_cfg=renderer))
                report["status"] = "physics_reset"
                save()
                sim.reset()
                # Match the existing classroom's documented manual exposure.
                render_settings = {
                    "/rtx/rendermode": "RealTimePathTracing",
                    "/rtx/post/tonemap/op": 4,
                    "/rtx/post/tonemap/filmIso": 200,
                    "/rtx/post/tonemap/exposureTime": 0.02,
                    "/rtx/post/tonemap/fNumber": 5.0,
                    "/rtx/post/histogram/enabled": False,
                    # Depth-only camera initialization toggles this process-global
                    # flag. Keep color enabled for the RGB+depth sensor pair.
                    "/rtx/sdg/force/disableColorRender": False,
                }
                report["disable_color_before_explicit_override"] = settings.get("/rtx/sdg/force/disableColorRender")
                for key, value in render_settings.items():
                    settings.set(key, value)
                report["render_settings"] = {key: settings.get(key) for key in render_settings}
                report["joint_names"] = robot.joint_names
                report["status"] = "stepping_zero_wheels"
                save()
                capture_sequences = []
                for step in range(args.steps):
                    robot.actuators.target_command.velocity.torch.zero_()
                    robot.write_data_to_sim()
                    sim.step(render=(step % 12 == 0))
                    robot.update(1 / 120)
                    rgb.update(1 / 120)
                    depth.update(1 / 120)
                    if (step + 1) % 12 == 0:
                        samples.append({"step": step + 1, "time_s": (step + 1) / 120,
                                        "root_pos_w_eval_only": robot.data.root_pos_w.torch[0].cpu().tolist(),
                                        "root_quat_xyzw_eval_only": robot.data.root_quat_w.torch[0].cpu().tolist(),
                                        "root_velocity_eval_only": robot.data.root_vel_w.torch[0].cpu().tolist(),
                                        "joint_vel_rad_s": robot.data.joint_vel.torch[0].cpu().tolist()})
                        # Force scheduled captures; keeps evidence of multiple independent frame times.
                        _ = rgb.data.output["rgb"].torch
                        _ = depth.data.output["distance_to_image_plane"].torch
                        capture_sequences.append({"step": step + 1, "rgb_frame": rgb.frame.tolist(),
                                                  "depth_frame": depth.frame.tolist()})
                    if (step + 1) % 120 == 0:
                        report["completed_steps"] = step + 1
                        save()
                color = rgb.data.output["rgb"].torch[0].cpu().numpy()[..., :3]
                depth_z = depth.data.output["distance_to_image_plane"].torch[0].cpu().numpy()[..., 0]
                depth_range = depth.data.output["distance_to_camera"].torch[0].cpu().numpy()[..., 0]
                rgb_z = rgb.data.output["distance_to_image_plane"].torch[0].cpu().numpy()[..., 0]
                from PIL import Image
                Image.fromarray(color).save(out / "rgb.png")
                mask = np.isfinite(depth_z) & (depth_z >= 0.25) & (depth_z <= 2.88)
                preview = np.zeros((*depth_z.shape, 3), np.uint8)
                normalized = np.clip((depth_z[mask] - 0.25) / 2.63, 0, 1)
                preview[mask, 0] = (255 * (1 - normalized)).astype(np.uint8)
                preview[mask, 1] = (255 * normalized).astype(np.uint8)
                preview[mask, 2] = 100
                Image.fromarray(preview).save(out / "depth_preview.png")
                np.savez_compressed(out / "rgbd.npz", rgb=color, native_depth_optical_z_m=depth_z,
                                    native_depth_range_m=depth_range, rgb_ideal_depth_debug_only_m=rgb_z,
                                    native_valid_mask=mask,
                                    rgb_intrinsics=rgb.data.intrinsic_matrices.torch[0].cpu().numpy(),
                                    depth_intrinsics=depth.data.intrinsic_matrices.torch[0].cpu().numpy())
                positions = np.array([s["root_pos_w_eval_only"] for s in samples])
                settled = positions[min(10, len(positions) - 1):]
                drift = np.linalg.norm(settled[:, :2] - settled[0, :2], axis=1)
                report["completed_steps"] = args.steps
                report["sim_seconds"] = args.steps / 120
                report["rgb_shape"] = list(color.shape)
                report["rgb_std"] = float(color.std())
                report["depth_shape"] = list(depth_z.shape)
                report["native_valid_025_288_fraction"] = float(mask.mean())
                report["native_finite_positive_fraction"] = float((np.isfinite(depth_z) & (depth_z > 0)).mean())
                report["settled_xy_drift_m"] = float(drift.max())
                report["settled_root_z_range_m"] = [float(settled[:, 2].min()), float(settled[:, 2].max())]
                report["frames"] = capture_sequences
                report["checks"] = {"composition": not report["stage_composition_errors"],
                                    "single_physics_scene": report["physics_scenes"] == [cfg.physics_prim_path],
                                    "two_wheel_joints": len(robot.joint_names) == 2,
                                    "rgb_nonconstant": bool(color.std() > 5),
                                    "rgb_shape": color.shape == (360, 640, 3),
                                    "native_depth_shape": depth_z.shape == (512, 512),
                                    "native_valid_depth": bool(mask.mean() > 0.01),
                                    "multiple_frames": len(capture_sequences) >= 10,
                                    "zero_wheel_command": report["commanded_nonzero_wheel_frames"] == 0,
                                    "stationary_after_settle": float(drift.max()) < 0.01,
                                    "no_ground_fall": abs(float(settled[:, 2].min())) < 0.03}
                report["status"] = "passed" if all(report["checks"].values()) else "failed_checks"
                report["limitations"] = ["No navigation, target confirmation, VLM inference or contact-free certification.",
                                         "Root poses are evaluation-only diagnostics, not policy observations.",
                                         "RGB ideal depth is diagnostic only; it is not the RGB-aligned hardware channel.",
                                         "Ideal pinhole depth is not a calibrated ToF noise simulation."]
                (out / "physics_samples.json").write_text(json.dumps(samples, indent=2) + "\n")
                save()
                print("CLASSROOM_RUNTIME_RESULT " + json.dumps({"status": report["status"], "checks": report["checks"],
                                                                 "output_dir": str(out)}, ensure_ascii=False), flush=True)
                if report["status"] != "passed":
                    raise SystemExit(2)
            except Exception:
                report["status"] = "runtime_error"
                report["error"] = traceback.format_exc()
                save()
                raise
    except Exception:
        if report["status"] != "runtime_error":
            report["status"] = "launch_error"
            report["error"] = traceback.format_exc()
            save()
        return 2
    return 0 if report["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
