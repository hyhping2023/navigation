"""Render fixed camera views of a kitchen inspection pose with Isaac Sim RTX."""
import json
from pathlib import Path

import numpy as np


def render(scene: Path, output: Path, views: dict, width=1120, height=720) -> None:
    from isaaclab.app import add_launcher_args, launch_simulation
    import argparse

    parser = argparse.ArgumentParser()
    add_launcher_args(parser)
    args = parser.parse_args()
    args.headless = True
    args.enable_cameras = True

    import torch
    import isaaclab.sim as sim_utils
    from isaaclab.sensors.camera import CameraCfg
    from isaaclab.utils import instantiate
    from isaaclab_physx.physics import PhysxCfg
    from isaaclab_physx.renderers import IsaacRtxRendererCfg

    device = args.device or "cuda:0"
    cfg = sim_utils.SimulationCfg(dt=1.0 / 60.0, device=device, physics=PhysxCfg())

    output.mkdir(parents=True, exist_ok=True)

    with launch_simulation(cfg, args):
        sim = sim_utils.SimulationContext(cfg)

        # Attach the scene FIRST, then strip physics in the session layer; the
        # traversal must see the composed scene to remove its schemas.
        sim.stage.GetRootLayer().subLayerPaths.append(str(scene.resolve()))

        # Render-only: freeze physics in the session layer.
        from pxr import UsdPhysics

        sim.stage.SetEditTarget(sim.stage.GetSessionLayer())
        physics_apis = (
            UsdPhysics.RigidBodyAPI,
            UsdPhysics.CollisionAPI,
            UsdPhysics.MeshCollisionAPI,
            UsdPhysics.ArticulationRootAPI,
            UsdPhysics.MassAPI,
        )
        for prim in sim.stage.Traverse():
            # The classroom scene ships its own PhysicsScene; the simulation
            # context owns /physicsScene. Two active scenes crash PhysX.
            if prim.IsA(UsdPhysics.Scene) and str(prim.GetPath()) != "/physicsScene":
                prim.SetActive(False)
            # Render-only: remove every physics schema so PhysX has an empty
            # world. Geometry and materials are untouched.
            for api in physics_apis:
                if prim.HasAPI(api):
                    prim.RemoveAPI(api)
            if prim.IsA(UsdPhysics.Joint):
                prim.SetActive(False)

        # Preview-only fill light; the scene layers are untouched.
        preview_light = sim_utils.DistantLightCfg(intensity=2200.0)
        preview_light.func("/World/PreviewLight", preview_light)

        import carb

        settings = carb.settings.get_settings()
        settings.set_bool("/rtx/sdg/force/disableColorRender", False)
        for key, value in [
            ("/rtx/rendermode", "RealTimePathTracing"),
            ("/rtx/post/tonemap/op", 4),
            ("/rtx/post/tonemap/filmIso", 200),
            ("/rtx/post/aa/op", 0),
            ("/rtx/rtpt/maxBounces", 4),
            ("/rtx/reflections/enabled", True),
            ("/rtx/indirectDiffuse/enabled", True),
        ]:
            settings.set(key, value)

        camera_cfg = CameraCfg(
            prim_path="/World/PreviewCamera",
            update_period=0,
            height=height,
            width=width,
            data_types=["rgb"],
            renderer_cfg=IsaacRtxRendererCfg(),
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=16.0,
                horizontal_aperture=20.955,
                clipping_range=(0.05, 100.0),
            ),
        )
        camera = instantiate(camera_cfg)
        sim.reset()

        # Imported after Kit startup: importing PIL before launch_simulation
        # loads a system imaging stack that conflicts with PhysX on this box.
        from PIL import Image

        from isaaclab_physx.renderers.isaac_rtx_renderer_utils import (
            ensure_isaac_rtx_render_update,
        )

        receipt = {
            "scene": str(scene),
            "device": device,
            "resolution": [width, height],
            "views": {},
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }
        for name, (eye, target) in views.items():
            camera.set_world_poses_from_view(
                torch.tensor([eye], device=device, dtype=torch.float32),
                torch.tensor([target], device=device, dtype=torch.float32),
            )
            # Warm up the path tracer, then capture.
            for _ in range(6):
                sim.render()
                ensure_isaac_rtx_render_update(force=True)
                camera.update(1.0 / 60.0, force_recompute=True)
            camera.update(1.0 / 60.0, force_recompute=True)
            rgb = camera.data.output["rgb"].torch[0].cpu().numpy()[..., :3].copy()
            path = output / f"{name}.png"
            Image.fromarray(rgb.astype(np.uint8)).save(path)
            receipt["views"][name] = {
                "eye": list(eye),
                "target": list(target),
                "png": str(path),
                "mean_rgb": [float(x) for x in rgb.reshape(-1, 3).mean(axis=0)],
                "std_rgb": float(rgb[..., :3].std()),
            }
            print("rendered", name, path, flush=True)

        (output / "render_receipt.json").write_text(
            json.dumps(receipt, indent=2) + "\n"
        )
        print("RENDER_OK", json.dumps(receipt, indent=2), flush=True)
