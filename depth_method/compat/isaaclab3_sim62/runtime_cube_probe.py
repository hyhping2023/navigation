import argparse
import importlib.metadata as metadata
import json
import subprocess
from pathlib import Path
import numpy as np
import torch
from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
add_launcher_args(parser)
args = parser.parse_args()
args.headless = True
args.enable_cameras = True
import isaaclab.sim as sim_utils
from isaaclab.sensors.camera import CameraCfg
from isaaclab.utils import instantiate
from isaaclab_physx.physics import PhysxCfg
from isaaclab_physx.renderers import IsaacRtxRendererCfg

release = subprocess.check_output(
    ["git", "-C", "/home/ubuntu/IsaacLab", "describe", "--tags", "--exact-match"], text=True
).strip()
assert release == "v3.0.0", release
assert metadata.version("isaacsim") == "6.2.0.0"
assert torch.cuda.is_available()
v = torch.arange(16, device="cuda:0", dtype=torch.float32)
assert float((v * v).sum().item()) == 1240.0
cfg = sim_utils.SimulationCfg(dt=1.0 / 60.0, device="cuda:0", physics=PhysxCfg())
with launch_simulation(cfg, args):
    sim = sim_utils.SimulationContext(cfg)
    cube = sim_utils.CuboidCfg(
        size=(1.0, 1.0, 1.0),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.2, 0.1)),
    )
    cube.func("/World/InstallCube", cube, translation=(0.0, 0.0, 0.5))
    light = sim_utils.DistantLightCfg(intensity=3000.0)
    light.func("/World/InstallLight", light)
    camera_cfg = CameraCfg(
        prim_path="/World/InstallCamera",
        update_period=0,
        height=64,
        width=64,
        data_types=["rgb", "distance_to_image_plane"],
        renderer_cfg=IsaacRtxRendererCfg(),
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0, horizontal_aperture=20.955, clipping_range=(0.1, 100.0)
        ),
    )
    camera = instantiate(camera_cfg)
    sim.reset()
    camera.set_world_poses_from_view(
        torch.tensor([[3.0, 3.0, 3.0]], device="cuda:0"),
        torch.tensor([[0.0, 0.0, 0.5]], device="cuda:0"),
    )
    for _ in range(40):
        sim.step()
        camera.update(dt=sim.get_physics_dt())
    pixels = camera.data.output["rgb"].torch[0].cpu().numpy()
    depth = camera.data.output["distance_to_image_plane"].torch[0].cpu().numpy()
    assert pixels.shape[:2] == (64, 64), pixels.shape
    assert pixels.size > 0 and np.isfinite(pixels).all()
    assert float(pixels[..., :3].std()) > 0.0
    valid_depth = np.isfinite(depth) & (depth > 0.1) & (depth < 50.0)
    assert int(valid_depth.sum()) > 0, "No finite foreground depth"
    assert sim.get_physics_step_count() >= 40
    import omni.kit.app
    app = omni.kit.app.get_app()
    assert app.is_running()
    result = {
        "isaaclab_release": release,
        "isaaclab_core": metadata.version("isaaclab"),
        "isaacsim": metadata.version("isaacsim"),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "physics_backend": type(cfg.physics).__name__,
        "simulation_steps": sim.get_physics_step_count(),
        "simulation_time": sim.get_physics_step_count() * sim.get_physics_dt(),
        "rgb_shape": list(pixels.shape),
        "rgb_std": float(pixels[..., :3].std()),
        "depth_shape": list(depth.shape),
        "valid_foreground_depth_pixels": int(valid_depth.sum()),
        "foreground_depth_min_m": float(depth[valid_depth].min()),
        "kit_running": app.is_running(),
        "navigation_runs": 0,
        "training_runs": 0,
    }
    np.save(Path(__file__).with_name("smoke_rgb.npy"), pixels)
    np.save(Path(__file__).with_name("smoke_depth.npy"), depth)
    Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
    print("INSTALL_SMOKE_OK", json.dumps(result), flush=True)
