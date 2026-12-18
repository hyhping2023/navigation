"""Isaac/PhysX asset and reset gates. No policy or demonstration collection."""
import argparse
import json
import os
from pathlib import Path

from scene import BENCH, FRAME, FRIDGE, KITCHEN, PROPS, compose

# These poses are deliberate test fixtures in the kitchen-layout frame.
CASES = {
    "tray": ([2.72, .77, 0], 180, ["Plate_A1", "Cup_A1"], {
        "Plate_A1": (2.00, .88, .862), "Cup_A1": (2.00, .88, .931)}),
    "shelf": ([1.99, 1.56, 0], -120, ["FridgeBottle_A", "FridgeBottle_B", "FridgeBox_A"], {}),
    "sink": ([1.52, 3.42, 0], 180, ["Cup_A1"], {"Cup_A1": (.87, 3.55, 1.13)}),
    "board": ([1.59, 2.14, 0], 180, ["Cucumber_B", "Carrot_B", "Knife_B", "Tomato_B"], {}),
}


def run(args, sim_utils, cfg):
    import numpy as np
    import omni.usd
    from pxr import Gf, UsdGeom, UsdLux
    from isaaclab.assets import RigidObjectCfg
    from isaaclab.utils import instantiate

    ctx = omni.usd.get_context()
    if not ctx.open_stage(str(KITCHEN.resolve())):
        raise RuntimeError("Cannot load kitchen")
    stage = ctx.get_stage()
    xyz, yaw, names, overrides = CASES[args.case]
    dock = {"position_m": xyz, "yaw_deg": yaw}
    objects = {name: {"position_m": pos, "orientation_xyzw": [0, 0, 0, 1]}
               for name, pos in overrides.items()}
    camera_prims = compose(stage, dock, objects=objects)
    from pxr import UsdPhysics
    # Diagnostic layer only: alternate static-collision subsets to locate warmup crashes.
    exclusions = {
        "original": (), "no-room": ("/World/ClassroomAxis",),
        "no-fridge": (FRIDGE,), "no-props": (PROPS,),
    }[args.isolation]
    for path in exclusions:
        if path in (PROPS, FRIDGE):
            stage.OverridePrim(path).SetActive(False)
        else:
            for prim in list(stage.Traverse()):
                if str(prim.GetPath()).startswith(path+"/") and prim.HasAPI(UsdPhysics.CollisionAPI):
                    UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False).Set(False)
    if args.round_collision == "mesh":
        from scene import convex_round_colliders
        converted = convex_round_colliders(stage)
        print("HULLS", converted, flush=True)
    if args.isolation == "no-props":
        names = []
    light = UsdLux.DomeLight.Define(stage, "/World/BenchmarkDome")
    light.CreateIntensityAttr(700.0)
    sim = sim_utils.SimulationContext(cfg)
    bodies = {name: instantiate(RigidObjectCfg(prim_path=PROPS + "/" + name, spawn=None))
              for name in names}
    from pxr import PhysxSchema
    physics = PhysxSchema.PhysxSceneAPI(stage.GetPrimAtPath(cfg.physics_prim_path))
    if args.broadphase:
        physics.CreateBroadphaseTypeAttr().Set(args.broadphase)
    print("WARMUP", sim.device, physics.GetBroadphaseTypeAttr().Get(),
          physics.GetEnableGPUDynamicsAttr().Get(), flush=True)
    import carb
    if args.round_collision == "custom":
        for key in ("collisionConeCustomGeometry", "collisionCylinderCustomGeometry"):
            carb.settings.get_settings().set_bool("/physics/"+key, True)
    if args.physx_threads is not None:
        carb.settings.get_settings().set_int("/persistent/physics/numThreads",args.physx_threads)
    if args.rgbd:
        from sensor import Femto
        rig = Femto(camera_prims)
    sim.reset()
    print("PHYSICS_RESET_OK", flush=True)
    inv = UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(FRAME)).GetInverse()
    samples = []
    for tick in range(121):
        if tick:
            sim.step(render=False)
            for item in bodies.values():
                item.update(cfg.dt)
        states = {}
        for name, item in bodies.items():
            p = item.data.root_link_pos_w.torch[0].cpu().tolist()
            states[name] = {
                "xyz": list(inv.Transform(Gf.Vec3d(*p))),
                "quat_world_xyzw": item.data.root_link_quat_w.torch[0].cpu().tolist(),
                "velocity_m_s": item.data.root_link_lin_vel_w.torch[0].cpu().tolist(),
            }
        samples.append({"tick": tick, "bodies": states})
    out = args.output
    (out / "physics.json").write_text(json.dumps(samples))
    if not names:
        (out / "receipt.json").write_text(json.dumps({"kind":"component_isolation",
            "isolation":args.isolation,"steps":120,"task_success":None}))
        return
    end = samples[-1]["bodies"]
    speed = max(np.linalg.norm(b["velocity_m_s"]) for b in end.values())
    if args.case == "tray":
        plate, cup = (np.array(end[k]["xyz"]) for k in names)
        geometry = bool(np.linalg.norm((cup-plate)[:2]) < .09 and abs((cup-plate)[2]-.06) < .012
                        and abs(plate[2]-.86) < .02)
    elif args.case == "sink":
        x, y, z = end["Cup_A1"]["xyz"]
        geometry = abs(x-.87) < .22 and abs(y-3.55) < .38 and .45 < z < .87
    else:
        geometry = all(np.linalg.norm(np.subtract(end[n]["xyz"],samples[0]["bodies"][n]["xyz"])) < .025
                       for n in names)
    receipt = {"kind": "fixture_settling", "isolation": args.isolation, "round_collision": args.round_collision, "case": args.case, "physics": "cpu", "steps":120,
               "renderer_gpu_uuid": os.environ["CUDA_VISIBLE_DEVICES"], "robot_present": False,
               "task_success": None, "final": end, "geometry_gate": bool(geometry),
               "max_final_speed": float(speed), "settling_gate": bool(geometry and speed < .02)}
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2))
    if args.rgbd:
        receipt["sensor"] = rig.save(rig.frames(sim,6),out)
        (out / "receipt.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt), flush=True)


def main():
    from isaaclab.app import add_launcher_args, launch_simulation
    parser = argparse.ArgumentParser()
    add_launcher_args(parser)
    parser.add_argument("--case", choices=sorted(CASES), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--round-collision",choices=["original","mesh","custom"],default="original")
    parser.add_argument("--physx-threads",type=int)
    parser.add_argument("--isolation", choices=["original","no-room","no-fridge","no-props"],default="original")
    parser.add_argument("--broadphase", choices=["SAP", "MBP"])
    parser.add_argument("--rgbd", action="store_true")
    args = parser.parse_args()
    args.headless = True
    args.enable_cameras = args.rgbd
    from isaaclab_physx.physics import PhysxCfg
    import isaaclab.sim as sim_utils
    cfg = sim_utils.SimulationCfg(dt=1/60, device="cpu", physics=PhysxCfg(solver_type=1),
                                  physics_prim_path="/World/BenchmarkPhysics", render_interval=12,
                                  enable_scene_query_support=True)
    with launch_simulation(cfg,args):
        run(args,sim_utils,cfg)


if __name__ == "__main__":
    main()
