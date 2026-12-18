"""Independent CPU contact controls. The fixtures are placed at reset, without a policy."""

import argparse
import gzip
import json
from pathlib import Path
import sys

BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH / "runtime"))
from scene import FRAME, FRIDGE, KITCHEN, PROPS, compose, convex_round_colliders, pose


def execute(args, sim_utils, cfg):
    import numpy as np
    import omni.usd
    from pxr import Gf, PhysxSchema, PhysicsSchemaTools, UsdGeom, UsdPhysics
    from isaaclab.assets import RigidObjectCfg
    from isaaclab.utils import instantiate
    from omni.physx import get_physx_simulation_interface
    from evidence import ActiveContacts

    ctx = omni.usd.get_context()
    if not ctx.open_stage(str(KITCHEN)):
        raise RuntimeError("cannot open kitchen")
    stage = ctx.get_stage()
    dock = {"position_m": [1.6, 3.05, 0.0], "yaw_deg": 180}
    loc = {
        "Cup_A1": [0.92, 3.34, 0.68],
        "Cup_A2": [0.87, 3.550, 0.68],
        "CalRim": [0.642, 3.25, 0.816],
        "CalHandle": [1.8131, 1.017, 1.120],
        "CalPanel": [1.65, 0.937, 1.343],
        "CalGap": [2.8, 3.0, 0.512],
        "CalLoaded": [2.96, 3.0, 0.512],
    }
    compose(
        stage,
        dock,
        objects={
            n: {"position_m": v, "orientation_xyzw": [0, 0, 0, 1]}
            for n, v in loc.items()
            if n in ("Cup_A1", "Cup_A2")
        },
    )
    rim = UsdGeom.Xform.Define(stage, PROPS + "/CalRim").GetPrim()
    rim.GetReferences().AddInternalReference(PROPS + "/Cup_A1")
    pose(rim, loc["CalRim"], [0, 0, 0, 1])
    # Two small gravity-driven contacts locate the actual raised bar vs panel colliders.
    for name in ["CalHandle", "CalPanel"]:
        p = UsdGeom.Xform.Define(stage, PROPS + "/" + name).GetPrim()
        sphere = UsdGeom.Sphere.Define(stage, p.GetPath().AppendChild("Body"))
        sphere.CreateRadiusAttr(0.007)
        UsdPhysics.CollisionAPI.Apply(sphere.GetPrim())
        UsdPhysics.RigidBodyAPI.Apply(p)
        UsdPhysics.MassAPI.Apply(p).CreateMassAttr(0.001)
        pose(p, loc[name], [0, 0, 0, 1])
        if name == "CalHandle":
            PhysxSchema.PhysxRigidBodyAPI.Apply(p).CreateDisableGravityAttr(True)
    for name in ("CalGap", "CalLoaded"):
        x, y, z = loc[name]
        floor = UsdGeom.Cube.Define(stage, FRAME + "/" + name + "Pedestal")
        floor.CreateSizeAttr(1.0)
        floor.AddTranslateOp().Set((x, y, 0.49))
        floor.AddScaleOp().Set((0.12, 0.12, 0.02))
        UsdPhysics.CollisionAPI.Apply(floor.GetPrim())
        root = UsdGeom.Xform.Define(stage, PROPS + "/" + name).GetPrim()
        probe = UsdGeom.Cube.Define(stage, root.GetPath().AppendChild("Body"))
        probe.CreateSizeAttr(0.02)
        UsdPhysics.CollisionAPI.Apply(probe.GetPrim())
        UsdPhysics.RigidBodyAPI.Apply(root)
        PhysxSchema.PhysxRigidBodyAPI.Apply(root).CreateDisableGravityAttr(name == "CalGap")
        UsdPhysics.MassAPI.Apply(root).CreateMassAttr(0.1)
        pose(root, [x, y, z], [0, 0, 0, 1])
    convex_round_colliders(stage)
    for name in loc:
        PhysxSchema.PhysxContactReportAPI.Apply(
            stage.GetPrimAtPath(PROPS + "/" + name)
        ).CreateThresholdAttr(0)
    sim = sim_utils.SimulationContext(cfg)
    handles = {n: instantiate(RigidObjectCfg(prim_path=PROPS + "/" + n, spawn=None)) for n in loc}
    frame = json.loads((BENCH.parent / "kitchen_design_v1/layout.json").read_text())["coordinate_frame"]
    stream = ActiveContacts(frame["origin_world_m"], frame["ex"], frame["ey"])
    import carb

    carb.settings.get_settings().set_bool("/physics/disableContactProcessing", False)
    stage_id = int(ctx.get_stage_id())
    errors = []

    def receive(headers, data, *args):
        try:
            stream.ingest(headers, data, lambda v: str(PhysicsSchemaTools.intToSdfPath(v)), stage_id)
        except Exception as e:
            errors.append(str(e))

    sub = get_physx_simulation_interface().subscribe_contact_report_events(receive)
    sim.reset()
    # A one-time velocity initialization presses a free 7 mm probe into the bar
    # along the cabinet front normal. The passive hinge is free throughout.
    import torch

    v = np.r_[-0.45 * np.array(frame["ey"]), [0.0, 0.0, 0.0]]
    handles["CalHandle"].write_root_link_velocity_to_sim(torch.tensor(v[None, :], dtype=torch.float32))
    inv = UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(FRAME)).GetInverse()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    with gzip.open(out / "contacts.jsonl.gz", "wt") as log:
        for tick in range(181):
            if tick:
                sim.step(render=False)
                for b in handles.values():
                    b.update(cfg.dt)
            states = {}
            for n, b in handles.items():
                xyz = b.data.root_link_pos_w.torch[0].cpu().tolist()
                states[n] = {
                    "xyz": list(inv.Transform(Gf.Vec3d(*xyz))),
                    "world_quat_xyzw": b.data.root_link_quat_w.torch[0].cpu().tolist(),
                    "speed_m_s": float(
                        np.linalg.norm(b.data.root_link_lin_vel_w.torch[0].cpu().numpy())
                    ),
                }
            log.write(
                json.dumps(
                    {"tick": tick, "objects": states, "contacts": stream.snapshot()},
                    separators=(",", ":"),
                    allow_nan=False,
                )
                + "\n"
            )
    if hasattr(sub, "unsubscribe"):
        sub.unsubscribe()
    receipt = {
        "kind": "calibration_fixture",
        "physics": "cpu",
        "hz": 60,
        "ticks": 181,
        "initial_kitchen_xyz": loc,
        "terminal_state": states,
        "events": stream.events,
        "callback_errors": errors,
    }
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2))
    if errors or not stream.headers:
        raise RuntimeError((errors, stream.events))
    print("FIXTURE", json.dumps(states), flush=True)


if __name__ == "__main__":
    from isaaclab.app import add_launcher_args, launch_simulation

    p = argparse.ArgumentParser()
    add_launcher_args(p)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.headless = True
    args.enable_cameras = False
    from isaaclab_physx.physics import PhysxCfg
    import isaaclab.sim as su

    cfg = su.SimulationCfg(
        dt=1 / 60,
        device="cpu",
        physics=PhysxCfg(solver_type=1),
        physics_prim_path="/World/BenchmarkPhysics",
        render_interval=12,
        enable_scene_query_support=True,
    )
    with launch_simulation(cfg, args):
        execute(args, su, cfg)
