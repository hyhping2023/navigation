"""CPU PhysX fixture for the cooking transducer; run with Isaac's Python.

python -m kitchen_eval.cooking_fixture --gpu 1 --out validation/cooking_fixture.json
This isolated fixture moves two kinematic test pads and stages produce and a pot.
It never supplies policy trials or robot success rates.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

from .cooking import CookingScene, KNOB, ITEMS, PIVOT, POT, STOVE, THRESHOLDS

ROOT = Path(__file__).resolve().parents[1]


def run(hz):
    import numpy as np
    from scipy.spatial.transform import Rotation
    import omni.physics.tensors as tensors
    import omni.usd
    from omni.physx import get_physx_simulation_interface
    from pxr import Gf, PhysxSchema, PhysicsSchemaTools, UsdGeom, UsdPhysics, UsdUtils

    ctx = omni.usd.get_context()
    ctx.new_stage()
    stage = ctx.get_stage()
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    ps = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    ps.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    ps.CreateGravityMagnitudeAttr(9.81)
    cfg = PhysxSchema.PhysxSceneAPI.Apply(ps.GetPrim())
    cfg.CreateEnableGPUDynamicsAttr(False)
    cfg.CreateBroadphaseTypeAttr("MBP")
    cfg.CreateTimeStepsPerSecondAttr(hz)
    def cube(path, xyz, dims):
        shape = UsdGeom.Cube.Define(stage, path)
        shape.CreateSizeAttr(1.)
        shape.AddTranslateOp().Set(Gf.Vec3d(*xyz))
        shape.AddScaleOp().Set(Gf.Vec3f(*dims))
        UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
        PhysxSchema.PhysxCollisionAPI.Apply(shape.GetPrim()).CreateContactOffsetAttr(.0006)
        return shape.GetPrim()
    cube("/World/Table", [0, 0, -.03], [1.6, 1.6, .06])
    left = "TomatoLeft"
    right = "TomatoRight"
    for name, asset, model, xyz in [
        ("Stove", "cookware", "Stove", (0, 0, .0003)),
        ("Pot", "cookware", "Pot", (-.046, .004, .1014)),
        (left, "produce", "Tomato", (-.046, .004, .108)),
        (right, "produce", "Tomato", (-.31, .18, .002)),
    ]:
        obj = UsdGeom.Xform.Define(stage, ITEMS + "/" + name)
        obj.GetPrim().GetReferences().AddReference(str(ROOT / f"assets/{asset}.usda"), "/Models/" + model)
        obj.AddTranslateOp().Set(Gf.Vec3d(*xyz))
    # Bolt the stove to the calibration bench so pad clamping cannot launch
    # a free-standing stove against the hard stops. The knob and pot remain passive.
    bolt = UsdPhysics.FixedJoint.Define(stage, "/World/BenchClamp")
    bolt.CreateBody1Rel().SetTargets([STOVE])
    bolt.CreateLocalPos0Attr(Gf.Vec3f(0, 0, .0003))
    pads = {}
    for sign, path in [(1, "/World/PadRight"), (-1, "/World/PadLeft")]:
        prim = cube(path, [PIVOT[0] + sign*.035, PIVOT[1]-.002, PIVOT[2]], [.006, .0055, .009])
        UsdPhysics.RigidBodyAPI.Apply(prim).CreateKinematicEnabledAttr(True)
        pads[sign] = path
    cook = CookingScene(stage, {left: ("tomato", "whole"), right: ("tomato", "whole")})
    PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(KNOB)).CreateThresholdAttr(0.)
    iface = get_physx_simulation_interface()
    stage_id = UsdUtils.StageCache.Get().Insert(stage).ToLongInt()
    pad_contacts = set()
    def contacts(headers, data):
        for h in headers:
            bodies = [str(PhysicsSchemaTools.intToSdfPath(i)) for i in (h.actor0, h.actor1)]
            if KNOB in bodies and any(v in bodies for v in pads.values()) and h.num_contact_data:
                pts = data[h.contact_data_offset:h.contact_data_offset+h.num_contact_data]
                if any(np.linalg.norm(p.impulse)>1e-9 for p in pts):
                    pad_contacts.update(v for v in bodies if v != KNOB)
    sub = iface.subscribe_contact_report_events(contacts)
    dt = 1/hz
    iface.attach_stage(stage_id)
    iface.simulate(dt, 0)
    iface.fetch_results()
    sim = tensors.create_simulation_view("numpy", stage_id=stage_id)
    assert sim.device_ordinal == -1
    cook.bind(sim)
    jaws = {s: sim.create_rigid_body_view(p) for s, p in pads.items()}
    indices = np.array([0], dtype=np.uint32)
    tick = 0
    records = {}
    sample = None
    def step():
        nonlocal tick, sample
        tick += 1
        iface.simulate(dt, tick*dt)
        iface.fetch_results()
        sample = cook.step(dt)
    def wait(seconds):
        for _ in range(round(seconds*hz)):
            step()
    def record(name):
        records[name] = sample
        print(f"{hz}Hz {name} {json.dumps(sample)}", flush=True)
    def place(name, xyz):
        view = cook.views[name]
        pose = view.get_transforms().copy()
        pose[0, :3] = xyz
        view.set_transforms(pose, indices)
        view.set_velocities(np.zeros((1,6), dtype=np.float32), indices)
    def turn(start, stop):
        # The independent pads clamp and sweep the original knob collider.
        # No command modifies the knob pose, torque, joint or cooking state.
        def target(angle, distance, forward=0.):
            r = Rotation.from_euler("y", angle, degrees=True)
            stove = cook.views["Stove"].get_transforms()[0]
            rot = Rotation.from_quat(stove[3:])
            for sign, view in jaws.items():
                shift = np.array(PIVOT) + r.apply([sign*distance, -.002-forward, 0.])
                pose = np.r_[stove[:3] + rot.apply(shift), (rot*r).as_quat()]
                view.set_kinematic_targets(np.array([pose], dtype=np.float32), indices)
            step()
        # Move completely in front of the panel before realigning the pads.
        for _ in range(5):
            target(start, .036, .035)
        for k in range(1, 1+round(.25*hz)):
            target(start, .036, .035*(1-k/round(.25*hz)))
        for k in range(1, 1+round(.4*hz)):
            target(start, .036+(.01945-.036)*k/round(.4*hz))
        angle = start
        direction = 1 if stop > start else -1
        for _ in range(3*hz):
            angle += direction * 38 / hz
            target(angle, .01945)
            actual = sample["angle_deg"]
            if (direction > 0 and actual >= 62) or (direction < 0 and actual <= 4):
                break
        for k in range(1, 1+round(.35*hz)):
            target(angle, .01945+(.036-.01945)*k/round(.35*hz))
        wait(.25)
    try:
        wait(.65)
        record("cold_loaded")
        place(left, [.30, .18, .003])
        wait(.6)
        turn(0, 76)
        record("on_empty")
        place(left, cook.views["Pot"].get_transforms()[0,:3] + [0, 0, .009])
        wait(2.)
        record("warming")
        turn(76, -4)
        record("interrupted")
        wait(1.)
        record("paused")
        turn(0, 76)
        wait(7.5)
        record("soft")
        soft_material = list(cook._skin[left].GetAttribute("inputs:diffuseColor").Get())
        wait(25.)
        record("overdone")
        gap = cook.views[left].get_transforms()[0,:3] - cook.views["Pot"].get_transforms()[0,:3]
        new_pot = np.array([.39, -.16, .002])
        place("Pot", new_pot)
        place(left, new_pot + gap)
        wait(.8)
        record("off_trivet")
        wait(.75)
        record("off_trivet_wait")
        turn(76, -4)
        record("shutoff")
        row = lambda phase: records[phase]["items"][left]
        dark = list(cook._skin[left].GetAttribute("inputs:diffuseColor").Get())
        checks = dict(
            cold_loaded=(not records["cold_loaded"]["stove_on"] and row("cold_loaded")["in_pot"] and
                         records["cold_loaded"]["pot_supported"] and row("cold_loaded")["dose_s"] == 0),
            contacts_turned_real_knob=(len(pad_contacts) == 2 and records["on_empty"]["angle_deg"] >= 45),
            empty_no_heat=(records["on_empty"]["stove_on"] and not row("on_empty")["in_pot"] and row("on_empty")["dose_s"] == 0),
            warming=row("warming")["state"] == "warming" and row("warming")["heating"],
            shutoff_pauses=(records["paused"]["off_after_heat"] and row("interrupted")["dose_s"] == row("paused")["dose_s"]),
            soft_while_seated=row("soft")["heating"] and row("soft")["state"] == "soft",
            overdone=row("overdone")["state"] == "overdone",
            independent_items=all(r["items"][right]["dose_s"] == 0 for r in records.values()),
            materials_follow_food=dark != soft_material,
            off_trivet_stops=(records["off_trivet_wait"]["stove_on"] and not records["off_trivet_wait"]["pot_supported"]
                              and row("off_trivet_wait")["in_pot"] and row("off_trivet")["dose_s"] == row("off_trivet_wait")["dose_s"]),
            terminal_shutdown=(records["shutoff"]["off_after_heat"] and not records["shutoff"]["stove_on"]),
        )
        return dict(passed=all(checks.values()), hz=hz, physics_device_ordinal=sim.device_ordinal,
                    pad_contacts=sorted(pad_contacts), checks=checks, observations=records,
                    soft_color=soft_material, overdone_color=dark)
    finally:
        sub = None
        cook.close()
        iface.detach_stage()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu", type=int, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--hz", nargs="+", default=[60, 120], type=int)
    args = cli.parse_args()
    gpu = subprocess.check_output(["nvidia-smi", "-i", str(args.gpu), "--query-gpu=uuid", "--format=csv,noheader"], text=True).strip()
    os.environ.update(CUDA_VISIBLE_DEVICES=gpu, CUDA_DEVICE_ORDER="PCI_BUS_ID")
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True, "active_gpu": args.gpu, "physics_gpu": 0,
                         "multi_gpu": False, "disable_viewport_updates": True,
                         "extra_args": ["--/physics/updateToUsd=false", "--enable", "omni.physx.tensors"]},
                        experience="/home/ubuntu/IsaacLab/apps/isaaclab.python.headless.kit")
    try:
        runs = [run(hz) for hz in args.hz]
        files = ["assets/cookware.usda", "assets/produce.usda", "kitchen_eval/cooking.py", "kitchen_eval/cooking_fixture.py"]
        result = dict(passed=all(r["passed"] for r in runs), fixture_only=True,
                      apparatus="Bench-clamped stove. Kinematic test pads rotate the real passive knob through contact. Staging food and pot is privileged.",
                      threshold_status="provisional", thresholds_s={f"{s}_{p}": t for (s,p),t in THRESHOLDS.items()},
                      sha256={f: hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files}, runs=runs)
        args.out.write_text(json.dumps(result, indent=2)+"\n")
    finally:
        app.close()
    if not result["passed"]:
        raise SystemExit(1)
