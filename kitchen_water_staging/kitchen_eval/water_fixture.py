"""Full-scene CPU PhysX measuring-cup calibration fixture (privileged staging)."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

from .catalog import ROOT
from .runner import DT, FRAME, ITEMS, save, sha


def run(output):
    import numpy as np
    import omni.physics.tensors as tensors
    import omni.usd
    from omni.physx import get_physx_simulation_interface
    from pxr import Gf, PhysicsSchemaTools, PhysxSchema, UsdGeom, UsdPhysics, UsdShade, UsdUtils
    from scipy.spatial.transform import Rotation
    from .cooking import CookingScene, PIVOT
    from .suite_plant import ContactSampler
    from .water import CUP, LiveWater

    ctx = omni.usd.get_context()
    if not ctx.open_stage(str(ROOT / "scene/kitchen.usda")):
        raise RuntimeError("Cannot open the assembled kitchen")
    stage = ctx.get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    if stage.GetCompositionErrors():
        raise RuntimeError(str(stage.GetCompositionErrors()))
    scene = PhysxSchema.PhysxSceneAPI.Apply(stage.GetPrimAtPath("/World/PhysicsScene"))
    scene.CreateEnableGPUDynamicsAttr(False)
    scene.CreateBroadphaseTypeAttr("MBP")
    scene.CreateTimeStepsPerSecondAttr(120)
    xf = UsdGeom.XformCache()
    frame = xf.GetLocalToWorldTransform(stage.GetPrimAtPath(FRAME))
    forward, inverse = np.array(frame), np.array(frame.GetInverse())
    orientation = Rotation.from_matrix(forward[:3,:3].T.copy())
    grip_xyz = np.array(xf.GetLocalToWorldTransform(stage.GetPrimAtPath(CUP+"/GripCenter")).ExtractTranslation())
    grip = grip_xyz @ inverse[:3,:3] + inverse[3,:3]
    index = np.array([0], dtype=np.uint32)
    def world(xyz, tilt=0):
        point = np.asarray(xyz) @ forward[:3,:3] + forward[3,:3]
        q = (orientation * Rotation.from_euler("y", tilt, degrees=True)).as_quat()
        return np.array([[*point, *q]], dtype=np.float32)
    paths = {}
    rubber = UsdShade.Material.Define(stage, "/World/WaterTestPads/Rubber")
    surface = UsdPhysics.MaterialAPI.Apply(rubber.GetPrim())
    surface.CreateStaticFrictionAttr(1.)
    surface.CreateDynamicFrictionAttr(.9)
    for sign, pad in ((-1,"left"), (1,"right")):
        path = f"/World/WaterTestPads/{pad}"
        prim = UsdGeom.Cube.Define(stage, path)
        pos = world(grip + [0., sign*.036, 0.])[0].tolist()
        prim.CreateSizeAttr(1.)
        prim.AddTranslateOp().Set(Gf.Vec3d(*pos[:3]))
        prim.AddOrientOp().Set(Gf.Quatf(pos[6], *pos[3:6]))
        prim.AddScaleOp().Set(Gf.Vec3f(.014,.006,.021))
        body = prim.GetPrim()
        UsdPhysics.CollisionAPI.Apply(body)
        PhysxSchema.PhysxCollisionAPI.Apply(body).CreateContactOffsetAttr(.0006)
        UsdPhysics.RigidBodyAPI.Apply(body).CreateKinematicEnabledAttr(True)
        UsdShade.MaterialBindingAPI.Apply(body).Bind(rubber, materialPurpose="physics")
        paths[sign] = (path, pad)
    water = LiveWater(stage)
    cooking = CookingScene(stage, {"TomatoLeft": ("tomato","whole")}, water_required=True)
    stage_id = UsdUtils.StageCache.Get().Insert(stage).ToLongInt()
    contacts = ContactSampler(stage, stage_id)
    for path, side in paths.values():
        contacts.cache[PhysicsSchemaTools.sdfPathToInt(path)] = (path, "Robot", ("left",side))
    iface = get_physx_simulation_interface()
    iface.attach_stage(stage_id)
    try:
        iface.simulate(DT, 0.)
        iface.fetch_results()
        sv = tensors.create_simulation_view("numpy", stage_id=stage_id)
        if sv.device_ordinal != -1:
            raise RuntimeError("Expected CPU PhysX")
        water.bind(sv)
        cooking.bind(sv)
        pads = {s:sv.create_rigid_body_view(path) for s,(path,_) in paths.items()}
        records, checks = {}, {}
        tick, grip_ticks = 0, 0
        support, hands, row, thermal = [], [], {}, {}
        knob_on = False
        zero = np.zeros((1,6),dtype=np.float32)
        def position(view):
            xyz = view.get_transforms()[0,:3]
            return xyz @ inverse[:3,:3] + inverse[3,:3]
        def step():
            nonlocal tick, support, hands, row, thermal, grip_ticks
            if knob_on:
                # Impose only calibration poses. Contacts, stove state and exposure are read live.
                pose = cooking.views["Stove"].get_transforms()[0]
                rotation = Rotation.from_quat(pose[3:])
                xyz = pose[:3] + rotation.apply(PIVOT)
                q = (rotation * Rotation.from_euler("y",60.,degrees=True)).as_quat()
                knob = cooking.views["StoveKnob"]
                knob.set_transforms(np.asarray([[*xyz,*q]],dtype=np.float32), index)
                knob.set_velocities(zero,index)
                knob.wake_up(index)
            tick += 1
            iface.simulate(DT, tick*DT)
            iface.fetch_results()
            facts = contacts.read()
            support,hands = facts["support"],facts["hands"]["left"]
            row = water.read(DT, support, ("TomatoLeft",))
            thermal = cooking.step(DT, wet_dt_s=row["wet_dt_s"])
            grip_ticks += int("MeasuringCup" in hands)
        def record(name):
            records[name] = dict(t=tick*DT, water=row, thermal=thermal, cup=position(water.cup).tolist(),
                                 pot=position(water.pot).tolist(), hands=hands,
                                 cup_support=[p for n,p in support if n=="MeasuringCup"],
                                 cup_level_m=water.cup_scale.Get()[2],
                                 pot_level_m=water.level.Get()[2] if water.level.Get() else None)
            save(output, dict(completed=False, passed=False, fixture_only=True, last_phase=name, phases=records))
            print(name, row["pot_ml"], row["spilled_ml"], hands, flush=True)
        gap, lift = .036, 0.
        def move(end_gap, end_lift, count):
            nonlocal gap,lift
            for i in range(1,count+1):
                k = i/count
                k = k*k*(3-2*k)
                y, z = gap + k*(end_gap-gap), lift + k*(end_lift-lift)
                for sign,pad in pads.items():
                    pad.set_kinematic_targets(world(grip + [0.,sign*y,z]), index)
                step()
            gap,lift=end_gap,end_lift
        for _ in range(120):
            step()
        record("reset")
        start = position(water.cup)
        checks["full_cup_on_b_at_reset"] = (("MeasuringCup","TableB") in support and
            (row["cup_ml"],row["pot_ml"],row["spilled_ml"],row["attempts"]) == (200.,0.,0.,0))
        move(.0092, 0., 80)
        move(.0092, .043, 100)
        record("lift_by_handle")
        checks["finger_contacts_lift_free_cup"] = ("MeasuringCup" in hands and
            position(water.cup)[2] > start[2]+.025 and ("MeasuringCup","TableB") not in support)
        move(.0092, 0., 100)
        move(.036, 0., 60)
        for _ in range(40):
            step()
        record("release")
        checks["released_on_table_with_water"] = "MeasuringCup" not in hands and (
            "MeasuringCup","TableB") in support and row["cup_ml"] == 200.
        def pour(name, offset, tilt, ticks):
            # These poses isolate the transducer from controller performance.
            target = world(position(water.pot) + offset, tilt)
            for _ in range(ticks):
                water.cup.set_transforms(target, index)
                water.cup.set_velocities(np.zeros((1,6),dtype=np.float32), index)
                water.cup.wake_up(index)
                step()
            record(name)
        tomato = cooking.views["TomatoLeft"]
        tomato.set_transforms(world(position(water.pot)+[.041,0.,.012]),index)
        tomato.set_velocities(zero,index)
        tomato.wake_up(index)
        knob_on = True
        for _ in range(120):
            step()
        record("dry_loaded_burner")
        dry_food = thermal["items"]["TomatoLeft"]
        checks["dry_loaded_pot_on_burner_no_heat"] = (thermal["water_required"] and thermal["pot_supported"]
            and thermal["stove_on"] and dry_food["in_pot"] and not dry_food["heating"] and dry_food["dose_s"] == 0.)
        pour("upright_above_pot", [.094,0.,.23], 0., 36)
        pour("miss", [.32,0.,.23], -90., 30)
        pour("miss_ended", [.32,0.,.23], 0., 36)
        checks["miss_is_spill_and_failed_first_attempt"] = (row["pot_ml"]==0. and
            row["spilled_ml"] > 10. and row["attempts"]==1 and row["first_attempt_success"] is False)
        pour("short", [.094,0.,.23], -90., 35)
        pour("short_ended", [.094,0.,.23], 0., 36)
        checks["short_is_measured_and_insufficient"] = 10. < row["pot_ml"] < 80. and not row["water_ready"]
        checks["short_stays_dry_on_burner"] = (thermal["pot_supported"] and thermal["stove_on"] and
            thermal["items"]["TomatoLeft"]["in_pot"] and thermal["items"]["TomatoLeft"]["dose_s"] == 0.)
        pour("top_up", [.094,0.,.23], -90., 120)
        checks["top_up_recovers"] = row["attempts"]==3 and row["water_ready"] and row["recovered"]
        food = thermal["items"]["TomatoLeft"]
        expected = 1. - (80. - records["short_ended"]["water"]["pot_ml"])/90.
        checks["wet_heat_has_no_retroactive_dry_credit"] = (food["heating"] and food["state"]=="warming"
            and abs(food["dose_s"]-expected) < .01)
        pour("wet_simmer", [.20,0.,.23], 0., 8*120)
        checks["wet_simmer_reaches_soft"] = (thermal["items"]["TomatoLeft"]["state"] == "soft"
            and thermal["items"]["TomatoLeft"]["heating"])
        checks["conserved_in_every_phase"] = all(abs(sum(r["water"][k] for k in (
            "pot_ml","cup_ml","spilled_ml")) - 200.) < 1e-5 for r in records.values())
        checks["visible_liquid_levels_track_volume"] = (records["top_up"]["cup_level_m"] <
            records["reset"]["cup_level_m"] and records["top_up"]["pot_level_m"] is not None and records["short"]["pot_level_m"] is not None
            and records["top_up"]["pot_level_m"] > records["short"]["pot_level_m"])
        files = ["assets/measuring_cup.usda", "assets/cookware.usda", "scene/kitchen.usda",
                 "kitchen_eval/cooking.py", "kitchen_eval/water.py", "kitchen_eval/water_fixture.py", "kitchen_eval/suite_plant.py"]
        return dict(completed=True, passed=all(checks.values()), fixture_only=True,
                    apparatus="Free cup handle lifted by opposing kinematic pads. Cup, fruit and knob poses imposed for receiver and thermal calibration.",
                    hz=120, physics_device_ordinal=sv.device_ordinal, grip_ticks=grip_ticks,
                    checks={k:bool(v) for k,v in checks.items()}, phases=records,
                    sha256={k:sha(ROOT/k) for k in files})
    finally:
        cooking.close()
        contacts.subscription = None
        iface.detach_stage()


def publish_fixture(output):
    """Readers retain the last passing receipt while a run is in progress or fails."""
    output.parent.mkdir(parents=True,exist_ok=True)
    progress = output.with_name(f"{output.stem}.{os.getpid()}.status.json")
    save(progress,dict(completed=False,passed=False,fixture_only=True))
    try:
        result = run(progress)
    except BaseException:
        save(progress,{**json.loads(progress.read_text()), "error":traceback.format_exc()})
        raise
    save(progress,result)
    if result["completed"] and result["passed"]:
        progress.replace(output)
    return result


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args=parser.parse_args()
    gpu=subprocess.check_output(["nvidia-smi","-i",str(args.gpu),"--query-gpu=uuid",
                                 "--format=csv,noheader"],text=True).strip()
    os.environ.update(CUDA_VISIBLE_DEVICES=gpu, CUDA_DEVICE_ORDER="PCI_BUS_ID")
    from isaacsim import SimulationApp
    app=SimulationApp({"headless":True,"active_gpu":args.gpu,"physics_gpu":0,"multi_gpu":False,
                       "disable_viewport_updates":True, "extra_args":["--/physics/updateToUsd=false",
                       "--enable","omni.physx.tensors"]},
                      experience="/home/ubuntu/IsaacLab/apps/isaaclab.python.headless.kit")
    try:
        result=publish_fixture(args.out)
        print(result["checks"],flush=True)
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    if not result["passed"]:
        os._exit(1)
    app.close()
