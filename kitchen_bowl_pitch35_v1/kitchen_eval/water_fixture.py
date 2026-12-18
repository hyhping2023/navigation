"""Full-scene CPU PhysX open water-bowl calibration fixture (privileged staging)."""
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
    from .water import BOWL, LiveWater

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
    grips = {}
    for hand,location in (("left","North"),("right","South")):
        prim = stage.GetPrimAtPath(BOWL + "/GripCenter" + location)
        center = np.array(xf.GetLocalToWorldTransform(prim).ExtractTranslation())
        grips[hand] = center @ inverse[:3,:3] + inverse[3,:3]
    index = np.array([0], dtype=np.uint32)
    def world(xyz, tilt=0., azimuth=0.):
        point = np.asarray(xyz) @ forward[:3,:3] + forward[3,:3]
        yaw = Rotation.from_euler("z",azimuth,degrees=True)
        q = (orientation * yaw * Rotation.from_euler("y",tilt,degrees=True) * yaw.inv()).as_quat()
        return np.array([[*point, *q]], dtype=np.float32)
    paths = {}
    rubber = UsdShade.Material.Define(stage, "/World/WaterTestPads/Rubber")
    surface = UsdPhysics.MaterialAPI.Apply(rubber.GetPrim())
    surface.CreateStaticFrictionAttr(1.)
    surface.CreateDynamicFrictionAttr(.9)
    for hand,grip in grips.items():
        for sign, pad in ((-1,"left"), (1,"right")):
            path = f"/World/WaterTestPads/{hand}_{pad}"
            prim = UsdGeom.Cube.Define(stage, path)
            pos = world(grip + [0., sign*.020, 0.])[0].tolist()
            prim.CreateSizeAttr(1.)
            prim.AddTranslateOp().Set(Gf.Vec3d(*pos[:3]))
            prim.AddOrientOp().Set(Gf.Quatf(pos[6], *pos[3:6]))
            prim.AddScaleOp().Set(Gf.Vec3f(.019,.006,.010))
            body = prim.GetPrim()
            UsdPhysics.CollisionAPI.Apply(body)
            PhysxSchema.PhysxCollisionAPI.Apply(body).CreateContactOffsetAttr(.0006)
            UsdPhysics.RigidBodyAPI.Apply(body).CreateKinematicEnabledAttr(True)
            UsdShade.MaterialBindingAPI.Apply(body).Bind(rubber, materialPurpose="physics")
            paths[hand,sign] = (path,pad)
    water = LiveWater(stage)
    cooking = CookingScene(stage, {"TomatoLeft": ("tomato","whole")}, water_required=True)
    stage_id = UsdUtils.StageCache.Get().Insert(stage).ToLongInt()
    contacts = ContactSampler(stage, stage_id)
    for (hand,_), (path,pad) in paths.items():
        contacts.cache[PhysicsSchemaTools.sdfPathToInt(path)] = (path,"Robot",(hand,pad))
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
        dining = sv.create_rigid_body_view(ITEMS+"/BowlSmall")
        pads = {s:sv.create_rigid_body_view(path) for s,(path,_) in paths.items()}
        records, checks = {}, {}
        tick, grip_ticks = 0, 0
        support, hands, row, thermal, rim_contacts = [], {}, {}, {}, []
        knob_on = False
        zero = np.zeros((1,6),dtype=np.float32)
        def position(view):
            xyz = view.get_transforms()[0,:3]
            return xyz @ inverse[:3,:3] + inverse[3,:3]
        def step():
            nonlocal tick, support, hands, row, thermal, grip_ticks, rim_contacts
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
            support,hands = facts["support"],facts["hands"]
            rim_contacts = [(pad, shape) for pad,shape in facts["robot_contacts"]
                            if pad.startswith("/World/WaterTestPads/") and shape.startswith(BOWL+"/Rim")]
            row = water.read(DT, support, ("TomatoLeft",))
            thermal = cooking.step(DT, wet_dt_s=row["wet_dt_s"])
            grip_ticks += int(all("WaterBowl" in held for held in hands.values()))
        def record(name):
            bowl_pose = water.bowl.get_transforms()[0]
            bowl_rot = Rotation.from_quat(bowl_pose[3:])
            local_rim = bowl_rot.inv().apply(np.array(row["outlet_xyz"])-bowl_pose[:3])
            records[name] = dict(t=tick*DT, water=row, thermal=thermal, bowl=position(water.bowl).tolist(),
                                 bowl_quat_xyzw=(orientation.inv()*bowl_rot).as_quat().tolist(),
                                 rim_sector_local_m=local_rim.tolist(),
                                 pot=position(water.pot).tolist(), hands=hands, rim_contacts=rim_contacts,
                                 bowl_support=[p for n,p in support if n=="WaterBowl"],
                                 bowl_level_m=water.bowl_level.Get()[2],
                                 bowl_surface_radius_m=water.bowl_scale.Get()[0],
                                 pot_level_m=water.level.Get()[2] if water.level.Get() else None)
            save(output, dict(completed=False, passed=False, fixture_only=True, last_phase=name, phases=records))
            print(name, row["pot_ml"], row["spilled_ml"], hands, flush=True)
        gap, lift = .020, 0.
        def move(end_gap, end_lift, count):
            nonlocal gap,lift
            for i in range(1,count+1):
                k = i/count
                k = k*k*(3-2*k)
                y, z = gap + k*(end_gap-gap), lift + k*(end_lift-lift)
                for (hand,sign), pad in pads.items():
                    pad.set_kinematic_targets(world(grips[hand]+[0.,sign*y,z]),index)
                step()
            gap,lift=end_gap,end_lift
        for _ in range(120):
            step()
        record("reset")
        start = position(water.bowl)
        checks["full_bowl_on_b_at_reset"] = (("WaterBowl","TableB") in support and
            (row["bowl_ml"],row["pot_ml"],row["spilled_ml"],row["attempts"]) == (200.,0.,0.,0))
        move(.0068, 0., 80)
        move(.0068, .043, 100)
        record("lift_by_rim")
        grip_shapes={shape.rsplit("/",1)[-1] for _,shape in rim_contacts}
        checks["opposing_rim_grips_lift_free_bowl"] = (all("WaterBowl" in held for held in hands.values())
            and {"RimGripNorth","RimGripSouth"} <= grip_shapes and len({p for p,_ in rim_contacts}) == 4
            and position(water.bowl)[2] > start[2]+.025 and ("WaterBowl","TableB") not in support)
        move(.0068, 0., 100)
        move(.020, 0., 60)
        for _ in range(40):
            step()
        record("release")
        checks["released_on_table_with_water"] = (all("WaterBowl" not in held for held in hands.values())
            and ("WaterBowl","TableB") in support and row["bowl_ml"] == 200.)
        def pour(name, receiver, tilt, ticks, azimuth=0.):
            # The rigid source is staged for receiver calibration after the free rim-lift test.
            direction = np.array([np.cos(np.deg2rad(azimuth)),np.sin(np.deg2rad(azimuth)),0.])
            position_at_rim = position(receiver) + [-.016,-.011,.27]
            if tilt:
                position_at_rim += direction * water.balance.profile.rim_z
            target = world(position_at_rim,tilt,azimuth)
            for _ in range(ticks):
                water.bowl.set_transforms(target,index)
                water.bowl.set_velocities(zero,index)
                water.bowl.wake_up(index)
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
        pour("upright_above_pot", water.pot, 0., 36)
        pour("miss", dining, -90., 30, 143.)
        pour("miss_ended", dining, 0., 36)
        checks["miss_is_spill_and_failed_first_attempt"] = (row["pot_ml"]==0. and
            row["spilled_ml"] > 10. and row["attempts"]==1 and row["first_attempt_success"] is False)
        pour("short", water.pot, -90., 35)
        pour("short_ended", water.pot, 0., 36)
        checks["dining_bowl_is_not_the_pot"] = (records["miss"]["water"]["first_hit"] or "").startswith(
            ITEMS+"/BowlSmall/")
        checks["short_is_measured_and_insufficient"] = 10. < row["pot_ml"] < 80. and not row["water_ready"]
        checks["short_stays_dry_on_burner"] = (thermal["pot_supported"] and thermal["stove_on"] and
            thermal["items"]["TomatoLeft"]["in_pot"] and thermal["items"]["TomatoLeft"]["dose_s"] == 0.)
        pour("top_up", water.pot, -90., 120, 90.)
        short_sector = np.array(records["short"]["rim_sector_local_m"][:2])
        top_sector = np.array(records["top_up"]["rim_sector_local_m"][:2])
        checks["different_rim_sectors_reach_pot"] = (abs(short_sector @ top_sector) <
            .10 * np.linalg.norm(short_sector) * np.linalg.norm(top_sector)
            and records["short"]["water"]["pot_step_ml"] > 0. and row["pot_step_ml"] > 0.)
        checks["top_up_recovers"] = row["attempts"]==3 and row["water_ready"] and row["recovered"]
        food = thermal["items"]["TomatoLeft"]
        expected = 1. - (80. - records["short_ended"]["water"]["pot_ml"])/90.
        checks["wet_heat_has_no_retroactive_dry_credit"] = (food["heating"] and food["state"]=="warming"
            and abs(food["dose_s"]-expected) < .01)
        pour("wet_simmer", water.pot, 0., 8*120)
        checks["wet_simmer_reaches_soft"] = (thermal["items"]["TomatoLeft"]["state"] == "soft"
            and thermal["items"]["TomatoLeft"]["heating"])
        checks["conserved_in_every_phase"] = all(abs(sum(r["water"][k] for k in (
            "pot_ml","bowl_ml","spilled_ml")) - 200.) < 1e-5 for r in records.values())
        checks["visible_liquid_levels_track_volume"] = (records["top_up"]["bowl_level_m"] <
            records["reset"]["bowl_level_m"] and records["top_up"]["pot_level_m"] is not None and records["short"]["pot_level_m"] is not None
            and records["top_up"]["pot_level_m"] > records["short"]["pot_level_m"])
        files = ["assets/water_bowl.usda", "assets/cookware.usda", "scene/kitchen.usda",
                 "kitchen_eval/cooking.py", "kitchen_eval/water.py", "kitchen_eval/water_fixture.py", "kitchen_eval/suite_plant.py"]
        return dict(completed=True, passed=all(checks.values()), fixture_only=True,
                    apparatus="Two rim sectors of the free water bowl lifted by four opposing kinematic pads. Bowl, fruit and knob poses imposed for receiver and thermal calibration.",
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
