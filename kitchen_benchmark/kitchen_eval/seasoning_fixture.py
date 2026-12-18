"""Contact and dispensing checks in the assembled kitchen, for Isaac Sim's Python.

python -m kitchen_eval.seasoning_fixture --gpu 1 --out validation/seasoning_fixture.json
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

from .catalog import ROOT
from .seasoning import CUBES, SALT_DOSE_G, SALT_FILL_G, STATION_BODIES, SeasoningStation


def run(output):
    import numpy as np
    import omni.physics.tensors as tensors
    import omni.usd
    from omni.physx import get_physx_simulation_interface
    from pxr import Gf, PhysicsSchemaTools, PhysxSchema, UsdGeom, UsdPhysics, UsdShade, UsdUtils
    from scipy.spatial.transform import Rotation
    from .runner import DT, FRAME, ITEMS, save, sha
    from .suite_plant import ContactSampler, salt_raycast
    from .suite_sim import VESSELS, inside_supported

    index = np.array([0], dtype=np.uint32)

    ctx = omni.usd.get_context()
    if not ctx.open_stage(str(ROOT / "scene/kitchen.usda")):
        raise RuntimeError("Could not open scene/kitchen.usda")
    stage = ctx.get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    if stage.GetCompositionErrors():
        raise RuntimeError(str(stage.GetCompositionErrors()))
    scene = PhysxSchema.PhysxSceneAPI.Apply(stage.GetPrimAtPath("/World/PhysicsScene"))
    scene.CreateEnableGPUDynamicsAttr(False)
    scene.CreateBroadphaseTypeAttr("MBP")
    scene.CreateTimeStepsPerSecondAttr(120)
    frame = UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(FRAME))
    forward, inverse = np.array(frame), np.array(frame.GetInverse())
    q = frame.ExtractRotationQuat()
    layout_rot = Rotation.from_quat([*q.GetImaginary(), q.GetReal()])

    def world_pose(point, rotation):
        xyz = np.asarray(point) @ forward[:3, :3] + forward[3, :3]
        return np.asarray([[*xyz, *(layout_rot * rotation).as_quat()]], dtype=np.float32)

    # Test pads receive position targets. Both targets and all probe measurements
    # are in kitchen metres. No drives, constraints or pose writes are applied
    # to the lid, either jar or any sugar crystal during the sugar test.
    paths = {}
    parked = {"left": np.array([1.25, 2.34, 1.15]), "right": np.array([.98, 2.32, 1.15])}
    axes = {"left": np.array([0., 1., 0.]), "right": np.array([1., 0., 0.])}
    identity = Rotation.identity()
    rubber = UsdShade.Material.Define(stage, "/World/SeasoningTestPads/Rubber")
    surface = UsdPhysics.MaterialAPI.Apply(rubber.GetPrim())
    surface.CreateStaticFrictionAttr(1.0)
    surface.CreateDynamicFrictionAttr(.9)
    surface.CreateRestitutionAttr(0.)
    for side in ("left", "right"):
        for sign, finger in ((-1, "left"), (1, "right")):
            path = f"/World/SeasoningTestPads/{side}_{finger}"
            shape = UsdGeom.Cube.Define(stage, path)
            shape.CreateSizeAttr(1.)
            pos = world_pose(parked[side] + sign * .028 * axes[side], identity)[0]
            shape.AddTranslateOp().Set(Gf.Vec3d(*map(float, pos[:3])))
            shape.AddOrientOp().Set(Gf.Quatf(float(pos[6]), Gf.Vec3f(*map(float, pos[3:6]))))
            dims = (.016, .006, .016) if side == "left" else (.006, .012, .016)
            shape.AddScaleOp().Set(Gf.Vec3f(*dims))
            prim = shape.GetPrim()
            UsdPhysics.CollisionAPI.Apply(prim)
            PhysxSchema.PhysxCollisionAPI.Apply(prim).CreateContactOffsetAttr(.0006)
            UsdPhysics.RigidBodyAPI.Apply(prim).CreateKinematicEnabledAttr(True)
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(rubber, materialPurpose="physics")
            paths[(side, sign)] = (path, finger)
    station = SeasoningStation.from_stage(stage)
    ray = salt_raycast(forward)
    stage_id = UsdUtils.StageCache.Get().Insert(stage).ToLongInt()
    contacts = ContactSampler(stage, stage_id)
    # Only the fixture's four collision shapes are aliased. Production code
    # must still observe nonzero opposing contacts to accept a grasp.
    for (side, _), (path, finger) in paths.items():
        contacts.cache[PhysicsSchemaTools.sdfPathToInt(path)] = (path, "Robot", (side, finger))
    physics = get_physx_simulation_interface()
    physics.attach_stage(stage_id)
    try:
        physics.simulate(DT, 0.)
        physics.fetch_results()
        sim = tensors.create_simulation_view("numpy", stage_id=stage_id)
        if sim.device_ordinal != -1:
            raise RuntimeError("Expected CPU PhysX")
        names = tuple(dict.fromkeys((*VESSELS, *STATION_BODIES, "TomatoLeft")))
        views = {name: sim.create_rigid_body_view(ITEMS + "/" + name) for name in names}
        pads = {side_sign: sim.create_rigid_body_view(path) for side_sign, (path, _) in paths.items()}
        if any(view.count != 1 for view in (*views.values(), *pads.values())):
            raise RuntimeError("Missing seasoning, dish or test pad rigid body")
        tick = 0
        phases, checks = {}, {}
        centers = {side: point.copy() for side, point in parked.items()}
        spacing = {"left": .028, "right": .028}
        held_steps = {"SugarLid": 0, "SugarCube1": 0}
        poses, facts, sample = {}, {}, {}

        def step():
            nonlocal tick, facts, sample
            tick += 1
            physics.simulate(DT, tick * DT)
            physics.fetch_results()
            for name, view in views.items():
                p = view.get_transforms()[0]
                xyz = p[:3] @ inverse[:3, :3] + inverse[3, :3]
                quat = (layout_rot.inv() * Rotation.from_quat(p[3:])).as_quat()
                poses[name] = np.r_[xyz, quat]
            facts = contacts.read()
            facts["contents"] = inside_supported(poses, facts["support"])
            facts["active_foods"] = ["TomatoLeft"]
            sample = station.step(DT, poses, facts, ray)
            if sample is None:
                raise RuntimeError("Missing seasoning inputs after physics step")
            for name in held_steps:
                held_steps[name] += int(name in sample["held_ids"])

        def wait(count):
            for _ in range(count):
                step()

        def move(side, dest, half_gap, count):
            start, old_gap = centers[side], spacing[side]
            dest = np.asarray(dest)
            for i in range(1, count + 1):
                t = i / count
                # Smooth acceleration prevents inertial slips at path corners.
                u = t * t * (3 - 2 * t)
                c = start + u * (dest - start)
                gap = old_gap + u * (half_gap - old_gap)
                for sign in (-1, 1):
                    pads[(side, sign)].set_kinematic_targets(
                        world_pose(c + sign * gap * axes[side], identity), index)
                step()
            centers[side], spacing[side] = dest.copy(), half_gap

        def record(name):
            phases[name] = dict(t=tick * DT, sensor=sample, hands=facts["hands"],
                                support=[list(pair) for pair in facts["support"] if pair[0] in names],
                                poses={n: poses[n].tolist() for n in ("SugarLid", "SugarJar", *CUBES, "SaltShaker", "Pot")})
            print(name, "held", sample["held_ids"], "jar", sample["jar_ids"], "picked", sample["picked_ids"],
                  "deposited", sample["deposited_ids"], "lid", sample["jar_open"], sample["lid_reclosed"],
                  "salt", round(sample["pot_g"], 3), round(sample["spilled_g"], 3), flush=True)
            save(output, dict(completed=False, passed=False, fixture_only=True, last_phase=name,
                              phases=phases, checks={k: bool(v) for k, v in checks.items()}))

        def stage_pose(name, point, rotation=identity):
            view = views[name]
            view.set_transforms(world_pose(point, rotation), index)
            view.set_velocities(np.zeros((1, 6), dtype=np.float32), index)
            view.wake_up(index)

        wait(100)
        record("reset")
        checks["stocked"] = sample["lid_seated"] and set(sample["jar_ids"]) == set(CUBES) and sample["salt_in_tray"]
        lid0 = poses["SugarLid"][:3].copy()
        grip = lid0 + [0, 0, .030]
        move("left", grip + [0, 0, .075], .025, 65)
        move("left", grip, .025, 60)
        move("left", grip, .01035, 55)
        wait(12)
        record("lid_grasp")
        move("left", grip + [0, 0, .148], .01035, 125)
        move("left", grip + [.155, 0, .148], .01035, 115)
        record("lid_open")
        checks["lid_lifted_by_opposed_contact"] = (sample["jar_open"] and
            "SugarLid" in sample["held_ids"] and poses["SugarLid"][2] - lid0[2] > .10)

        sugar0 = poses["SugarCube1"][:3].copy()
        move("right", sugar0 + [0, 0, .110], .023, 85)
        move("right", sugar0, .023, 90)
        move("right", sugar0, .01415, 60)
        wait(10)
        record("cube_grasp")
        move("right", sugar0 + [0, 0, .148], .01415, 155)
        record("cube_lifted")
        checks["one_cube_picked_from_open_jar"] = (sample["picked_ids"] == ["SugarCube1"] and
            sample["held_ids"] == ["SugarCube1", "SugarLid"] and poses["SugarCube1"][2] - sugar0[2] > .10)
        pot = poses["Pot"][:3].copy()
        drop = pot + [-.026, .012, .105]
        move("right", [*drop[:2], max(drop[2] + .050, centers["right"][2])], .01415, 285)
        move("right", drop, .01415, 65)
        move("right", drop, .032, 35)
        move("right", drop + [0, 0, .09], .032, 55)
        wait(85)
        record("cube_released_in_pot")
        checks["single_released_cube_supported_by_pot"] = (sample["deposited_ids"] == ["SugarCube1"]
            and sample["pot_ids"] == ["SugarCube1"] and set(sample["jar_ids"]) == set(CUBES[1:]))

        # Align using the settled jar and measured lid position, accounting for
        # small frictional slip. The final descent and release are physical.
        seat = poses["SugarJar"][:3] + [0, 0, station.jar_rim]
        def guide_lid(target, n):
            move("left", centers["left"] + target - poses["SugarLid"][:3], .01035, n)
        guide_lid(seat + [0, 0, .145], 115)
        guide_lid(seat + [0, 0, .025], 110)
        guide_lid(seat + [0, 0, .0006], 60)
        move("left", centers["left"], .030, 55)
        move("left", centers["left"] + [0, 0, .08], .030, 65)
        wait(80)
        record("lid_reseated")
        checks["released_lid_supported_and_reseated_after_pick"] = sample["lid_reclosed"]

        # Salt flow is calibrated with imposed shaker poses. This isolates the
        # receiver and mass-balance transducer from arm control and grasp skill.
        # Stage a real tomato into one side of the physical pot.
        stage_pose("TomatoLeft", pot + [.032, .015, .062])
        wait(115)
        checks["tomato_loaded_for_salt"] = "TomatoLeft" in facts["contents"]["Pot"]
        salt0 = phases["reset"]["poses"]["SaltShaker"][:3]
        upright = pot + [-.024, -.020, .263]
        for name, point, rotation in (
            ("upright_over_pot", upright, identity),
            ("inverted_outside_pot", pot + [.205, .04, .263], Rotation.from_euler("x", 180, degrees=True)),
            ("inverted_over_pot", upright, Rotation.from_euler("x", 180, degrees=True)),
        ):
            for _ in range(60):
                stage_pose("SaltShaker", point, rotation)
                step()
            record(name)
        initial = phases["upright_over_pot"]["sensor"]
        missed = phases["inverted_outside_pot"]["sensor"]
        checks["upright_no_discharge"] = initial["pot_g"] == initial["spilled_g"] == 0
        checks["tilted_outside_spills_only"] = missed["pot_g"] == 0 and missed["spilled_g"] >= SALT_DOSE_G
        checks["tilted_over_pot_adds_dose"] = (sample["pot_g"] >= SALT_DOSE_G and
            abs(sample["spilled_g"] - missed["spilled_g"]) < 1e-6)
        checks["salt_conservation"] = abs(sample["remaining_g"] + sample["pot_g"] + sample["spilled_g"] - SALT_FILL_G) < 1e-6
        stage_pose("SaltShaker", np.asarray(salt0) + [0, 0, .003])
        wait(90)
        record("shaker_restored")
        checks["released_shaker_stands_in_tray"] = sample["salt_in_tray"]
        files = ("scene/kitchen.usda", "assets/seasonings.usda", "assets/cookware.usda",
                 "kitchen_eval/seasoning.py", "kitchen_eval/suite_sim.py",
                 "kitchen_eval/suite_plant.py", "kitchen_eval/seasoning_fixture.py")
        return dict(completed=True, passed=all(checks.values()), fixture_only=True, hz=120, physics_device_ordinal=sim.device_ordinal,
                    stage="scene/kitchen.usda", checks={k: bool(v) for k, v in checks.items()},
                    apparatus="Two pairs of kinematic rubber pads grasp the free lid and cube by physical contact. "
                    "Shaker poses and tomato placement are imposed to test salt reception and conservation. "
                    "The fixture uses the task's station, contact classification, containment and PhysX ray.",
                    held_contact_ticks=held_steps, phases=phases, sha256={f: sha(ROOT / f) for f in files})
    finally:
        contacts.subscription = None
        physics.detach_stage()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    gpu = subprocess.check_output(["nvidia-smi", "-i", str(args.gpu), "--query-gpu=uuid",
                                   "--format=csv,noheader"], text=True).strip()
    os.environ.update(CUDA_VISIBLE_DEVICES=gpu, CUDA_DEVICE_ORDER="PCI_BUS_ID")
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True, "active_gpu": args.gpu, "physics_gpu": 0, "multi_gpu": False,
                         "disable_viewport_updates": True,
                         "extra_args": ["--/physics/updateToUsd=false", "--enable", "omni.physx.tensors"]},
                        experience="/home/ubuntu/IsaacLab/apps/isaaclab.python.headless.kit")
    from .runner import save
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save(args.out, dict(completed=False, passed=False, fixture_only=True, last_phase="starting"))
    try:
        result = run(args.out)
        save(args.out, result)
        print(result["checks"], flush=True)
    except BaseException:
        details = traceback.format_exc()
        print(details, file=sys.stderr, flush=True)
        partial = json.loads(args.out.read_text())
        save(args.out, {**partial, "completed": False, "passed": False, "error": details})
        # Kit fast shutdown can exit zero before Python propagates exceptions.
        # The receipt and both output streams must be durable before failure exit.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    if not result["passed"]:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    app.close()
