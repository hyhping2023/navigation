"""Run isolated CPU PhysX arm, gripper, and FK metrology in Isaac Sim 6.2."""
import argparse
import json
import os
import re
import subprocess
import traceback
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
GPU = "GPU-c233f62f-c0ae-194d-9d1a-052dd3885fdb"
DT = 1 / 60
ROOT = "/World/L1"


def launch():
    # CUDA/Vulkan enumeration leaves 6 MiB graphics-only stubs from other cards.
    # Refuse real compute contexts or allocated renderer memory on this GPU.
    for _ in range(30):
        gpu = subprocess.check_output(["nvidia-smi", "-i", "3", "--query-gpu=uuid,utilization.gpu",
                                       "--format=csv,noheader,nounits"], text=True).strip().split(", ")
        status = subprocess.check_output(["nvidia-smi", "-i", "3"], text=True)
        contexts = re.findall(r"\s\d+\s+(C\+G|G|C)\s+[^\n]*?\s+(\d+)MiB\s*\|", status)
        small_graphics_stubs = bool(contexts) and all(kind == "G" and int(mib) <= 8 for kind,mib in contexts)
        if gpu == [GPU, "0"] and ("No running processes found" in status or small_graphics_stubs):
            break
        time.sleep(2)
    else:
        raise RuntimeError(f"GPU3 unavailable: {gpu}, {status}")
    os.environ["CUDA_VISIBLE_DEVICES"] = GPU
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    from isaacsim import SimulationApp
    return SimulationApp({"headless": True, "active_gpu": 3, "physics_gpu": 0, "multi_gpu": False,
                          "create_new_stage": True, "disable_viewport_updates": True,
                          "extra_args": ["--/physics/updateToUsd=false", "--/app/asyncRendering=false", "--enable", "omni.physx.tensors"]},
                         experience="/home/ubuntu/IsaacLab/apps/isaaclab.python.headless.kit")


def transform(xyz, rot=None):
    mat = np.eye(4)
    mat[:3, 3] = xyz
    if rot is not None:
        mat[:3, :3] = rot.as_matrix()
    return mat


def fk(urdf, state, torso_matrix):
    poses = {"xarm_body_link0": torso_matrix}
    for j in urdf.findall("joint"):
        parent, child = [j.find(t).get("link") for t in ["parent", "child"]]
        origin = j.find("origin")
        xyz, rpy = [np.fromstring(origin.get(t), sep=" ") for t in ["xyz","rpy"]]
        placement = transform(xyz, Rotation.from_euler("xyz", rpy))
        kind = j.get("type")
        if kind != "fixed":
            axis = np.fromstring(j.find("axis").get("xyz"), sep=" ") * state[j.get("name")]
            motion = transform(axis) if kind == "prismatic" else transform([0]*3, Rotation.from_rotvec(axis))
            placement = placement @ motion
        poses[child] = poses[parent] @ placement
    return poses


def main(args, app, output):
    import omni.usd
    import omni.timeline
    import omni.physx
    import omni.physics.tensors as tensors
    from pxr import Gf, UsdGeom, UsdPhysics, PhysxSchema, UsdUtils
    context = omni.usd.get_context()
    stage = context.get_stage()
    if stage is None:
        context.new_stage()
        stage = context.get_stage()
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    meta = json.loads(args.meta.read_text())
    dock = [0.3, -0.2, 0.]
    robot = UsdGeom.Xform.Define(stage, ROOT)
    robot.GetPrim().GetReferences().AddReference(meta["asset"])
    robot.AddTranslateOp().Set(Gf.Vec3d(*dock))
    robot.AddRotateZOp().Set(30)
    weld = UsdPhysics.FixedJoint(stage.GetPrimAtPath(ROOT + "/SDKModel/Physics/parked_base"))
    torso = stage.GetPrimAtPath(ROOT + meta["articulation"].removeprefix("/L1"))
    anchor = UsdGeom.XformCache().GetLocalToWorldTransform(torso)
    weld.GetLocalPos0Attr().Set(Gf.Vec3f(anchor.ExtractTranslation()))
    weld.GetLocalRot0Attr().Set(Gf.Quatf(anchor.ExtractRotationQuat()))
    scene = UsdPhysics.Scene.Define(stage, "/World/Physics")
    scene.CreateGravityDirectionAttr().Set((0, 0, -1))
    scene.CreateGravityMagnitudeAttr().Set(9.81)
    cfg = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
    cfg.CreateEnableGPUDynamicsAttr().Set(False)
    cfg.CreateBroadphaseTypeAttr().Set("MBP")
    cfg.CreateTimeStepsPerSecondAttr().Set(60)
    if args.isolate_collisions:
        for prim in stage.Traverse():
            if prim.IsInstance():
                prim.SetInstanceable(False)
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr().Set(False)
    setup = None
    if args.fixture:
        from fixture import create_fixture
        setup = create_fixture(stage, ROOT, args.fixture_side, args.fixture_offset_x)
    if args.backstops:
        from fixture import create_backstops
        setup = create_backstops(stage)
    from pxr import PhysicsSchemaTools
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0)
    contact_sums = {}
    phase = "before_reset"
    def on_contact(headers, data):
        for header in headers:
            pair = tuple(sorted(str(PhysicsSchemaTools.intToSdfPath(i)).rsplit("/",1)[-1] for i in [header.actor0, header.actor1]))
            for entry in data[header.contact_data_offset:header.contact_data_offset+header.num_contact_data]:
                impulse = float(np.linalg.norm(entry.impulse))
                key = phase + ": " + " + ".join(pair)
                contact_sums[key] = max(impulse, contact_sums.get(key,0.))
    callback = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(on_contact)
    output["max_pair_impulse_Ns"] = contact_sums
    stage_id = UsdUtils.StageCache.Get().Insert(stage).ToLongInt()
    interface = omni.physx.get_physx_simulation_interface()
    interface.attach_stage(stage_id)
    interface.simulate(DT, 0.)
    interface.fetch_results()
    sim = tensors.create_simulation_view("numpy", stage_id=stage_id)
    assert sim.device_ordinal == -1, sim.device_ordinal
    art = sim.create_articulation_view("/World" + meta["articulation"])
    assert art.count == 1
    names = list(art.shared_metatype.dof_names)
    links = list(art.shared_metatype.link_names)
    assert set(names) == set(meta["joints"])
    qtarget = art.get_dof_positions().copy()
    qtarget.fill(0)
    index = np.asarray([0], dtype=np.uint32)
    t = 0.
    def tick(num=1):
        nonlocal t
        for _ in range(num):
            art.set_dof_position_targets(qtarget, index)
            interface.simulate(DT, t)
            interface.fetch_results()
            t += DT
    output.update(names=names, links=links, cpu_device=sim.device_ordinal, independent_actions=sum(
        x["driven"] for x in meta["joints"].values()), dt=DT, dock_xyz=dock, yaw_deg=30)
    urdf = ET.parse(HERE / "l1_sdk_resolved.urdf").getroot()
    basepose = transform(dock, Rotation.from_euler("z",30,degrees=True)) @ transform([0,0,0.25238759219331547])
    def measure():
        poses = art.get_link_transforms()[0].copy()
        vals = art.get_dof_positions()[0].copy()
        state = dict(zip(names, vals.tolist()))
        expected = fk(urdf, state, basepose)
        errors = {}
        angles = {}
        for name, pose in zip(links, poses):
            errors[name] = float(np.linalg.norm(expected[name][:3,3] - pose[:3]))
            angles[name] = float((Rotation.from_matrix(expected[name][:3,:3]).inv() *
                                  Rotation.from_quat(pose[3:])).magnitude())
        return dict(joints=state, max_fk_translation_m=max(errors.values()), max_fk_angle_rad=max(angles.values()),
                    torso=poses[links.index("xarm_body_link0")].tolist())
    # The CAD torso intersects the unpowered zero pose in the shoulder-down
    # configuration. Use a collision-clear reset posture for actuator isolation.
    from scipy.optimize import least_squares
    for side, y in [("left", .30), ("right", -.30)]:
        arm_names = [f"xarm_{side}_joint{i}" for i in range(1,8)]
        bounds = np.asarray([[float(meta["joints"][n]["limits"][k]) for n in arm_names] for k in ["lower","upper"]])
        def pose_error(v):
            state = dict.fromkeys(names, 0.)
            state.update(zip(arm_names,v))
            m = fk(urdf,state,transform([0,0,.252387592193]))[f"xarm_{side}_hand_tcp"]
            return np.r_[m[:3,3]-[.28,y,.59], .3*Rotation.from_matrix(np.diag([1,-1,-1]) @ m[:3,:3]).as_rotvec()]
        best = None
        right_seed = np.array([.65,.93,-.96,1.17,1.22,-.14,-1.21])
        sign = np.array([-1,-1,-1,1,-1,-1,-1]) if side == "left" else np.ones(7)
        for seed in [right_seed * sign]:
            sol = least_squares(pose_error,seed,bounds=bounds,max_nfev=150)
            if best is None or sol.cost < best.cost:
                best = sol
            if best.cost < 1e-10:
                break
        assert best.cost < 1e-8, (side, best.fun)
        for n, val in zip(arm_names,best.x):
            qtarget[0,names.index(n)] = val
        for num in [1,2]:
            qtarget[0,names.index(f"xarm_{side}_finger_joint{num}")] = .042 if args.fixture else .012
    phase = "reset_settle"
    art.set_dof_positions(qtarget.copy(),index)
    art.set_dof_velocities(np.zeros_like(qtarget),index)
    baseline = qtarget.copy()
    output["reset_targets"] = dict(zip(names, baseline[0].tolist()))
    output["drive_debug"] = {}
    for method in ["get_dof_stiffnesses", "get_dof_dampings", "get_dof_armatures", "get_dof_max_forces", "get_dof_limits"]:
        if hasattr(art,method):
            output["drive_debug"][method] = getattr(art,method)()[0].tolist()
    initial_trace = []
    for _ in range(50):
        tick()
        initial_trace.append(dict(q=art.get_dof_positions()[0].tolist(), dq=art.get_dof_velocities()[0].tolist()))
    output["initial_trace"] = initial_trace
    phase = "home_hold"
    tick(30)
    output["home"] = measure()
    phase = "probe"
    if args.backstops:
        from fixture import run_backstops
        run_backstops(setup, art, sim, links, names, tick, qtarget, output)
        return
    if args.fixture:
        from fixture import run_fixture
        run_fixture(setup, art, sim, links, names, tick, qtarget, output)
        return
    probes = []
    output["probes"] = probes
    for i, name in enumerate(names):
        if not meta["joints"][name]["driven"]:
            continue
        before = measure()
        target = .022 if "finger" in name else .12
        qtarget[0,i] = baseline[0,i] + target
        tick(40)
        actual = measure()
        probes.append(dict(name=name, target=target, delta=actual["joints"][name]-before["joints"][name], **actual))
        qtarget[0,i] = baseline[0,i]
        tick(40)
    for i,name in enumerate(names):
        if meta["joints"][name]["driven"]:
            qtarget[0,i] = baseline[0,i] + (.018 if "finger" in name else .1)
    tick(90)
    both = measure()
    output["both"] = both
    checks = {
        "arm_probes": all(abs(p["delta"] - p["target"]) < 0.015 for p in probes if "finger" not in p["name"]),
        "finger_probes": all(abs(p["delta"] - p["target"]) < 0.002 and
                             abs(p["joints"][p["name"][:-1]+"2"] - p["joints"][p["name"]]) < .001
                             for p in probes if "finger" in p["name"]),
        "synchronous": all(abs(v - baseline[0,names.index(n)] - (.018 if "finger" in n else .1)) < (.002 if "finger" in n else .015)
                           for n,v in both["joints"].items()),
        "fk": all(m["max_fk_translation_m"] < .001 and m["max_fk_angle_rad"] < .005
                  for m in [output["home"], *probes, both]),
    }
    output["checks"] = checks
    if not all(checks.values()):
        raise ValueError(checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fixture-offset-x", type=float, default=0.)
    parser.add_argument("--backstops", action="store_true")
    parser.add_argument("--fixture-side", choices=["left","right"], default="right")
    parser.add_argument("--meta", type=Path, default=HERE / "asset.json")
    parser.add_argument("--fixture", action="store_true")
    parser.add_argument("--isolate-collisions", action="store_true")
    args = parser.parse_args()
    output = {"passed":False}
    app = None
    try:
        app = launch()
        main(args, app, output)
        output["passed"] = True
    except Exception:
        output["error"] = traceback.format_exc()
        print(output["error"], flush=True)
    finally:
        args.output.write_text(json.dumps(output, indent=2))
        if app:
            app.close()
    raise SystemExit(0 if output["passed"] else 1)
