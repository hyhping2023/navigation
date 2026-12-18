"""PhysX check of a fixed-dock L1 grasping, dispensing, and returning the salt shaker."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from fridge_ik import ROOT, SDKArm, zm

sys.path.insert(0, str(ROOT))
from kitchen_eval.runner import DT, FRAME, ITEMS, save, sha
from kitchen_eval.seasoning import SALT_DOSE_G, STATION_BODIES, SeasoningStation
from kitchen_eval.suite_plant import ContactSampler, L1, TORSO, salt_raycast
from kitchen_eval.suite_sim import inside_supported, VESSELS


def run(output):
    import omni.physics.tensors as tensors
    import omni.usd
    from omni.physx import get_physx_simulation_interface
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdUtils

    plan = json.loads((ROOT / "validation/seasoning_reach.json").read_text())["targets"]["SaltShaker"]
    ctx = omni.usd.get_context()
    if not ctx.open_stage(str(ROOT / "scene/kitchen.usda")):
        raise RuntimeError("Cannot open the canonical kitchen")
    stage = ctx.get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    if stage.GetCompositionErrors():
        raise RuntimeError(str(stage.GetCompositionErrors()))
    dock = np.r_[plan["dock_xy_m"], 0.]
    base = stage.GetPrimAtPath(FRAME + "/RobotDock")
    base.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*dock))
    base.GetAttribute("xformOp:rotateZ").Set(plan["dock_yaw_deg"])
    # Privileged setup only: put the unrestrained pot on a reachable bare part
    # of the stove table and one real uncut tomato inside it. The shaker and
    # tray retain the common reset. The passive items receive no policy drives.
    pot0 = np.array([1.145, 1.815, .752])
    tomato0 = pot0 + [.028, .009, .015]
    for name, point in (("Pot", pot0), ("TomatoLeft", tomato0)):
        stage.GetPrimAtPath(ITEMS + "/" + name).GetAttribute("xformOp:translate").Set(Gf.Vec3d(*point))
    cache = UsdGeom.XformCache()
    anchor = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(TORSO))
    weld = UsdPhysics.FixedJoint(stage.GetPrimAtPath(L1 + "/SDKModel/Physics/parked_base"))
    weld.GetLocalPos0Attr().Set(Gf.Vec3f(anchor.ExtractTranslation()))
    weld.GetLocalRot0Attr().Set(Gf.Quatf(anchor.ExtractRotationQuat()))
    frame = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(FRAME))
    forward, inv = np.array(frame), np.array(frame.GetInverse())
    q = frame.ExtractRotationQuat()
    layout_rot = Rotation.from_quat([*q.GetImaginary(), q.GetReal()])
    cfg = PhysxSchema.PhysxSceneAPI.Apply(stage.GetPrimAtPath("/World/PhysicsScene"))
    cfg.CreateEnableGPUDynamicsAttr(False)
    cfg.CreateBroadphaseTypeAttr("MBP")
    cfg.CreateTimeStepsPerSecondAttr(120)
    station = SeasoningStation.from_stage(stage)
    ray = salt_raycast(forward)
    sid = UsdUtils.StageCache.Get().Insert(stage).ToLongInt()
    contacts = ContactSampler(stage, sid)
    physics = get_physx_simulation_interface()
    physics.attach_stage(sid)
    try:
        physics.simulate(DT, 0.)
        physics.fetch_results()
        sv = tensors.create_simulation_view("numpy", stage_id=sid)
        assert sv.device_ordinal == -1
        art = sv.create_articulation_view(TORSO)
        views = {n: sv.create_rigid_body_view(ITEMS + "/" + n) for n in (*STATION_BODIES, *VESSELS, "TomatoLeft")}
        assert art.count == 1 and all(v.count == 1 for v in views.values())
        names = list(art.shared_metatype.dof_names)
        joints = [names.index(f"xarm_left_joint{i}") for i in range(1, 8)]
        jaw = [names.index(f"xarm_left_finger_joint{i}") for i in (1, 2)]
        idx = np.array([0], np.uint32)
        home = json.loads((ROOT / "robot/home.json").read_text())
        cmd = np.array([[home.get(n, .035) for n in names]], np.float32)
        pre, grasp = (np.array(plan["poses"][i]["q_rad"]) for i in (-1, 0))
        opening = .036
        cmd[0, joints], cmd[0, jaw] = pre, opening
        art.set_dof_positions(cmd.copy(), idx)
        art.set_dof_velocities(np.zeros_like(cmd), idx)
        arm = SDKArm("left")
        down = np.array(plan["approach_axis_layout"])
        y = np.array(plan["jaw_axis_layout"])
        rotation = np.column_stack((np.cross(y, down), y, down))
        center = np.array(plan["pad_target_layout_m"])
        def target(point, rot, seed):
            orient = zm(-180) @ rot
            goal = zm(-180) @ (point - dock - .009 * rot[:, 2])
            def residual(q):
                T, links = arm.pose(q)
                return np.r_[T[:3, 3] - goal, .15 * Rotation.from_matrix(orient.T @ T[:3, :3]).as_rotvec(),
                             min(0., links[2, 1] - .085)]
            return least_squares(residual, seed, bounds=arm.bounds, max_nfev=100).x

        trace, poses, checkpoints = [], {}, {}
        def advance(phase, goal, gap, count):
            before, after = cmd.copy(), cmd.copy()
            after[0, joints] = goal
            after[0, jaw] = [gap, 0.]
            for i in range(1, count+1):
                u = i / count
                cmd[:] = before + (after - before) * (u*u*(3-2*u))
                art.set_dof_position_targets(cmd, idx)
                now = (len(trace)+1) * DT
                physics.simulate(DT, now)
                physics.fetch_results()
                for n, view in views.items():
                    p = view.get_transforms()[0]
                    xyz = p[:3] @ inv[:3, :3] + inv[3, :3]
                    quat = (layout_rot.inv() * Rotation.from_quat(p[3:])).as_quat()
                    poses[n] = np.r_[xyz, quat]
                facts = contacts.read()
                facts["contents"] = inside_supported(poses, facts["support"])
                facts["active_foods"] = ["TomatoLeft"]
                s = station.step(DT, poses, facts, ray)
                grips = sorted({digit for a,b in facts["robot_contacts"] for digit in ("left", "right")
                                if f"/xarm_left_{digit}_finger/" in a and b.startswith(ITEMS+"/SaltShaker/")})
                other_contacts = sorted({b for a,b in facts["robot_contacts"] if b.startswith(ITEMS+"/")
                    and not (b.startswith(ITEMS+"/SaltShaker/") and any(
                        f"/xarm_left_{digit}_finger/" in a for digit in ("left", "right")))})
                trace.append(dict(t=now, phase=phase, shaker=poses["SaltShaker"].tolist(),
                    support=[p for n,p in facts["support"] if n == "SaltShaker"], digits=grips,
                    opposed="SaltShaker" in facts["hands"]["left"], lifted=s["salt_lifted"], in_tray=s["salt_in_tray"],
                    food=s["food_ids"], dose_g=s["pot_step_g"], pot_g=s["pot_g"], spill_g=s["spilled_g"],
                    remaining_g=s["remaining_g"], outlet_down=s["outlet_down"], outlet=s["outlet_xyz"],
                    hit=s["first_hit"], other_contacts=other_contacts))
            t = trace[-1]
            checkpoints[phase] = {k:t[k] for k in ("t","shaker","opposed","lifted","in_tray","food","pot_g","spill_g","outlet_down","hit")}
            print("SALT", phase, "held", t["opposed"], "z", round(t["shaker"][2], 4),
                  "down", round(t["outlet_down"], 2), "dose", round(t["pot_g"], 3), "spill", round(t["spill_g"], 3), flush=True)
            save(output, dict(completed=False, checkpoints=checkpoints))
        advance("reset", pre, opening, 120)
        start = {n:p[:3].copy() for n,p in poses.items()}
        center += start["SaltShaker"] - [1.105, 2.055, .756]
        grasp = target(center, rotation, grasp)
        near = target(center - .035 * down, rotation, grasp)
        lift = target(center - .112 * down, rotation, pre)
        advance("approach", near, opening, 70)
        advance("engage", grasp, opening, 90)
        advance("close", grasp, 0., 100)
        advance("lift", near, 0., 75)
        advance("raise", pre, 0., 80)
        advance("lift_hold", lift, 0., 110)
        pour_center = np.array([1.14, 1.89, 1.005])
        dest = target(pour_center, rotation, lift)
        advance("carry", dest, 0., 170)
        waypoints = [dest]
        for angle in (25, 50, 75, 100, 125):
            rot = Rotation.from_euler("x", angle, degrees=True).as_matrix() @ rotation
            waypoints.append(target(pour_center, rot, waypoints[-1]))
            advance("tilt_"+str(angle), waypoints[-1], 0., 70)
        advance("pour", waypoints[-1], 0., 100)
        for i, point in enumerate(reversed(waypoints[:-1])):
            advance("right_"+str(i), point, 0., 75)
        advance("return", lift, 0., 175)
        advance("lower", near, 0., 100)
        # Use measured shaker displacement for final upright set-down.
        delta = start["SaltShaker"] + [0.,0.,.001] - poses["SaltShaker"][:3]
        release = target(center - .035 * down + delta, rotation, grasp)
        advance("place", release, 0., 100)
        advance("open", release, opening, 80)
        advance("retreat", pre, opening, 90)
        advance("settled", pre, opening, 90)
        hold = [r for r in trace if r["phase"]=="lift_hold"][-50:]
        release_frames = [r for r in trace if r["phase"]=="settled"]
        doses = [r for r in trace if r["dose_g"] > 0.]
        effective = sum(r["dose_g"] for r in doses if r["opposed"] and r["digits"] == ["left","right"]
                        and "TomatoLeft" in r["food"])
        rise = min(r["shaker"][2]-start["SaltShaker"][2] for r in hold)
        unsupported = sum(r["lifted"] and r["digits"] == ["left","right"] and set(r["support"]) <= {"Robot"} for r in hold) / len(hold)
        unsafe = sorted({p for r in trace for p in r["other_contacts"]})
        checks = dict(initial_stocked=checkpoints["reset"]["in_tray"],
                      staged_tomato_in_pot=checkpoints["reset"]["food"]==["TomatoLeft"],
                      lifted_from_tray=rise>.045, bilateral_unsupported_hold=unsupported>.9,
                      tomato_dosed_while_held=effective >= SALT_DOSE_G,
                      no_robot_contact_with_other_items=not unsafe,
                      unassisted_upright_return=all(r["in_tray"] and not r["opposed"] for r in release_frames))
        files=("scripts/verify_seasoning_salt.py","scripts/fridge_ik.py","validation/seasoning_reach.json",
               "scene/kitchen.usda","assets/seasonings.usda","kitchen_eval/seasoning.py","kitchen_eval/suite_plant.py",
               "kitchen_eval/suite_sim.py","robot/l1_bimanual.usda")
        return dict(completed=True, passed=bool(all(checks.values())), checks={k:bool(v) for k,v in checks.items()},
            physics="CPU PhysX", hz=120, dock_xy_m=plan["dock_xy_m"], yaw_deg=180,
            fixture="Anchored L1, left arm initialized at the pregrasp. A passive pot with one tomato is staged on "
                    "the stove table within this fixed dock's reach. After setup only robot joint and jaw targets change.",
            setup_pot_xyz=pot0.tolist(), measured_reset_pot_xyz=start["Pot"].tolist(),
            measured_reset_tomato_xyz=start["TomatoLeft"].tolist(), final_pot_xyz=poses["Pot"][:3].tolist(),
            minimum_held_lift_m=rise,
            unsupported_bilateral_fraction=unsupported, held_dose_g=effective, target_dose_g=SALT_DOSE_G,
            total_pot_g=trace[-1]["pot_g"], spill_g=trace[-1]["spill_g"], other_robot_item_contacts=unsafe,
            final_shaker_xyz=poses["SaltShaker"][:3].tolist(), checkpoints=checkpoints, trace=trace,
            sha256={p:sha(ROOT/p) for p in files})
    finally:
        contacts.subscription=None
        physics.detach_stage()


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu",required=True,type=int)
    cli.add_argument("--output",required=True,type=Path)
    args=cli.parse_args()
    gpu=subprocess.check_output(["nvidia-smi","-i",str(args.gpu),"--query-gpu=uuid","--format=csv,noheader"],text=True).strip()
    os.environ.update(CUDA_VISIBLE_DEVICES=gpu, CUDA_DEVICE_ORDER="PCI_BUS_ID")
    from isaacsim import SimulationApp
    app=SimulationApp({"headless":True,"active_gpu":args.gpu,"physics_gpu":0,"multi_gpu":False,
        "disable_viewport_updates":True,"extra_args":["--/physics/updateToUsd=false","--enable","omni.physx.tensors"]},
        experience="/home/ubuntu/IsaacLab/apps/isaaclab.python.headless.kit")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    save(args.output,dict(completed=False))
    try:
        result=run(args.output)
        save(args.output,result)
        print(result["checks"],result["held_dose_g"],flush=True)
    except BaseException:
        error=traceback.format_exc()
        print(error,file=sys.stderr,flush=True)
        save(args.output,{**json.loads(args.output.read_text()),"error":error})
        os._exit(1)
    if not result["passed"]:
        os._exit(1)
    app.close()
