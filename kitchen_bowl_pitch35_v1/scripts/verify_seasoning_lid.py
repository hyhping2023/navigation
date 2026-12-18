"""Fixed-dock L1 contact trial for the removable sugar-jar lid in the full kitchen."""
import argparse
import hashlib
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
from kitchen_eval.runner import DT, FRAME, ITEMS, save
from kitchen_eval.suite_plant import ContactSampler, L1, TORSO


def run(progress):
    import omni.physics.tensors as tensors
    import omni.usd
    from omni.physx import get_physx_simulation_interface
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdUtils

    scene = ROOT / "scene/kitchen.usda"
    plan_file = ROOT / "validation/seasoning_reach.json"
    plan = json.loads(plan_file.read_text())["targets"]["SugarLid"]
    ctx = omni.usd.get_context()
    if not ctx.open_stage(str(scene)):
        raise RuntimeError("Could not open canonical kitchen")
    stage = ctx.get_stage()
    if stage.GetCompositionErrors():
        raise RuntimeError(str(stage.GetCompositionErrors()))
    stage.SetEditTarget(stage.GetSessionLayer())
    base = stage.GetPrimAtPath(FRAME+"/RobotDock")
    base.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*plan["dock_xy_m"],0))
    base.GetAttribute("xformOp:rotateZ").Set(plan["dock_yaw_deg"])
    cache = UsdGeom.XformCache()
    anchor = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(TORSO))
    weld = UsdPhysics.FixedJoint(stage.GetPrimAtPath(L1+"/SDKModel/Physics/parked_base"))
    weld.GetLocalPos0Attr().Set(Gf.Vec3f(anchor.ExtractTranslation()))
    weld.GetLocalRot0Attr().Set(Gf.Quatf(anchor.ExtractRotationQuat()))
    frame = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(FRAME)).GetInverse()
    physics = get_physx_simulation_interface()
    layer = PhysxSchema.PhysxSceneAPI.Apply(stage.GetPrimAtPath("/World/PhysicsScene"))
    layer.CreateEnableGPUDynamicsAttr(False)
    layer.CreateBroadphaseTypeAttr("MBP")
    layer.CreateTimeStepsPerSecondAttr(120)
    stage_id = UsdUtils.StageCache.Get().Insert(stage).ToLongInt()
    sampler = ContactSampler(stage, stage_id)
    physics.attach_stage(stage_id)
    try:
        physics.simulate(DT, 0.)
        physics.fetch_results()
        sim = tensors.create_simulation_view("numpy", stage_id=stage_id)
        assert sim.device_ordinal == -1
        art = sim.create_articulation_view(TORSO)
        names = list(art.shared_metatype.dof_names)
        views = {n:sim.create_rigid_body_view(ITEMS+"/"+n) for n in
                 ("SugarLid","SugarJar","SaltShaker","SugarCube1","SugarCube2","SugarCube3")}
        assert art.count == 1 and all(v.count == 1 for v in views.values())
        def positions():
            return {n:np.array(frame.Transform(Gf.Vec3d(*view.get_transforms()[0,:3].tolist())))
                    for n,view in views.items()}

        joints = [names.index(f"xarm_right_joint{i}") for i in range(1,8)]
        jaw = [names.index(f"xarm_right_finger_joint{i}") for i in (1,2)]
        home = json.loads((ROOT/"robot/home.json").read_text())
        cmd = np.array([[home.get(n,.035) for n in names]], np.float32)
        idx = np.array([0], np.uint32)
        opening = .025  # 46.6 mm free aperture around the 16 mm handle
        pre = np.array(plan["poses"][-1]["q_rad"])
        grasp = np.array(plan["poses"][0]["q_rad"])
        cmd[0,joints] = pre
        cmd[0,jaw] = opening
        art.set_dof_positions(cmd.copy(),idx)
        art.set_dof_velocities(np.zeros_like(cmd),idx)
        pad = np.array(plan["pad_target_layout_m"])
        d = np.array(plan["approach_axis_layout"])
        y = np.array(plan["jaw_axis_layout"])
        dock = np.r_[plan["dock_xy_m"],0.]
        rot = zm(-180) @ np.column_stack((np.cross(y,d),y,d))
        arm = SDKArm("right")
        def target(point, seed):
            goal = zm(-180) @ (point - .009*d - dock)
            def residual(q):
                T,links = arm.pose(q)
                return np.r_[T[:3,3]-goal,.17*Rotation.from_matrix(rot.T@T[:3,:3]).as_rotvec(),
                             max(0.,.13+links[2,1])]
            return least_squares(residual,seed,bounds=arm.bounds,max_nfev=120).x

        trace = []
        unsafe = {}
        tick = 0
        def advance(label, position, gap, count):
            nonlocal tick
            before=cmd.copy()
            goal=before.copy()
            goal[0,joints]=position
            goal[0,jaw]=[gap,0.]
            for k in range(1,count+1):
                t = k/count
                cmd[:] = before+(goal-before)*(t*t*(3-2*t))
                art.set_dof_position_targets(cmd,idx)
                tick += 1
                physics.simulate(DT,tick*DT)
                physics.fetch_results()
                observation = sampler.read()
                xyz = positions()
                pairs = observation["robot_contacts"]
                handle_fingers = sorted({finger for a,b in pairs for finger in ("left","right")
                    if f"/xarm_right_{finger}_finger/" in a and b == ITEMS+"/SugarLid/Handle"})
                for a,b in pairs:
                    if b.startswith(ITEMS+"/") and not (b == ITEMS+"/SugarLid/Handle"
                            and any(f"/xarm_right_{s}_finger/" in a for s in ("left","right"))):
                        unsafe[b] = unsafe.get(b,0)+1
                trace.append(dict(t=tick*DT, phase=label, lid=xyz["SugarLid"].tolist(),
                    jar=xyz["SugarJar"].tolist(), handle_fingers=handle_fingers,
                    opposed="SugarLid" in observation["hands"]["right"],
                    jar_support=("SugarLid","SugarJar") in observation["support"],
                    supports=[p for n,p in observation["support"] if n=="SugarLid"],
                    touched="SugarLid" in observation["touched"]))
            last=trace[-1]
            progress(dict(last_phase=label, t=last["t"], lid_xyz_m=last["lid"],
                          opposed=last["opposed"], jar_support=last["jar_support"]))
        # Stage only the initial chassis and joint configuration. From this point
        # onwards neither the articulation nor any item receives a pose write.
        advance("pregrasp",pre,opening,120)
        start = positions()
        centre = pad + start["SugarLid"] - np.array([1.105,2.198,.806])
        grasp = target(centre,grasp)
        near = target(centre-.03*d,grasp)
        lift = target(centre-.124*d,pre)
        advance("approach",near,opening,70)
        advance("approach",grasp,opening,90)
        advance("close",grasp,0.,100)
        advance("lift",near,0.,75)
        advance("lift",pre,0.,95)
        advance("lift",lift,0.,100)
        advance("hold",lift,0.,100)
        # Correct small accumulated slip by observing the lid and jar frames.
        advance("return",pre,0.,100)
        advance("return",near,0.,90)
        current = positions()
        held_goal = centre-.03*d
        seat = current["SugarJar"] + [0.,0.,.0507]
        release = target(held_goal + seat-current["SugarLid"], grasp)
        advance("seat",release,0.,110)
        advance("open",release,opening,75)
        advance("withdraw",pre,opening,95)
        advance("settled",pre,opening,90)
        end=positions()
        hold=[r for r in trace if r["phase"]=="hold"]
        rest=[r for r in trace if r["phase"]=="settled"]
        rise=min(r["lid"][2]-start["SugarLid"][2] for r in hold)
        bilateral=sum(r["opposed"] and len(r["handle_fingers"])==2 for r in hold)/len(hold)
        gap=end["SugarLid"]-end["SugarJar"]
        drift={n:float(np.linalg.norm(end[n]-start[n])) for n in views if n!="SugarLid"}
        checks=dict(lid_lifted=rise>.045, held_by_both_handle_contacts=bilateral>.90,
                    hold_free_of_external_support=all(set(r["supports"])<={"Robot"} for r in hold),
                    released_on_rim=all(r["jar_support"] and not r["touched"] for r in rest)
                        and np.linalg.norm(gap[:2])<.005 and abs(gap[2]-.050)<.004,
                    other_items_stable=max(drift.values())<.012,
                    other_item_contacts_absent=not unsafe)
        files=("scene/kitchen.usda","assets/seasonings.usda","robot/l1_bimanual.usda",
               "validation/seasoning_reach.json","scripts/verify_seasoning_lid.py",
               "kitchen_eval/suite_plant.py")
        return dict(completed=True, passed=bool(all(checks.values())), checks={k:bool(v) for k,v in checks.items()},
            procedure="Full kitchen, anchored L1 at the measured side dock, right arm staged in pregrasp. "
                      "Subsequent motion uses only SDK arm and jaw targets. Jar, lid and contents remain dynamic.",
            hz=120, cpu_physx=True, dock_xy_m=plan["dock_xy_m"], yaw_deg=180,
            minimum_held_lift_m=rise, bilateral_hold_fraction=bilateral,
            lid_relative_to_jar_at_rest_m=gap.tolist(), other_item_drift_m=drift,
            other_robot_item_contact_ticks=unsafe, trace=trace,
            sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in files})
    finally:
        sampler.subscription = None
        physics.detach_stage()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu",type=int,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    gpu=subprocess.check_output(["nvidia-smi","-i",str(args.gpu),"--query-gpu=uuid",
                                 "--format=csv,noheader"],text=True).strip()
    os.environ.update(CUDA_VISIBLE_DEVICES=gpu,CUDA_DEVICE_ORDER="PCI_BUS_ID")
    from isaacsim import SimulationApp
    app=SimulationApp({"headless":True,"active_gpu":args.gpu,"physics_gpu":0,"multi_gpu":False,
        "disable_viewport_updates":True,"extra_args":["--/physics/updateToUsd=false","--enable","omni.physx.tensors"]},
        experience="/home/ubuntu/IsaacLab/apps/isaaclab.python.headless.kit")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    latest=dict(completed=False,passed=False,last_phase="starting")
    save(args.output,latest)
    def progress(fields):
        latest.update(fields)
        save(args.output,latest)
        print("L1 lid",fields,flush=True)
    try:
        result=run(progress)
        save(args.output,result)
        print(result["checks"],result["minimum_held_lift_m"],result["bilateral_hold_fraction"],flush=True)
    except BaseException:
        latest["error"]=traceback.format_exc()
        save(args.output,latest)
        print(latest["error"],file=sys.stderr,flush=True)
        sys.stdout.flush()
        os._exit(1)
    if not result["passed"]:
        # Kit fast shutdown can terminate the interpreter with status zero.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    app.close()
