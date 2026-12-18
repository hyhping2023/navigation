"""Fixed-dock L1 pick of one loose rock-sugar crystal with a staged open jar and receiving bowl."""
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

sys.path.insert(0,str(ROOT))
from kitchen_eval.runner import DT, FRAME, ITEMS, save
from kitchen_eval.suite_plant import ContactSampler, L1, TORSO

CUBE = "SugarCube2"
BOWL = "BowlSmall"
NEIGHBOURS = ("SugarCube1","SugarCube3")
BOWL_XYZ = (1.140,2.386,.750)
LID_XYZ = (1.090,2.590,.754)


def run(progress):
    import omni.physics.tensors as tensors
    import omni.usd
    from omni.physx import get_physx_simulation_interface
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdUtils

    plan_path = ROOT/"validation/seasoning_reach.json"
    plan = json.loads(plan_path.read_text())["targets"][CUBE]
    ctx=omni.usd.get_context()
    if not ctx.open_stage(str(ROOT/"scene/kitchen.usda")):
        raise RuntimeError("Cannot open canonical kitchen")
    stage=ctx.get_stage()
    if stage.GetCompositionErrors():
        raise RuntimeError(str(stage.GetCompositionErrors()))
    stage.SetEditTarget(stage.GetSessionLayer())
    base=stage.GetPrimAtPath(FRAME+"/RobotDock")
    base.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*plan["dock_xy_m"],0))
    base.GetAttribute("xformOp:rotateZ").Set(float(plan["dock_yaw_deg"]))
    for n,xyz in (("SugarLid",LID_XYZ),(BOWL,BOWL_XYZ)):
        stage.GetPrimAtPath(ITEMS+"/"+n).GetAttribute("xformOp:translate").Set(Gf.Vec3d(*xyz))
    cache=UsdGeom.XformCache()
    anchor=cache.GetLocalToWorldTransform(stage.GetPrimAtPath(TORSO))
    weld=UsdPhysics.FixedJoint(stage.GetPrimAtPath(L1+"/SDKModel/Physics/parked_base"))
    weld.GetLocalPos0Attr().Set(Gf.Vec3f(anchor.ExtractTranslation()))
    weld.GetLocalRot0Attr().Set(Gf.Quatf(anchor.ExtractRotationQuat()))
    inverse=cache.GetLocalToWorldTransform(stage.GetPrimAtPath(FRAME)).GetInverse()
    layer=PhysxSchema.PhysxSceneAPI.Apply(stage.GetPrimAtPath("/World/PhysicsScene"))
    layer.CreateEnableGPUDynamicsAttr(False)
    layer.CreateBroadphaseTypeAttr("MBP")
    layer.CreateTimeStepsPerSecondAttr(120)
    stage_id=UsdUtils.StageCache.Get().Insert(stage).ToLongInt()
    sampler=ContactSampler(stage,stage_id)
    physics=get_physx_simulation_interface()
    physics.attach_stage(stage_id)
    try:
        physics.simulate(DT,0.)
        physics.fetch_results()
        sim=tensors.create_simulation_view("numpy",stage_id=stage_id)
        assert sim.device_ordinal==-1
        art=sim.create_articulation_view(TORSO)
        views={n:sim.create_rigid_body_view(ITEMS+"/"+n) for n in (CUBE,BOWL,"SugarJar","SaltShaker","SugarLid",*NEIGHBOURS)}
        assert art.count==1 and all(v.count==1 for v in views.values())
        def pos(n):
            return np.array(inverse.Transform(Gf.Vec3d(*views[n].get_transforms()[0,:3].tolist())))
        side=plan["arm"]
        robot=SDKArm(side)
        dock=np.r_[plan["dock_xy_m"],0.]
        approach=np.array(plan["approach_axis_layout"])
        jaw_axis=np.array(plan["jaw_axis_layout"])
        back=zm(-plan["dock_yaw_deg"])
        orientation=back@np.column_stack((np.cross(jaw_axis,approach),jaw_axis,approach))
        seed=np.array(plan["poses"][-1]["q_rad"])
        def solve(pad,last):
            goal=back@(pad-.009*approach-dock)
            def residual(q):
                mat,links=robot.pose(q)
                return np.r_[mat[:3,3]-goal,.15*Rotation.from_matrix(orientation.T@mat[:3,:3]).as_rotvec(),
                             max(0.,.13+links[2,1])]
            fit=least_squares(residual,last,bounds=robot.bounds,max_nfev=150)
            if np.linalg.norm(fit.fun[:3])>.006:
                raise RuntimeError(f"Unreachable commanded pad point {pad}; residual {fit.fun[:3]}")
            return fit.x
        names=list(art.shared_metatype.dof_names)
        joints=[names.index(f"xarm_{side}_joint{i}") for i in range(1,8)]
        jaw=[names.index(f"xarm_{side}_finger_joint{i}") for i in (1,2)]
        available=plan["jaw_open_and_contact_joint_m"][0]
        home=json.loads((ROOT/"robot/home.json").read_text())
        cmd=np.array([[home.get(n,.035) for n in names]],np.float32)
        idx=np.array([0],np.uint32)
        cmd[0,joints]=seed
        cmd[0,jaw]=available
        art.set_dof_positions(cmd.copy(),idx)
        art.set_dof_velocities(np.zeros_like(cmd),idx)
        trace=[]; other_contacts={}; tick=0
        def advance(label,target,gripper,count):
            nonlocal tick
            before=cmd.copy(); goal=cmd.copy()
            goal[0,joints]=target
            goal[0,jaw]=[gripper,0.]
            for k in range(1,count+1):
                t=k/count
                cmd[:]=before+(goal-before)*(t*t*(3-2*t))
                art.set_dof_position_targets(cmd,idx)
                tick+=1
                physics.simulate(DT,tick*DT)
                physics.fetch_results()
                facts=sampler.read()
                pads=set()
                for a,b in facts["robot_contacts"]:
                    if b==ITEMS+"/"+CUBE+"/Crystal":
                        for digit in ("left","right"):
                            if f"xarm_{side}_{digit}_finger/" in a: pads.add(digit)
                    elif b.startswith(ITEMS+"/"):
                        other_contacts[b]=other_contacts.get(b,0)+1
                supports=[p for n,p in facts["support"] if n==CUBE]
                trace.append(dict(t=tick*DT,phase=label,xyz=pos(CUBE).tolist(),supports=supports,
                         finger_contacts=sorted(pads),opposed=CUBE in facts["hands"][side],
                         touched=CUBE in facts["touched"], neighbours_in_jar=all(
                                (n,"SugarJar") in facts["support"] for n in NEIGHBOURS)))
            progress(dict(phase=label,t=trace[-1]["t"],xyz=trace[-1]["xyz"],
                          opposed=trace[-1]["opposed"],support=trace[-1]["supports"]))
        advance("settle_open_jar",seed,available,130)
        start={n:pos(n) for n in views}
        pad=start[CUBE]+[0.,0.,.003]
        grasp=solve(pad,np.array(plan["poses"][0]["q_rad"]))
        approach_q=solve(pad+[0,0,.025],grasp)
        advance("approach",approach_q,available,75)
        advance("approach",grasp,available,85)
        advance("close",grasp,0.,95)
        advance("lift",approach_q,0.,90)
        lift=solve(pad+[0,0,.077],seed)
        advance("lift",lift,0.,120)
        advance("hold_clear_of_jar",lift,0.,100)
        bowl=start[BOWL]
        # Carry above the jar and bowl rims, then release just above the receiver.
        current=lift
        for point in (pad+[.024,.048,.100],bowl+[0,-.046,.125],bowl+[0,-.008,.090]):
            current=solve(point,current)
            advance("carry",current,0.,115)
        advance("release_over_bowl",current,.025,75)
        retreat=solve(bowl+[.015,-.008,.114],current)
        advance("withdraw",retreat,.025,80)
        advance("settled_in_bowl",retreat,.025,110)
        end={n:pos(n) for n in views}
        hold=[r for r in trace if r["phase"]=="hold_clear_of_jar"]
        rest=[r for r in trace if r["phase"]=="settled_in_bowl"]
        bilateral=sum(r["opposed"] and len(r["finger_contacts"])==2 for r in hold)/len(hold)
        held_min=min(r["xyz"][2]-start[CUBE][2] for r in hold)
        min_rim=min(r["xyz"][2]-.0125-start["SugarJar"][2]-.050 for r in hold)
        receiver=end[CUBE]-end[BOWL]
        drift={n:float(np.linalg.norm(end[n]-start[n])) for n in views if n!=CUBE}
        checks=dict(initial_crystal_in_jar="SugarJar" in next(r for r in reversed(trace) if r["phase"]=="settle_open_jar")["supports"],
            opposed_fingers_holding=bilateral>.90, cube_lifted_fully_above_rim=min_rim>.01,
            no_external_support_while_held=all(set(r["supports"])<={"Robot"} for r in hold),
            delivered_to_bowl=(all(BOWL in r["supports"] and not r["touched"] for r in rest)
                and np.linalg.norm(receiver[:2])<.063 and 0.<receiver[2]<.064),
            neighbours_retained=all(r["neighbours_in_jar"] for r in rest),
            other_props_stable=max(drift.values())<.012)
        files=("scene/kitchen.usda","assets/seasonings.usda","assets/tableware.usda","robot/l1_bimanual.usda",
               "validation/seasoning_reach.json","scripts/verify_seasoning_cube.py","kitchen_eval/suite_plant.py")
        return dict(completed=True,passed=bool(all(checks.values())),checks={k:bool(v) for k,v in checks.items()},
           staged={"fixed_dock_xy_m":plan["dock_xy_m"],"yaw_deg":180,"arm_initial":"pregrasp",
                   "lid_on_TableB_m":LID_XYZ,"BowlSmall_on_TableB_m":BOWL_XYZ},
           scope="Real SDK right arm and jaw targets from a staged pregrasp, jar already open and bowl nearby. "
                 "The three crystals retain their canonical initial poses and respond only to contact and gravity.",
           physics="CPU PhysX",hz=120,target=CUBE,receiver=BOWL,hold_ticks=len(hold),
           min_held_lift_m=held_min,min_bottom_clearance_over_jar_rim_m=min_rim,opposed_hold_fraction=bilateral,
           released_xyz_relative_to_bowl_m=receiver.tolist(),other_prop_drift_m=drift,
           other_robot_prop_contact_ticks=other_contacts,trace=trace,
           sha256={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files})
    finally:
        sampler.subscription=None
        physics.detach_stage()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu",type=int,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    gpu=subprocess.check_output(["nvidia-smi","-i",str(args.gpu),"--query-gpu=uuid","--format=csv,noheader"],text=True).strip()
    os.environ.update(CUDA_VISIBLE_DEVICES=gpu,CUDA_DEVICE_ORDER="PCI_BUS_ID")
    from isaacsim import SimulationApp
    app=SimulationApp({"headless":True,"active_gpu":args.gpu,"physics_gpu":0,"multi_gpu":False,
        "disable_viewport_updates":True,"extra_args":["--/physics/updateToUsd=false","--enable","omni.physx.tensors"]},
        experience="/home/ubuntu/IsaacLab/apps/isaaclab.python.headless.kit")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    latest=dict(completed=False,passed=False,phase="starting")
    save(args.output,latest)
    def progress(fields):
        latest.update(fields); save(args.output,latest)
        print("L1 sugar cube",fields,flush=True)
    try:
        result=run(progress)
        save(args.output,result)
        print(result["checks"],"min held lift",result["min_held_lift_m"],flush=True)
    except BaseException:
        latest["error"]=traceback.format_exc()
        save(args.output,latest)
        print(latest["error"],file=sys.stderr,flush=True)
        sys.stdout.flush(); os._exit(1)
    if not result["passed"]:
        sys.stdout.flush();sys.stderr.flush();os._exit(1)
    app.close()
