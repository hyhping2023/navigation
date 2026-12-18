"""Measure two rim grasps and lifts from a single stationary prep-side dock in the complete kitchen."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from fridge_ik import ROOT, SDKArm, zm

FRAME = "/World/KitchenFrame"
BOT = FRAME+"/RobotDock/L1"
BENCH = ROOT / "robot"
DT = 1/120
# Distal pad centre is 9 mm ahead of the SDK TCP; heights here refer to the pad.
TARGETS = {
    "Dicer": ("right", .065, .011, 30, 38, .024),
    "BowlSmall": ("left", .065, .067, 0, 27, .012),
}


def tool_poses(name, origin, dock):
    side,radius,height,angle,tilt,_ = TARGETS[name]
    arm=SDKArm(side)
    theta=np.deg2rad(angle)
    radial=np.array([np.cos(theta),np.sin(theta),0.])
    pad=origin+radial*radius+[0,0,height]
    down=Rotation.from_rotvec(-np.deg2rad(tilt)*radial).apply([0.,0.,-1.])
    back=zm(-dock["yaw_deg"])
    xy0=np.r_[dock["xy"],0.]
    rng=np.random.default_rng(418)
    best=None
    # Either finger can face the open side of the lip.
    for sign in (1,-1):
        jaw=sign*radial
        orientation=back@np.column_stack([np.cross(jaw,down),jaw,down])
        poses=[]; errors=[]
        path = [(.075,0.),(.030,0.),(0.,0.),(.030,0.),(.060,0.)]
        if name=="BowlSmall":
            path=[(.055,.030),(.025,.010),(0.,0.),(.042,.008),(.095,.047)]
        for lift,toward_base in path:
            goal=back@(pad+[0,toward_base,lift]-.009*down-xy0)
            def residual(q):
                pose,links=arm.pose(q)
                outward=(1 if side=="left" else -1)*links[2,1]
                return np.r_[pose[:3,3]-goal,
                             .18*Rotation.from_matrix(orientation.T@pose[:3,:3]).as_rotvec(),
                             1.3*min(0.,outward-.14)]
            seeds=[poses[-1]] if poses else [arm.home]+[rng.uniform(*arm.bounds) for _ in range(12)]
            candidates=[]
            for seed in seeds:
                fit=least_squares(residual,seed,bounds=arm.bounds,max_nfev=110)
                candidates.append(fit)
                if np.linalg.norm(fit.fun)<.0005: break
            chosen=min(candidates,key=lambda c:np.linalg.norm(c.fun))
            poses.append(chosen.x); errors.append(float(np.linalg.norm(chosen.fun)))
        score=max(errors)
        if best is None or score<best[0]: best=(score,poses)
        if score<.0005: break
    if best[0]>.003: raise RuntimeError(f"{name} unreachable, weighted IK residual {best[0]:.4f}")
    return np.array(best[1])


def run(pose_file=None):
    import omni.usd
    import omni.physx
    import omni.physics.tensors as tensors
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdUtils, PhysxSchema, PhysicsSchemaTools
    layout=json.loads((ROOT/"layout.json").read_text())
    dock=layout["prep_dock"]
    scene=ROOT/"scene/kitchen.usda"
    ctx=omni.usd.get_context()
    if not ctx.open_stage(str(scene)): raise RuntimeError("could not open "+str(scene))
    stage=ctx.get_stage(); stage.SetEditTarget(stage.GetSessionLayer())
    base=stage.GetPrimAtPath(FRAME+"/RobotDock")
    base.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*dock["xy"],0))
    base.GetAttribute("xformOp:rotateZ").Set(float(dock["yaw_deg"]))
    weld=UsdPhysics.FixedJoint(stage.GetPrimAtPath(BOT+"/SDKModel/Physics/parked_base"))
    xform=UsdGeom.XformCache()
    root=xform.GetLocalToWorldTransform(stage.GetPrimAtPath(weld.GetBody1Rel().GetTargets()[0]))
    weld.GetLocalPos0Attr().Set(Gf.Vec3f(root.ExtractTranslation()))
    weld.GetLocalRot0Attr().Set(Gf.Quatf(root.ExtractRotationQuat()))
    inverse=xform.GetLocalToWorldTransform(stage.GetPrimAtPath(FRAME)).GetInverse()
    for p in stage.Traverse():
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            PhysxSchema.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(0)
    interface=omni.physx.get_physx_simulation_interface()
    stage_id=UsdUtils.StageCache.Get().Insert(stage).ToLongInt()
    stage_phys=PhysxSchema.PhysxSceneAPI.Apply(stage.GetPrimAtPath("/World/PhysicsScene"))
    stage_phys.CreateEnableGPUDynamicsAttr().Set(False)
    stage_phys.CreateBroadphaseTypeAttr().Set("MBP")
    stage_phys.CreateTimeStepsPerSecondAttr().Set(120)
    interface.attach_stage(stage_id); interface.simulate(DT,0);interface.fetch_results()
    sim=tensors.create_simulation_view("numpy",stage_id=stage_id)
    assert sim.device_ordinal==-1
    art=sim.create_articulation_view(BOT+"/SDKModel/Geometry/xarm_body_link0")
    assert art.count==1
    dofs=list(art.shared_metatype.dof_names)
    views={n:sim.create_rigid_body_view(FRAME+"/Items/"+n)
           for n in (*TARGETS,"BowlLarge","Plate","WashBasin")}
    assert all(v.count==1 for v in views.values())
    def positions():
        return {n:np.asarray(inverse.Transform(Gf.Vec3d(*v.get_transforms()[0,:3].tolist()))) for n,v in views.items()}
    tick=0
    def step():
        nonlocal tick
        tick+=1
        interface.simulate(DT,tick*DT);interface.fetch_results()
    for _ in range(100): step()
    start=positions()
    poses={n:tool_poses(n,start[n],dock) for n in TARGETS}
    home=json.loads((BENCH/"home.json").read_text())
    cmd=np.array([[home.get(n,.035) for n in dofs]],dtype=np.float32)
    indices=np.array([0],np.uint32)
    channels={}
    for n,(side,*_,opening) in TARGETS.items():
        arm=[dofs.index(f"xarm_{side}_joint{i}") for i in range(1,8)]
        jaw=[dofs.index(f"xarm_{side}_finger_joint{i}") for i in (1,2)]
        channels[n]=arm,jaw
        cmd[0,arm]=poses[n][0]
        cmd[0,jaw]=opening
    art.set_dof_positions(cmd.copy(),indices)
    art.set_dof_velocities(np.zeros_like(cmd),indices)
    contacts=set(); unexpected={}; history=[]; phase="pregrasp"
    stack_rise={n:0. for n in ("BowlLarge","Plate","WashBasin")}
    def collect(headers,data):
        for h in headers:
            a,b=[str(PhysicsSchemaTools.intToSdfPath(v)) for v in (h.collider0,h.collider1)]
            if BOT not in a: a,b=b,a
            if BOT not in a: continue
            points=data[h.contact_data_offset:h.contact_data_offset+h.num_contact_data]
            force=max((float(np.linalg.norm(p.impulse)/DT) for p in points),default=0.)
            if force<.04:continue
            for name,(side,*_) in TARGETS.items():
                for which in ("left","right"):
                    if f"xarm_{side}_{which}_finger/" in a and b.startswith(FRAME+"/Items/"+name+"/"):
                        contacts.add((name,which))
                        break
                else:continue
                break
            else:
                pair=phase+"/"+a.split("/")[-3]+"/"+b.split("/")[-2]+"/"+b.split("/")[-1]
                unexpected[pair]=max(unexpected.get(pair,0.),force)
    subscription=interface.subscribe_contact_report_events(collect)
    def advance(label,waypoint,closed,count):
        nonlocal phase
        phase=label
        before=cmd.copy(); goal=before.copy()
        for n,(arm,jaw) in channels.items():
            goal[0,arm]=poses[n][waypoint]
            goal[0,jaw]=[0. if closed else TARGETS[n][-1],0.]
        for k in range(1,count+1):
            cmd[:]=before+(goal-before)*(k/count)
            contacts.clear()
            art.set_dof_position_targets(cmd,indices);step()
            obs=positions()
            for n in stack_rise:
                stack_rise[n]=max(stack_rise[n],float(obs[n][2]-start[n][2]))
            history.append((label,{n:(float(obs[n][2]-start[n][2]),
                            all((n,side) in contacts for side in ("left","right"))) for n in TARGETS}))
    for args in [("pregrasp",0,False,95),("approach",1,False,60),("approach",2,False,85),
                 ("close",2,True,95),("lift",3,True,90),("lift",4,True,90),("hold",4,True,100)]:
        advance(*args)
    final=positions()
    held=[row for phase,row in history if phase=="hold"]
    results={}
    for n in TARGETS:
        rows=[r[n] for r in held]
        results[n]=dict(hand=TARGETS[n][0],start_xyz_m=start[n].tolist(),held_xyz_m=final[n].tolist(),
                        minimum_held_lift_m=min(h for h,_ in rows),bilateral_hold_fraction=sum(b for _,b in rows)/len(rows))
    stack_drift={n:float(np.linalg.norm(final[n]-start[n])) for n in ("BowlLarge","Plate","WashBasin")}
    passed=all(v["minimum_held_lift_m"]>.040 and v["bilateral_hold_fraction"]>.9 for v in results.values())
    passed=passed and not unexpected and max(stack_drift.values())<.010
    if passed and pose_file:
        from verify_fridge_pull import capture_held_pose
        capture_held_pose(pose_file,scene,stage,sim,BOT)
        held=Usd.Stage.Open(str(pose_file))
        base_pose=held.OverridePrim(FRAME+"/RobotDock")
        base_pose.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*dock["xy"],0))
        base_pose.GetAttribute("xformOp:rotateZ").Set(float(dock["yaw_deg"]))
        held.GetRootLayer().comment="Measured CPU PhysX hold of the ring cutter and the top bowl."
        held.GetRootLayer().Save()
    return dict(passed=passed,
                stage_sha256=hashlib.sha256(scene.read_bytes()).hexdigest(),dock=dock,hz=120,
                hold_steps=sum(phase=="hold" for phase,_ in history),results=results,remaining_stack_drift_m=stack_drift,
                remaining_stack_maximum_vertical_rise_m=stack_rise,
                other_robot_contact_peak_N=unexpected,
                procedure="Start from elevated pregrasps at one stationary dock. Only SDK arm and jaw drive targets change during approach, closure, lift and hold.")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    parser.add_argument("--pose",type=Path)
    args=parser.parse_args()
    sys.path.insert(0,str(BENCH))
    from qualify import launch
    app=launch()
    try:
        result=run(args.pose)
        args.output.write_text(json.dumps(result,indent=2)+"\n")
        print(json.dumps(result),flush=True)
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        app.close()
    if not result["passed"]: raise SystemExit(1)
