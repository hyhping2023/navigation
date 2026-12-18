"""Headless CPU PhysX fixture: SDK robot grasps and pulls the passive refrigerator door."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
import numpy as np
from scipy.spatial.transform import Rotation
from fridge_ik import ROOT, GRIP, HINGE, ORIGIN

BENCH=ROOT / "robot"
DT=1/120


def capture_held_pose(output,source,stage,sim,robot_path):
    """Save a static USD inspection frame from the final live PhysX transforms."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    snapshot=Usd.Stage.CreateNew(str(output.resolve()))
    snapshot.GetRootLayer().subLayerPaths=[os.path.relpath(source,output.resolve().parent)]
    snapshot.GetRootLayer().comment="Live CPU PhysX hold at the end of the refrigerator opening. Static inspection frame."
    captured=[]
    for prim in stage.Traverse():
        path=str(prim.GetPath())
        if not prim.HasAPI(UsdPhysics.RigidBodyAPI):continue
        if not (path.startswith(robot_path+"/") or path.startswith("/World/KitchenFrame/Items/")):continue
        view=sim.create_rigid_body_view(path)
        if view.count!=1:continue
        pos=view.get_transforms()[0]
        matrix=Gf.Matrix4d(1)
        matrix.SetRotate(Gf.Rotation(Gf.Quatd(float(pos[6]),Gf.Vec3d(*map(float,pos[3:6])))))
        matrix.SetTranslateOnly(Gf.Vec3d(*map(float,pos[:3])))
        xform=UsdGeom.Xformable(snapshot.OverridePrim(path))
        op=xform.AddTransformOp(opSuffix="heldWorld")
        op.Set(matrix)
        xform.SetXformOpOrder([op],resetXformStack=True)
        captured.append(prim.GetName())
    assert {"Door","xarm_right_left_finger","xarm_right_right_finger","xarm_body_link0"}<=set(captured),captured
    snapshot.GetRootLayer().Save()
    return captured


def run(plan,report,kitchen,pose_output):
    import omni.usd
    import omni.physx
    import omni.physics.tensors as tensors
    from pxr import Gf, UsdGeom, UsdPhysics, PhysxSchema, UsdUtils, PhysicsSchemaTools
    context=omni.usd.get_context()
    stage=context.get_stage()
    if stage is None:
        context.new_stage();stage=context.get_stage()
    UsdGeom.SetStageMetersPerUnit(stage,1)
    UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
    meta=json.loads((BENCH/"asset.json").read_text())
    tomato_paths=[]
    if kitchen:
        source=ROOT/"scene/kitchen.usda"
        stage.GetRootLayer().subLayerPaths.append(str(source))
        frame="/World/KitchenFrame"
        dock=stage.GetPrimAtPath(frame+"/RobotDock")
        assert np.allclose(dock.GetAttribute("xformOp:translate").Get(),[*plan["dock_xy_layout_m"],0])
        assert np.isclose(dock.GetAttribute("xformOp:rotateZ").Get(),plan["yaw_deg"])
        assert np.allclose(stage.GetPrimAtPath(frame+"/Items/Fridge").GetAttribute("xformOp:translate").Get(),plan["fridge_origin_m"])
        robot_path=frame+"/RobotDock/L1"
        fridge_path=frame+"/Items/Fridge"
        tomato_paths=[frame+"/Items/Tomato"+side for side in ["Left","Right"]]
        report["stage_sha256"]=hashlib.sha256(source.read_bytes()).hexdigest()
        report["scene_file"]="scene/kitchen.usda"
        # USDZ layers may point at a member inside the on-disk archive.
        sources={Path(layer.realPath.split("[",1)[0]) for layer in stage.GetUsedLayers() if layer.realPath}
        report["resolved_layer_sha256"]={str(p.relative_to(ROOT.parent)):hashlib.sha256(p.read_bytes()).hexdigest()
                                         for p in sources if p.is_relative_to(ROOT.parent)}
        for p in list(stage.Traverse()):
            if p.IsA(UsdPhysics.Scene):p.SetActive(False)
        tables=[stage.GetPrimAtPath(frame+"/Tables/"+n) for n in ["TableA","TableB"]]
        for table in tables:
            assert table and table.GetChildren(), f"Missing composed table {table}"
    else:
        robot_path="/World/L1"
        fridge_path="/World/Fridge"
        robot=UsdGeom.Xform.Define(stage,robot_path)
        robot.GetPrim().GetReferences().AddReference(str(BENCH/"l1_bimanual.usda"))
        robot.AddTranslateOp().Set(Gf.Vec3d(*plan["dock_xy_layout_m"],0))
        robot.AddRotateZOp().Set(plan["yaw_deg"])
        torso=stage.GetPrimAtPath("/World"+meta["articulation"])
        anchor=UsdGeom.XformCache().GetLocalToWorldTransform(torso)
        weld=UsdPhysics.FixedJoint(stage.GetPrimAtPath(robot_path+"/SDKModel/Physics/parked_base"))
        weld.GetLocalPos0Attr().Set(Gf.Vec3f(anchor.ExtractTranslation()))
        weld.GetLocalRot0Attr().Set(Gf.Quatf(anchor.ExtractRotationQuat()))
        fridge=UsdGeom.Xform.Define(stage,fridge_path)
        fridge.GetPrim().GetReferences().AddReference(str(ROOT/"assets/fridge.usda"),"/Models/Fridge")
        fridge.AddTranslateOp().Set(Gf.Vec3d(*ORIGIN))
        table=UsdGeom.Xform.Define(stage,"/World/Table")
        table.GetPrim().GetReferences().AddReference(str(ROOT/"assets/table_current.usda"))
        table.AddTranslateOp().Set((1.42,.75,0)); table.AddRotateZOp().Set(180.)
    scene=UsdPhysics.Scene.Define(stage,"/World/FridgeValidationPhysics")
    scene.CreateGravityDirectionAttr().Set((0,0,-1));scene.CreateGravityMagnitudeAttr().Set(9.81)
    cfg=PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
    cfg.CreateEnableGPUDynamicsAttr().Set(False);cfg.CreateBroadphaseTypeAttr().Set("MBP")
    cfg.CreateTimeStepsPerSecondAttr().Set(120)
    for p in stage.Traverse():
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            PhysxSchema.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(0)
    interface=omni.physx.get_physx_simulation_interface()
    side=plan["side"]; finger_ids=[f"xarm_{side}_{j}_finger" for j in ["left","right"]]
    history=[];phase="setup";tick=0;contact={};bad={};raw_peaks={}
    def on_contact(headers,data):
        for h in headers:
            a,b=tuple(str(PhysicsSchemaTools.intToSdfPath(v)) for v in (h.collider0,h.collider1))
            for cp in data[h.contact_data_offset:h.contact_data_offset+h.num_contact_data]:
                force=np.linalg.norm(cp.impulse)/DT
                if force<.04:continue
                aa,bb=(a,b) if "/L1/" in a else (b,a)
                for f in finger_ids:
                    if f+"/" in aa and bb.endswith("/HandleGrip"):
                        contact[f]=max(contact.get(f,0),float(force))
                if phase!="setup" and "/L1/" in aa:
                    short=aa.rsplit("/",3)[-3]+"/"+bb.rsplit("/",1)[-1]
                    raw_peaks[short]=max(raw_peaks.get(short,0),float(force))
                    good=bb.endswith("/HandleGrip") and any(f+"/" in aa for f in finger_ids)
                    if not good:
                        bad[phase+": "+short]=max(bad.get(phase+": "+short,0),float(force))
    sub=interface.subscribe_contact_report_events(on_contact)
    stage_id=UsdUtils.StageCache.Get().Insert(stage).ToLongInt()
    interface.attach_stage(stage_id);interface.simulate(DT,0);interface.fetch_results()
    sim=tensors.create_simulation_view("numpy",stage_id=stage_id)
    assert sim.device_ordinal==-1
    art=sim.create_articulation_view(robot_path+meta["articulation"].removeprefix("/L1")); assert art.count==1
    door=sim.create_rigid_body_view(fridge_path+"/Door");assert door.count==1
    case=sim.create_rigid_body_view(fridge_path+"/Case");assert case.count==1
    case_transform=case.get_transforms()[0].copy()
    case_inverse=Rotation.from_quat(case_transform[3:]).inv()
    tomatoes={p.rsplit("/",1)[-1]:sim.create_rigid_body_view(p) for p in tomato_paths}
    assert all(view.count==1 for view in tomatoes.values())
    def tomato_positions():
        return {name:case_inverse.apply(view.get_transforms()[0,:3]-case_transform[:3]).tolist() for name,view in tomatoes.items()}
    report["tomato_initial_in_case_m"]=tomato_positions()
    names=list(art.shared_metatype.dof_names);indices=np.array([0],np.uint32)
    home=json.loads((BENCH/"home.json").read_text())
    poses=plan["waypoints"];ids=[names.index(f"xarm_{side}_joint{i}") for i in range(1,8)]
    fingers=[names.index(f"xarm_{side}_finger_joint{i}") for i in (1,2)]
    cmds=np.array([[home.get(n,.038) for n in names]],dtype=np.float32)
    cmds[0,ids]=poses[0]["q_rad"]
    art.set_dof_positions(cmds.copy(),indices);art.set_dof_velocities(np.zeros_like(cmds),indices)
    report["initial_arm_q_rad"]=dict(zip(names,cmds[0].tolist()))
    report["cpu_device"]=sim.device_ordinal
    report["fixture"]=("Composed kitchen and mounted robot." if kitchen else "Parked robot, countertop, physical fridge.")+" The initial pregrasp is set once. All following commands target SDK arm and gripper joints only."
    def advance(label,arm_q,jaw,count,desired_deg):
        nonlocal phase,tick
        phase=label; start=cmds.copy()
        for k in range(1,count+1):
            f=k/count
            cmds[0,ids]=start[0,ids]+(np.array(arm_q)-start[0,ids])*f
            cmds[0,fingers[0]]=start[0,fingers[0]]+(jaw-start[0,fingers[0]])*f
            cmds[0,fingers[1]]=0
            contact.clear()
            art.set_dof_position_targets(cmds,indices)
            interface.simulate(DT,(tick+1)*DT);interface.fetch_results();tick+=1
            angle=(case_inverse*Rotation.from_quat(door.get_transforms()[0,3:])).as_euler("xyz",degrees=True)[2]
            q=art.get_dof_positions()[0]
            history.append(dict(t=tick*DT,phase=phase,planned_deg=desired_deg,door_deg=float(angle),
                                left_pad_N=contact.get(finger_ids[0],0),right_pad_N=contact.get(finger_ids[1],0),
                                jaw_m=float(q[fingers[0]])))
    advance("pregrasp",poses[0]["q_rad"],.038,70,0)
    for pt in poses[1:3]:advance("approach",pt["q_rad"],.038,65,0)
    advance("close",poses[2]["q_rad"],0.,90,0)
    for pt in poses[3:]: advance("pull",pt["q_rad"],0.,7,pt["angle_deg"])
    advance("hold",poses[-1]["q_rad"],0.,95,poses[-1]["angle_deg"])
    hold=[r for r in history if r["phase"]=="hold"];pull=[r for r in history if r["phase"]=="pull"]
    bilateral=lambda rows:sum(min(r["left_pad_N"],r["right_pad_N"])>.04 for r in rows)/len(rows)
    report["actual_held_q_rad"]=dict(zip(names,art.get_dof_positions()[0].tolist()))
    report["tomato_held_in_case_m"]=tomato_positions()
    tomato_stable=all(np.linalg.norm(np.array(report["tomato_initial_in_case_m"][name])-pos)<.01 for name,pos in report["tomato_held_in_case_m"].items())
    report.update(trace=history,initial_door_deg=history[0]["door_deg"],held_door_deg=hold[-1]["door_deg"],
                  peak_door_deg=max(r["door_deg"] for r in history),pull_bilateral_fraction=bilateral(pull),
                  hold_bilateral_fraction=bilateral(hold),non_grip_contacts_peak_N=bad,max_pair_point_forces_N=raw_peaks)
    report["pass"]=abs(history[0]["door_deg"])<1 and min(r["door_deg"] for r in hold)>70 and bilateral(pull)>.9 and bilateral(hold)>.9 and not bad and tomato_stable
    if pose_output and report["pass"]:
        report["captured_bodies"]=capture_held_pose(pose_output,source,stage,sim,robot_path)
        report["held_pose"]=pose_output.name
    print("door",report["held_door_deg"],"bilateral fractions",bilateral(pull),bilateral(hold),"other",bad,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("output",type=Path);p.add_argument("--plan",type=Path,default=ROOT/"validation/fridge_ik.json")
    p.add_argument("--composed-kitchen",action="store_true")
    p.add_argument("--pose",type=Path,help="Write the final held state as a static inspection layer")
    args=p.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    if args.pose and (not args.composed_kitchen or args.pose.exists()):p.error("--pose needs a new output path and --composed-kitchen")
    sys.path.insert(0,str(BENCH))
    from qualify import launch
    app=launch()
    report={"pass":False,"dt":DT,"fridge_sha256":hashlib.sha256((ROOT/"assets/fridge.usda").read_bytes()).hexdigest(),
            "robot_sha256":hashlib.sha256((BENCH/"l1_bimanual.usda").read_bytes()).hexdigest(),
            "plan_sha256":hashlib.sha256(args.plan.read_bytes()).hexdigest()}
    try:
        run(json.loads(args.plan.read_text()),report,args.composed_kitchen,args.pose)
    except Exception:
        report['exception']=traceback.format_exc()
        print(report['exception'],flush=True)
    finally:
        args.output.write_text(json.dumps(report,separators=(",",":"))+"\n")
        app.close()
