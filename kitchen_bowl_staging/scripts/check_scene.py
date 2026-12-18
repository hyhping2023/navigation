"""Load the assembled scene in Isaac Sim and inspect actual CPU physics and optional RGB views."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
ITEMS = "/World/KitchenFrame/Items"
SUPPORT = {"Stove":"TableB","Pot":"Stove","WaterBowl":"TableB","TomatoLeft":"Fridge","TomatoRight":"Fridge",
           "Apple":"TableB","Pear":"TableB","Plate":"TableA","WashBasin":"Plate",
           "BowlLarge":"WashBasin","BowlSmall":"BowlLarge","Dicer":"CuttingBoard",
           "SeasoningTray":"TableB","SaltShaker":"SeasoningTray","SugarJar":"SeasoningTray",
           "SugarLid":"SugarJar",**{f"SugarCube{i}":"SugarJar" for i in range(1,4)}}
DYNAMIC = tuple(SUPPORT)
VIEWS = {
 "overview": ((2.91,3.36,2.40),(1.15,1.77,.70)),
 "worktables": ((2.67,3.53,1.79),(1.14,1.80,.61)),
 "cooktop": ((1.36,1.95,1.125),(.880,1.66,.811)),
 "prep": ((1.76,1.84,1.64),(1.55,.866,.795)),
 "stack": ((1.68,1.23,1.09),(1.565,.932,.790)),
 "stack-side": ((1.64,1.29,.922),(1.565,.932,.793)),
 "ring-cutter": ((1.391,1.154,1.03),(1.218,.954,.782)),
 "fruit": ((1.88,1.96,1.41),(.86,1.96,.80)),
 "seasonings": ((1.52,2.40,1.08),(1.105,2.14,.795)),
 "water-bowl": ((1.333,2.140,1.043),(1.125,1.853,.784)),
 "sink": ((2.0,3.07,1.83),(.88,3.36,.86)),
 "fridge": ((2.59,1.81,1.62),(1.94,.96,.98)),
 "fridge-open": ((2.26,1.56,1.28),(1.95,.98,.94)),
 "seasonings-open": ((1.40,2.22,1.20),(1.105,2.19,.775)),
}


def run(args,cfg,su):
    import numpy as np
    import torch
    import carb
    import omni.usd
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, PhysxSchema, PhysicsSchemaTools
    from omni.physx import get_physx_simulation_interface
    from isaaclab.assets import ArticulationCfg, RigidObjectCfg
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.utils import instantiate
    sys.path.insert(0,str(ROOT/"runtime"))
    from evidence import ActiveContacts
    path=args.scene
    ctx=omni.usd.get_context()
    if not ctx.open_stage(str(path)): raise RuntimeError(f"could not load {path}")
    stage=ctx.get_stage()
    composition_errors=list(map(str,stage.GetCompositionErrors()))
    stage.SetEditTarget(stage.GetSessionLayer())
    original=stage.GetPrimAtPath("/World/PhysicsScene")
    original.SetActive(False)
    frame=UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath("/World/KitchenFrame"))
    inv=frame.GetInverse()
    sim=su.SimulationContext(cfg)
    items=stage.GetPrimAtPath(ITEMS)
    names=[p.GetName() for p in items.GetChildren()]
    reference=json.loads((ROOT/"layout.json").read_text())
    positions={r[0]:np.asarray(r[3]) for r in reference["instances"]}
    if set(names)!=set(positions): raise RuntimeError(f"inventory mismatch: {names}")
    initial_counts={}
    for p in items.GetChildren():
        initial_counts[p.GetName()]=sum(prim.HasAPI(UsdPhysics.CollisionAPI) for prim in Usd.PrimRange(p))
    all_prims=list(stage.Traverse())
    hinges={name:[str(j.GetPath()) for j in Usd.PrimRange(stage.GetPrimAtPath(ITEMS+"/"+name)) if j.IsA(UsdPhysics.RevoluteJoint)] for name in ("Fridge","Dicer")}
    room_meshes=sum(p.IsA(UsdGeom.Mesh) for p in Usd.PrimRange(stage.GetPrimAtPath("/World/ClassroomAxis/Classroom")))
    for p in all_prims:
        if p.HasAPI(UsdPhysics.RigidBodyAPI) and str(p.GetPath()).startswith(ITEMS+"/"):
            PhysxSchema.PhysxContactReportAPI.Apply(p).CreateThresholdAttr().Set(0.)
    stream=ActiveContacts([0,0,0],[1,0,0],[0,1,0])
    carb.settings.get_settings().set_bool("/physics/disableContactProcessing",False)
    def collect(h,d,*extra):
        stream.ingest(h,d,lambda n:str(PhysicsSchemaTools.intToSdfPath(n)),int(ctx.get_stage_id()))
    subscription=get_physx_simulation_interface().subscribe_contact_report_events(collect)
    objs={n:instantiate(RigidObjectCfg(prim_path=ITEMS+"/"+n,spawn=None)) for n in DYNAMIC}
    meta=json.loads((ROOT/"robot/asset.json").read_text())
    ids=[n for n,j in meta["joints"].items() if j["driven"]]
    bot=instantiate(ArticulationCfg(prim_path="/World/KitchenFrame/RobotDock"+meta["articulation"],
        spawn=None,actuators={"sdk":ImplicitActuatorCfg(joint_names_expr=ids,stiffness=None,damping=None)}))
    door = instantiate(RigidObjectCfg(prim_path=ITEMS+"/Fridge/Door",spawn=None)) if args.render else None
    camera=None
    if args.render:
        lighting=su.DistantLightCfg(intensity=2100.)
        lighting.func("/World/InspectionKeyLight",lighting)
        settings=carb.settings.get_settings()
        settings.set_bool("/rtx/sdg/force/disableColorRender",False)
        settings.set("/rtx/rendermode","RealTimePathTracing")
        settings.set("/rtx/post/tonemap/op",4)
        settings.set("/rtx/post/tonemap/filmIso",200)
        from isaaclab.sensors.camera import CameraCfg
        from isaaclab_physx.renderers import IsaacRtxRendererCfg
        camera=instantiate(CameraCfg(prim_path="/World/InspectionCamera",height=720,width=1120,
            data_types=["rgb"],renderer_cfg=IsaacRtxRendererCfg(),spawn=su.PinholeCameraCfg(
            focal_length=18., horizontal_aperture=24., clipping_range=(.03,50.))))
    sim.reset()
    joint_order=list(bot.joint_names)
    home=json.loads((ROOT/"robot/home.json").read_text())
    q=torch.tensor([[home.get(n,.040) for n in joint_order]],dtype=torch.float32)
    indices=[joint_order.index(n) for n in ids]
    # Apply the mounted robot's specified reset at the simulation boundary.
    bot.write_joint_state_to_sim(q,torch.zeros_like(q))
    for _ in range(240):
        bot.set_joint_position_target(q[:,indices],joint_ids=indices)
        bot.write_data_to_sim()
        sim.step(render=False)
        for obj in [bot,*objs.values()]: obj.update(cfg.dt)
    def label(path):
        if path.startswith(ITEMS+"/"): return path[len(ITEMS)+1:].split("/")[0]
        if "/Tables/" in path: return path.split("/Tables/")[1].split("/")[0]
        if "/Workstations/CuttingBoard/" in path: return "CuttingBoard"
        return path
    contacts=stream.snapshot()
    measured={}
    for name,obj in objs.items():
        d=obj.data.root_link_state_w.torch[0].cpu().numpy()
        xyz=np.asarray(inv.Transform(Gf.Vec3d(*d[:3].tolist())))
        loads=set()
        for c in contacts:
            a,b=label(c["a"]),label(c["b"])
            nz=c["normal"][2]
            if c["impulse"]>0:
                if a==name and nz>.30: loads.add(b)
                if b==name and nz<-.30: loads.add(a)
        measured[name]={"xyz_m":xyz.tolist(),"settle_shift_m":float(np.linalg.norm(xyz-positions[name])),
            "speed_m_s":float(np.linalg.norm(d[7:10])),"supports":sorted(loads),
            "supported_as_placed":SUPPORT[name] in loads}
    torso_index=bot.body_names.index("xarm_body_link0")
    torso=inv.Transform(Gf.Vec3d(*bot.data.body_link_pos_w.torch[0,torso_index].cpu().tolist()))
    frame_prim=stage.GetPrimAtPath("/World/KitchenFrame")
    bb=UsdGeom.BBoxCache(0,[UsdGeom.Tokens.default_,UsdGeom.Tokens.render])
    board=stage.GetPrimAtPath("/World/KitchenFrame/RetainedFixtures/Workstations/CuttingBoard")
    board_extent=bb.ComputeRelativeBound(board,frame_prim).ComputeAlignedRange()
    bounds={name:bb.ComputeRelativeBound(stage.GetPrimAtPath(ITEMS+"/"+name),frame_prim).ComputeAlignedRange()
            for name in ("Fridge","Plate","WashBasin","Pot","Stove","Apple","Pear")}
    table_dimensions={}
    for name in ("TableA","TableB"):
        table=stage.GetPrimAtPath("/World/KitchenFrame/Tables/"+name)
        top=table.GetChild("RoundedWhiteTop")
        assert top and top.HasAPI(UsdPhysics.CollisionAPI)
        local_box=bb.ComputeRelativeBound(top,table).ComputeAlignedRange()
        table_dimensions[name]=[local_box.GetSize()[0],local_box.GetSize()[1],
                                bb.ComputeRelativeBound(top,frame_prim).ComputeAlignedRange().GetMax()[2]]
    # Seen from the accessible long edge (+X), left is decreasing layout Y.
    stove_clearance=min(bounds[n].GetMin()[1] for n in ("Apple","Pear")) - bounds["Stove"].GetMax()[1]
    stove=stage.GetPrimAtPath(ITEMS+"/Stove")
    cassette_parts=["VentedCartridgeDoor","ButaneCartridge","CartridgeLockLever","ControlKnob"]
    pot_height=float(bounds["Pot"].GetSize()[2])
    blades=[p.GetName() for p in stage.GetPrimAtPath(ITEMS+"/Dicer").GetChildren()
            if p.GetName().startswith("Blade") and p.HasAPI(UsdPhysics.CollisionAPI)]
    # Facing the appliance from +Y, the viewer's right is the kitchen's -X.
    on_right=max(board_extent.GetMax()[0],bounds["Plate"].GetMax()[0])<bounds["Fridge"].GetMin()[0]
    fruit_center=np.array(reference["fruit_area"]["center_xy_m"])
    fruit_half=np.array(reference["fruit_area"]["size_xy_m"])/2
    fruit_in_board_area=all(np.all(np.abs(np.array(measured[name]["xyz_m"][:2])-fruit_center)+.04<fruit_half)
                           for name in ("Apple","Pear"))
    stack_centers=np.array([measured[n]["xyz_m"][:2] for n in ("Plate","WashBasin","BowlLarge","BowlSmall")])
    # Both rims are circular. Account for any measured XY slip when checking the
    # exposed plate margin and require the adjacent supports on the settled stack.
    radii={n:bounds[n].GetSize()[0]/2 for n in ("Plate","WashBasin")}
    exposed_rim=radii["Plate"]-radii["WashBasin"]-np.linalg.norm(stack_centers[0]-stack_centers[1])
    exclusive_stack_support=all(measured[n]["supports"]==[SUPPORT[n]] for n in
                                ("Plate","WashBasin","BowlLarge","BowlSmall"))
    expected=[*reference["robot_dock"]["xy"],.25238758]
    bowl=items.GetChild("WaterBowl")
    water=bowl.GetChild("WaterFill")
    level=water.GetAttribute("xformOp:translate").Get()[2]
    profile=np.asarray(bowl.GetAttribute("kitchen:insideProfile").Get())
    radius=np.interp(level,profile[:,1],profile[:,0])
    wetted=[*profile[profile[:,1]<level],(radius,level)]
    reset_ml=sum(np.pi*1e6*(z1-z0)*(r0*r0+r0*r1+r1*r1)/3
                 for (r0,z0),(r1,z1) in zip(wetted,wetted[1:]))
    bowl_check=all(bowl.GetChild(n).IsValid() for n in
                   ("RolledRim","Inner120mL","Inner200mL","GripCenterNorth","GripCenterSouth"))
    bowl_check=bowl_check and all(bowl.GetChild(n).HasAPI(UsdPhysics.CollisionAPI)
                                 for n in ("RimGripNorth","RimGripSouth"))
    bowl_check=bowl_check and not water.GetChild("VolumeMesh").HasAPI(UsdPhysics.CollisionAPI)
    bowl_check=bowl_check and np.allclose(water.GetAttribute("xformOp:scale").Get(),(radius,radius,1))
    bowl_check=bowl_check and abs(reset_ml-200)<.001 and items.GetChild("BowlLarge").IsValid()
    checks={"composition_clean":not composition_errors,"room_meshes":room_meshes>0,
       "water_bowl_rim_grips_waterlines_and_initial_fill":bool(bowl_check),
       "inventory_and_colliders":all(n>0 for n in initial_counts.values()),
       "plate_rim_exposed":bool(exposed_rim>.012), "stack_support_chain":exclusive_stack_support,
       "fridge_single_hinge":len(hinges["Fridge"])==1,
       "true_scale_white_tables":all(np.allclose(v,[1.60,.78,reference["table_top"]],atol=1e-4)
                                     for v in table_dimensions.values()),
       "cassette_stove":all(stove.GetChild(n).IsValid() for n in cassette_parts),
       "stove_left_of_both_fruits":bool(stove_clearance>0),
       "handheld_three_blade_cutter":not hinges["Dicer"] and len(blades)==3 and "Dicer" in objs,
       "shallow_pot":.067<pot_height<.069, "board_and_stack_right_of_fridge":bool(on_right),
       "fruit_in_previous_board_area":bool(fruit_in_board_area),
       "stack_centered":float(np.max(np.linalg.norm(stack_centers-stack_centers[0],axis=1)))<.010,
       "sixteen_driven_channels":len(ids)==16 and set(joint_order)==set(meta["joints"]),
       "finite_joints":bool(torch.isfinite(bot.data.joint_pos.torch).all()),
       "locked_base":float(np.linalg.norm(np.array(torso)-expected))<.005,
       "expected_supports":all(v["supported_as_placed"] for v in measured.values()),
       "stationary_props":all(v["settle_shift_m"]<.025 and v["speed_m_s"]<.015 for v in measured.values())}
    args.output.mkdir(exist_ok=True,parents=True)
    report=dict(min_exposed_plate_rim_m=float(exposed_rim),table_length_width_top_m=table_dimensions,stove_to_fruit_lateral_gap_m=stove_clearance,pot_height_m=pot_height,cutter_blades=blades,physics="CPU PhysX",steps=240,hz=120,checks=checks,room_meshes=room_meshes,
        composition_errors=composition_errors,collision_shapes=initial_counts,hinges=hinges,
        water_bowl_initial_fill_ml=float(reset_ml),
        joint_order=joint_order,torso_kitchen_xyz=list(torso),objects=measured)
    (args.output/"scene-check.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("SCENE_CHECK",checks,flush=True)
    if camera:
        from PIL import Image
        from isaaclab_physx.renderers.isaac_rtx_renderer_utils import ensure_isaac_rtx_render_update
        for name,(eye,target) in VIEWS.items():
            if args.view and name not in args.view:
                continue
            def world(p):return torch.tensor([list(frame.Transform(Gf.Vec3d(*p)))],dtype=torch.float32)
            if name == "fridge-open":
                # The door's rigid-body origin lies on the vertical hinge. This pose is
                # for visual inspection only, after recording the closed reset state.
                from isaaclab.utils.math import quat_from_angle_axis, quat_mul
                door.update(cfg.dt)
                pose = door.data.root_link_state_w.torch[:, :7].clone()
                rotation = quat_from_angle_axis(torch.deg2rad(torch.tensor([78.])), torch.tensor([[0.,0.,1.]]))
                pose[:,3:] = quat_mul(rotation,pose[:,3:])
                door.write_root_pose_to_sim(pose)
            if name == "seasonings-open":
                # The final inspection view reveals all three independent crystals.
                # The closed, settled state has already been measured and rendered.
                lid = objs["SugarLid"]
                pose = lid.data.root_link_state_w.torch[:, :7].clone()
                lid_world = frame.Transform(Gf.Vec3d(1.105, 2.379, .754))
                pose[0, :3] = pose.new_tensor(list(lid_world))
                lid.write_root_pose_to_sim(pose)
            camera.set_world_poses_from_view(world(eye),world(target))
            for _ in range(15):
                sim.render()
                ensure_isaac_rtx_render_update(force=True)
                camera.update(cfg.dt,force_recompute=True)
            rgb=camera.data.output["rgb"].torch[0].cpu().numpy()[...,:3].copy()
            print("RGB",name,rgb.shape,float(rgb.min()),float(rgb.max()),float(rgb.std()),flush=True)
            Image.fromarray(rgb).save(args.output/(name+".png"))
    if not all(checks.values()): raise RuntimeError("see scene-check.json")


if __name__=="__main__":
    from isaaclab.app import add_launcher_args,launch_simulation
    ap=argparse.ArgumentParser()
    add_launcher_args(ap)
    ap.add_argument("--render",action="store_true")
    ap.add_argument("--scene",type=Path,default=ROOT/"scene/kitchen.usda",
                    help="Authored stage or reopened review/kitchen.usdz")
    ap.add_argument("--view",action="append",choices=VIEWS,help="Render just this named view")
    ap.add_argument("--output",type=Path,default=ROOT/"review")
    args=ap.parse_args()
    args.headless=True
    args.enable_cameras=args.render
    import isaaclab.sim as su
    from isaaclab_physx.physics import PhysxCfg
    cfg=su.SimulationCfg(dt=1/120,device="cpu",physics=PhysxCfg(solver_type=1),
            physics_prim_path="/World/ReviewPhysics",render_interval=1)
    with launch_simulation(cfg,args):
        run(args,cfg,su)
