"""Single fresh, parked-L1 CPU PhysX rollout using the current fixed kitchen."""
import argparse
import base64
import gzip
import hashlib
import io
import json
import math
import random
import sys
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kitchen_eval.catalog import load_catalog
from kitchen_eval.pilot_evidence import Observer, TASKS, TOMATOES, part
from kitchen_eval.scoring import evaluate

FRAME = "/World/KitchenFrame"
ITEMS = FRAME + "/Items"
DOCK = FRAME + "/RobotDock"
DT = 1 / 120
CAMERA_TEMPLATE = ROOT.parent / "classroom_scene/evaluations/kitchen20_sim62_transfer12_v36_20261118_v1/preflight/lab3_camera/camera_template.json"
FOOD_AND_DISHES = (*TOMATOES, "BowlSmall", "BowlLarge", "WashBasin", "Pear", "Apple", "Pot", "MeasuringCup")


def save(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Contacts:
    """Keep supporting collider pairs until PhysX reports loss or updates the manifold."""
    def __init__(self, interface, stage_id):
        from pxr import PhysicsSchemaTools
        self.active = {}
        self.names = {}
        self.count = 0
        def name(key):
            if key not in self.names:
                self.names[key] = str(PhysicsSchemaTools.intToSdfPath(key))
            return self.names[key]
        def collect(headers, data, *extra):
            for h in headers:
                if int(h.stage_id) != stage_id:
                    continue
                k = tuple(sorted((h.collider0, h.collider1)))
                if "LOST" in str(h.type):
                    self.active.pop(k, None)
                    continue
                a, b = part(name(h.collider0)), part(name(h.collider1))
                if a not in FOOD_AND_DISHES and b not in FOOD_AND_DISHES:
                    continue
                self.count += 1
                pairs, hands = set(), set()
                for p in data[h.contact_data_offset:h.contact_data_offset+h.num_contact_data]:
                    if sum(x*x for x in p.impulse) <= 0:
                        continue
                    if "Robot" in (a,b):
                        hands.add(b if a=="Robot" else a)
                    if p.normal[2] > .3:
                        pairs.add((a,b))
                    elif p.normal[2] < -.3:
                        pairs.add((b,a))
                self.active[k] = (pairs, hands)
        self.subscription = interface.subscribe_contact_report_events(collect)

    def read(self):
        support, hands = set(), set()
        for pairs, touched in self.active.values():
            support.update(pairs)
            hands.update(touched)
        return support, hands


def calibrated_camera(stage):
    from pxr import Gf, UsdGeom
    from isaaclab.sensors.camera import CameraCfg
    from isaaclab.utils import instantiate
    from isaaclab_physx.renderers import IsaacRtxRendererCfg
    spec = json.loads(CAMERA_TEMPLATE.read_text())
    desc = spec["cameras"]["RGB"]
    cam = UsdGeom.Camera.Define(stage, DOCK+"/Femto/RGB")
    base = Gf.Matrix4d(spec["bodies"]["/World/L1Air/DemoPhysics/Base"])
    cam.MakeMatrixXform().Set(Gf.Matrix4d(desc["matrix"]) * base.GetInverse())
    cam.CreateFocalLengthAttr(desc["focal_length"])
    cam.CreateHorizontalApertureAttr(desc["horizontal_aperture"])
    cam.CreateVerticalApertureAttr(desc["vertical_aperture"])
    cam.CreateClippingRangeAttr((.03, 20))
    return instantiate(CameraCfg(prim_path=str(cam.GetPath()), width=640, height=364,
        data_types=["rgb"], renderer_cfg=IsaacRtxRendererCfg(), spawn=None))


def jpeg(sim, camera):
    from PIL import Image
    from isaaclab_physx.renderers.isaac_rtx_renderer_utils import ensure_isaac_rtx_render_update
    for _ in range(2):
        sim.render()
        ensure_isaac_rtx_render_update(force=True)
        camera.update(1/60, force_recompute=True)
    image = camera.data.output["rgb"].torch[0,:,:,:3].cpu().numpy()
    if image.shape != (364,640,3) or image.std() < 1:
        raise RuntimeError("Empty calibrated head camera")
    out=io.BytesIO()
    Image.fromarray(image).convert("RGB").save(out,format="JPEG",quality=88)
    return out.getvalue()


def run(args, cfg, su):
    import carb
    import numpy as np
    import omni.usd
    import omni.physx
    import omni.physics.tensors as tensors
    from scipy.spatial.transform import Rotation
    from pxr import Gf, UsdGeom, UsdPhysics, PhysxSchema
    task=load_catalog()[args.task]
    ctx=omni.usd.get_context()
    if not ctx.open_stage(str(ROOT/"scene/kitchen.usda")):
        raise RuntimeError("Kitchen USD did not open")
    stage=ctx.get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    if stage.GetCompositionErrors():
        raise RuntimeError(str(stage.GetCompositionErrors()))
    layout=json.loads((ROOT/"layout.json").read_text())
    dock=layout[args.dock+"_dock"]
    if args.dock=="prep":
        base=stage.GetPrimAtPath(DOCK)
        base.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*dock["xy"],0))
        base.GetAttribute("xformOp:rotateZ").Set(float(dock["yaw_deg"]))
        weld=UsdPhysics.FixedJoint(stage.GetPrimAtPath(DOCK+"/L1/SDKModel/Physics/parked_base"))
        anchor=UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(weld.GetBody1Rel().GetTargets()[0]))
        weld.GetLocalPos0Attr().Set(Gf.Vec3f(anchor.ExtractTranslation()))
        weld.GetLocalRot0Attr().Set(Gf.Quatf(anchor.ExtractRotationQuat()))
    stage.GetPrimAtPath("/World/PhysicsScene").SetActive(False)
    from kitchen_eval.water import LiveWater
    water = LiveWater(stage)
    cooking=None
    if args.task=="D1":
        from kitchen_eval.suite_evidence import SuiteObserver
        from kitchen_eval.suite_plant import ContactSampler, salt_raycast
        from kitchen_eval.suite_sim import VESSELS, inside_supported
        from kitchen_eval.seasoning import STATION_BODIES, SeasoningStation
        seasoning = SeasoningStation.from_stage(stage)
        from kitchen_eval.cooking import CookingScene
        cooking=CookingScene(stage, water_required=True)
    sim=su.SimulationContext(cfg)
    settings=carb.settings.get_settings()
    settings.set_bool("/physics/disableContactProcessing",False)
    settings.set_bool("/rtx/sdg/force/disableColorRender",False)
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI) and str(prim.GetPath()).startswith(ITEMS+"/"):
            PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
    camera=calibrated_camera(stage)
    stage_id=int(ctx.get_stage_id())
    contacts = (ContactSampler(stage, stage_id) if cooking else
                Contacts(omni.physx.get_physx_simulation_interface(),stage_id))
    sim.reset()
    sv=tensors.create_simulation_view("numpy",stage_id=stage_id)
    if sv.device_ordinal != -1:
        raise RuntimeError("Expected CPU PhysX")
    water.bind(sv)
    if cooking:
        cooking.bind(sv)
    art=sv.create_articulation_view(DOCK+"/L1/SDKModel/Geometry/xarm_body_link0")
    def body(path):
        v=sv.create_rigid_body_view(ITEMS+"/"+path)
        if v.count!=1:
            raise ValueError(path)
        return v
    if art.count!=1:
        raise ValueError("L1 articulation missing")
    observed_bodies = set(FOOD_AND_DISHES)
    if cooking:
        observed_bodies.update((*VESSELS, *STATION_BODIES))
    bodies={n:body(n) for n in sorted(observed_bodies)}
    door,case=body("Fridge/Door"),body("Fridge/Case")
    case_inv=Rotation.from_quat(case.get_transforms()[0,3:]).inv()
    inv=np.array(UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(FRAME)).GetInverse())
    names=list(art.shared_metatype.dof_names)
    home=json.loads((ROOT/"robot/home.json").read_text())
    q=np.array([home.get(n,.04) for n in names],dtype=np.float32)
    idx=np.array([0],dtype=np.uint32)
    art.set_dof_positions(q[None].copy(),idx)
    art.set_dof_velocities(np.zeros_like(q)[None],idx)
    def tick(target):
        art.set_dof_position_targets(np.asarray(target,dtype=np.float32)[None].copy(),idx)
        sim.step(render=False)
    observer=SuiteObserver(args.task) if cooking else Observer(args.task)
    initial_angle=None
    if cooking:
        forward = np.linalg.inv(inv)
        layout_rotation = Rotation.from_matrix(forward[:3,:3].T)
        salt_ray = salt_raycast(forward)
    def observe(t):
        nonlocal initial_angle
        units, poses = {}, {}
        for n,b in bodies.items():
            transform = b.get_transforms()[0]
            p=transform[:3]@inv[:3,:3]+inv[3,:3]
            v=b.get_velocities()[0]
            units[n]=[*p.tolist(),float(np.linalg.norm(v[:3])),float(np.linalg.norm(v[3:]))]
            if cooking:
                rot = layout_rotation.inv() * Rotation.from_quat(transform[3:])
                poses[n] = p.tolist() + rot.as_quat().tolist()
        angle=float((case_inv*Rotation.from_quat(door.get_transforms()[0,3:])).as_euler("xyz",degrees=True)[2])
        if initial_angle is None:
            initial_angle=angle
        if cooking:
            facts = contacts.read()
            foods = list(cooking.profiles)
            water_row = water.read(DT, facts["support"], foods)
            facts.update(angle_deg=angle, bodies=units, poses=poses, active_foods=foods,
                         contents=inside_supported(poses, facts["support"]), cuts=[], water=water_row,
                         thermal=cooking.step(DT, wet_dt_s=water_row["wet_dt_s"]))
            facts["seasoning"] = seasoning.step(DT, poses, facts, salt_ray)
            values = observer.sample(t, facts)
            facts["extracted"] = sorted(observer.exits)
            return values, facts
        support,hands=contacts.read()
        values=observer.sample(t,units,support,hands,angle)
        return values, dict(angle_deg=angle, bodies=units, support=sorted(support), touched=sorted(hands),
                            extracted=sorted(observer.crossed), thermal=None,
                            water=water.read(DT, support, (*TOMATOES, "Pear", "Apple")))
    for i in range(120):
        tick(q)
        first,raw=observe((i-119)*DT)
    root_xyz=art.get_root_transforms()[0,:3]@inv[:3,:3]+inv[3,:3]
    if np.linalg.norm(root_xyz[:2]-dock["xy"])>.01:
        raise RuntimeError(f"Measured L1 torso at {root_xyz.tolist()}, expected dock {dock}")
    expected={("TomatoLeft","Shelf"),("TomatoRight","Shelf"),("BowlSmall","BowlLarge"),("BowlLarge","WashBasin"),("MeasuringCup","TableB")}
    if not expected.issubset(set(map(tuple,raw["support"]))) or abs(raw["angle_deg"])>3:
        raise RuntimeError("Reset failed: "+str(raw))
    if (raw["water"]["cup_ml"], raw["water"]["pot_ml"], raw["water"]["attempts"]) != (200., 0., 0):
        raise RuntimeError("Measuring cup is not full at reset")
    frames=[dict(t=0.,values=first)]
    actions=[]
    rng=random.Random(args.seed)
    if args.baseline!="hold":
        from kitchen_eval.pilot_actions import Skills
        skills=Skills(names,home,dock)
    recorded=None
    if args.baseline=="replay":
        source=json.loads((args.source_episode/"manifest.json").read_text())
        recorded=json.loads((args.source_episode/"actions.json").read_text())
        if ((source["task"],source["dock_name"],source["seed"])!=(args.task,args.dock,args.seed)
            or source["hashes"]["kitchen_eval/pilot_actions.py"]!=sha(ROOT/"kitchen_eval/pilot_actions.py")
            or len(recorded)!=args.decisions or source["time_limit_s"]!=args.seconds):
            raise ValueError("Recorded trial does not match task, dock, seed, controller or horizon")
    service=None
    if args.baseline=="vlm":
        with urlopen(args.endpoint+"/health",timeout=20) as resp:
            service=json.load(resp)
    files=["scene/kitchen.usda","scene/robot_mount.usda","assets/fridge.usda","assets/cookware.usda",
           "robot/l1_bimanual.usda","robot/home.json","TASK_SCENARIOS.md","kitchen_eval/criteria.json",
           "kitchen_eval/runner.py","kitchen_eval/scoring.py","kitchen_eval/pilot_evidence.py",
           "kitchen_eval/water.py","assets/measuring_cup.usda"]
    if args.baseline!="hold": files+=["kitchen_eval/pilot_actions.py","validation/fridge_ik.json"]
    if args.baseline=="vlm": files+=["kitchen_eval/pilot_policy.py"]
    if cooking: files+=["kitchen_eval/cooking.py","kitchen_eval/seasoning.py","kitchen_eval/suite_evidence.py",
                        "kitchen_eval/suite_plant.py","kitchen_eval/suite_sim.py","assets/seasonings.usda"]
    manifest=dict(task=args.task, instruction=task["instruction"],seed=args.seed, baseline=args.baseline,
                  scene="scene/kitchen.usda",dock=dock,dock_name=args.dock,torso_xyz=root_xyz.tolist(), timestep_s=DT,
                  decision_limit=args.decisions, time_limit_s=args.seconds,service=service,
                  settle_seconds=args.settle_seconds,replay_source=str(args.source_episode) if recorded else None,
                  camera="Femto/RGB",camera_calibration_sha256=sha(CAMERA_TEMPLATE),
                  entrypoint_sha256=sha(Path(__file__)),
                  gpu_env=__import__("os").environ.get("CUDA_VISIBLE_DEVICES"),hashes={p:sha(ROOT/p) for p in files})
    save(args.output/"manifest.json",manifest)
    elapsed=0
    peak=0.
    if args.dock=="prep":
        sequence=["reach_bowl","grip","lift","place_table","release","retract","wait"]
    else:
        sequence=["reach_handle","grip","pull","release","reach_shelf","grip","lift","place_table","release","close_door","retract","wait"]
    with gzip.open(args.output/"physics.jsonl.gz","wt") as trail:
        trail.write(json.dumps(dict(t=0.,**raw))+"\n")
        for k in range(args.decisions):
            if elapsed>=args.seconds*120: break
            image=jpeg(sim,camera)
            (args.output/f"rgb-{k:02d}.jpg").write_bytes(image)
            measured=art.get_dof_positions()[0].copy()
            decision_seed=rng.randrange(2**31)
            if args.baseline=="vlm":
                request=dict(instruction=task["instruction"],rgb=base64.b64encode(image).decode(),seed=decision_seed,
                             allowed_actions=list(skills.available_actions),
                             joints=dict(zip(names,measured.tolist())),step=k,previous=actions[-1]["action"] if actions else None)
                http=Request(args.endpoint+"/act",data=json.dumps(request).encode(),headers={"Content-Type":"application/json"})
                with urlopen(http,timeout=180) as resp: reply=json.load(resp)
                action=reply["action"]
            elif recorded is not None:
                action=recorded[k]["action"]
                reply=dict(source_step=k,source_rgb=recorded[k]["rgb_sha256"],
                           joint_difference=float(np.max(np.abs(measured-recorded[k]["joints"]))))
            else:
                action=sequence[min(k,len(sequence)-1)] if args.baseline=="script" else "wait"
                reply={}
            waypoints=[(120,q.copy())] if args.baseline=="hold" else skills.target(action,measured)
            actions.append(dict(step=k,t=elapsed*DT,action=action,seed=decision_seed,joints=measured.tolist(),reply=reply,
                                rgb_sha256=hashlib.sha256(image).hexdigest()))
            save(args.output/"actions.json",actions)
            for count, target in waypoints:
                start=q.copy()
                target=np.asarray(target,dtype=np.float32)
                if target.shape!=q.shape or not np.isfinite(target).all() or count<=0:
                    raise ValueError("Invalid skill waypoint")
                for j in range(1,int(count)+1):
                    q=start+(target-start)*(j/count)
                    tick(q); elapsed+=1
                    values,raw=observe(elapsed*DT)
                    peak=max(peak,raw["angle_deg"])
                    changed=values!=frames[-1]["values"]
                    if changed or elapsed%24==0:
                        frames.append(dict(t=elapsed*DT,values=values))
                    if changed or elapsed%12==0:
                        trail.write(json.dumps(dict(t=elapsed*DT,**raw),separators=(",",":"))+"\n")
                    if elapsed>=args.seconds*120: break
                if elapsed>=args.seconds*120: break
        if frames[-1]["t"]!=elapsed*DT:
            frames.append(dict(t=elapsed*DT,values=values))
        at_budget=evaluate(task,dict(task=args.task,ended=True,frames=frames))["final"]
        decision_seconds=elapsed*DT
        # Optional sensitivity check: leave the final drive target unchanged,
        # advance the physical clock, and ask for no further policy decisions.
        for _ in range(round(args.settle_seconds/DT)):
            tick(q); elapsed+=1
            values,raw=observe(elapsed*DT)
            if values!=frames[-1]["values"] or elapsed%24==0:
                frames.append(dict(t=elapsed*DT,values=values))
            if elapsed%12==0:
                trail.write(json.dumps(dict(t=elapsed*DT,**raw),separators=(",",":"))+"\n")
        if frames[-1]["t"]!=elapsed*DT:
            frames.append(dict(t=elapsed*DT,values=values))
    episode=dict(task=args.task,ended=True,frames=frames)
    result=evaluate(task,episode)
    with gzip.open(args.output/"episode.json.gz","wt") as f: json.dump(episode,f)
    receipt=dict(final=result["final"],elapsed_sim_s=elapsed*DT,decisions=len(actions),peak_door_deg=peak,
                 at_budget=at_budget,decision_seconds=decision_seconds,settle_seconds=args.settle_seconds,
                 extracted=raw["extracted"],contact_reports=contacts.count,initial_values=first,
                 reason="time_limit" if decision_seconds>=args.seconds else "decision_limit")
    save(args.output/"result.json",receipt)
    print("PILOT RESULT",json.dumps(receipt,ensure_ascii=False),flush=True)
    if cooking: cooking.close()


def main():
    from isaaclab.app import add_launcher_args,launch_simulation
    p=argparse.ArgumentParser()
    add_launcher_args(p)
    p.add_argument("--task",choices=TASKS,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--decisions",type=int,default=12)
    p.add_argument("--seconds",type=int,default=60)
    p.add_argument("--baseline",choices=["vlm","hold","script","replay"],required=True)
    p.add_argument("--source-episode",type=Path)
    p.add_argument("--settle-seconds",type=float,default=0.,help="Passive post-budget observation window")
    p.add_argument("--dock",choices=["robot","prep"],default="robot")
    p.add_argument("--endpoint",default="http://127.0.0.1:18779")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.decisions<1 or a.seconds<1: p.error("positive horizon required")
    if not 0<=a.settle_seconds<=10: p.error("settling window must lie in [0,10] seconds")
    if (a.baseline=="replay")!=(a.source_episode is not None): p.error("replay requires --source-episode")
    if a.dock=="prep" and a.task!="B1": p.error("prep dock is only the B1 fixed-station diagnostic")
    a.output.mkdir(parents=True,exist_ok=False)
    a.headless=a.enable_cameras=True
    import isaaclab.sim as su
    from isaaclab_physx.physics import PhysxCfg
    cfg=su.SimulationCfg(dt=DT,device="cpu",physics=PhysxCfg(solver_type=1),
                         physics_prim_path="/World/PilotPhysics",render_interval=1000000)
    with launch_simulation(cfg,a):
        run(a,cfg,su)


if __name__=="__main__":
    main()
