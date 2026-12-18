"""Run real, freshly initialized full-kitchen trials at 120 Hz, with an RGB model."""
import argparse
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kitchen_eval.catalog import load_catalog
from kitchen_eval.runner import DT, FRAME, ITEMS, jpeg
from kitchen_eval.suite_plant import ContactSampler, MobileBase, TORSO, salt_raycast
from kitchen_eval.seasoning import CUBES, STATION_BODIES, SeasoningStation
from kitchen_eval.suite_sink import install_sink_liner
from kitchen_eval.water import LiveWater

OBJECTS = ("Plate","WashBasin","BowlLarge","BowlSmall","Dicer","Pot","WaterBowl")
# Each vessel's top interior radius and rim height, in metres, from the authored assets.
VESSELS = {"Plate":(.112,.022),"WashBasin":(.088,.065),"BowlLarge":(.075,.076),
           "BowlSmall":(.064,.064),"Pot":(.092,.0674)}


def inside_supported(poses, support):
    """Follow measured loads through contents whose bottom origins lie over the interior."""
    children = {}
    for item, parent in support:
        children.setdefault(parent, set()).add(item)
    result = {}
    for vessel,(radius,height) in VESSELS.items():
        p = poses[vessel]
        inv = Rotation.from_quat(p[3:]).inv()
        found = set()
        pending = [vessel]
        while pending:
            for child in children.get(pending.pop(), ()):
                if child in found or child == vessel or child not in poses:
                    continue
                rel = inv.apply(np.subtract(poses[child][:3],p[:3]))
                if -.004 <= rel[2] <= height + .005 and np.linalg.norm(rel[:2]) < radius:
                    found.add(child)
                    pending.append(child)
        result[vessel] = sorted(found)
    return result


class StateSampler:
    def __init__(self, sv, base, contacts, food, sink, seasoning, water=None):
        from pxr import Usd, UsdGeom
        self.base,self.contacts,self.food = base,contacts,food
        def view(name):
            v = sv.create_rigid_body_view(ITEMS + "/" + name)
            if v.count != 1:
                raise RuntimeError("Missing rigid body " + name)
            return v
        self.views = {n:view(n) for n in (*OBJECTS, *STATION_BODIES)}
        self.seasoning = seasoning
        self.water = LiveWater(base.stage) if water is None else water
        self.water.bind(sv)
        self.salt_raycast = salt_raycast(np.linalg.inv(base.inv))
        self.case = view("Fridge/Case")
        self.door = view("Fridge/Door")
        self.target = None
        self.sink = sink
        bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render,
                                                            UsdGeom.Tokens.proxy, UsdGeom.Tokens.guide])
        xf = UsdGeom.XformCache()
        board = base.stage.GetPrimAtPath(FRAME+"/RetainedFixtures/Workstations/CuttingBoard")
        dicer = base.stage.GetPrimAtPath(ITEMS+"/Dicer")
        def corners(prim):
            box = bounds.ComputeUntransformedBound(prim).ComputeAlignedRange()
            if box.IsEmpty():
                raise RuntimeError("Missing geometry bounds for "+str(prim.GetPath()))
            return [box.GetCorner(i) for i in range(8)]
        board_world = xf.GetLocalToWorldTransform(board)
        board_points = np.array([board_world.Transform(c) for c in corners(board)])
        self.board_bounds = self.xy_bounds(board_points @ base.inv[:3,:3] + base.inv[3,:3])
        self.dicer_corners = np.asarray(corners(dicer))

    @staticmethod
    def xy_bounds(points):
        return [float(x) for x in (*points[:,:2].min(axis=0),*points[:,:2].max(axis=0))]

    def read(self, dt, art):
        facts = self.contacts.read()
        water = self.water.read(dt, facts["support"], self.food.active)
        overlay = self.food.step(dt, wet_dt_s=water["wet_dt_s"])
        active = overlay["active_foods"]
        views = {**self.views, **{n:self.food.views[n] for n in active}}
        poses,bodies = {},{}
        for name,view in views.items():
            p = view.get_transforms()[0]
            vel = view.get_velocities()[0]
            xyz = (p[:3] @ self.base.inv[:3,:3] + self.base.inv[3,:3]).tolist()
            rot = self.base.layout_rotation.inv() * Rotation.from_quat(p[3:])
            poses[name] = xyz + rot.as_quat().tolist()
            bodies[name] = xyz + [float(np.linalg.norm(vel[:3])),float(np.linalg.norm(vel[3:]))]
        case = self.case.get_transforms()[0]
        case_rot = Rotation.from_quat(case[3:])
        door_rot = Rotation.from_quat(self.door.get_transforms()[0,3:])
        q = (case_rot.inv()*door_rot).as_quat()
        angle = (math.degrees(2*math.atan2(q[2],q[3]))+180.)%360.-180.
        if self.target is None:
            handle = case[:3] + case_rot.apply([.117,.260,.215])
            handle = handle @ self.base.inv[:3,:3] + self.base.inv[3,:3]
            self.target = min(("TomatoLeft","TomatoRight"),
                              key=lambda n:np.linalg.norm(handle-poses[n][:3]))
        dicer = poses["Dicer"]
        dicer_points = Rotation.from_quat(dicer[3:]).apply(self.dicer_corners) + dicer[:3]
        facts.update(water=water, board_bounds_xy=self.board_bounds, dicer_bounds_xy=self.xy_bounds(dicer_points))
        facts.update(bodies=bodies, poses=poses, angle_deg=angle,
                     cuts=overlay["events"], active_foods=sorted(active),
                     thermal=overlay["thermal"], target_tomato=self.target,
                     contents=inside_supported(poses,facts["support"]),
                     base_pose=self.base.pose(art))
        facts["contents"]["Sink"] = sorted(n for n,p in facts["support"]
                                         if p=="Sink" and n in poses and self.sink.contains(n,poses[n]))
        facts["seasoning"] = self.seasoning.step(dt, poses, facts, self.salt_raycast)
        return facts


def jpeg_pair(sim, camera, operator_camera):
    """Render the policy camera and the operator third-person camera together."""
    from PIL import Image
    from isaaclab_physx.renderers.isaac_rtx_renderer_utils import ensure_isaac_rtx_render_update
    for _ in range(2):
        sim.render()
        ensure_isaac_rtx_render_update(force=True)
        camera.update(1/60, force_recompute=True)
        operator_camera.update(1/60, force_recompute=True)
    def encode(cam):
        image = cam.data.output["rgb"].torch[0,:,:,:3].cpu().numpy()
        if image.shape != (364,640,3) or image.std() < 1:
            raise RuntimeError("Empty calibrated head camera")
        out=io.BytesIO()
        Image.fromarray(image).convert("RGB").save(out,format="JPEG",quality=88)
        return out.getvalue()
    return encode(camera), encode(operator_camera)

def run_episode(spec, request, cfg, su):
    import carb
    import omni.usd
    import omni.physics.tensors as tensors
    from kitchen_eval.suite_episode import Episode
    from kitchen_eval.suite_evidence import SuiteObserver
    from kitchen_eval.food_physics import FoodPhysics

    task = request["task"]
    observer = SuiteObserver(task)
    ctx = omni.usd.get_context()
    if not ctx.open_stage(str(ROOT/"scene/kitchen.usda")):
        raise RuntimeError("Cannot open composed kitchen")
    stage = ctx.get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    if stage.GetCompositionErrors():
        raise RuntimeError(str(stage.GetCompositionErrors()))
    stage.GetPrimAtPath("/World/PhysicsScene").SetActive(False)
    base = MobileBase(stage)
    sink = install_sink_liner(stage)
    seasoning = SeasoningStation.from_stage(stage)
    water = LiveWater(stage)
    # The same physical cutting/cooking affordances are available for every task.
    food = FoodPhysics(stage, cutting=True, cooking=True, water_required=task in {"D1", "D3"})
    ep = Episode(spec,task,request["seed"],Path(request["out"]))
    try:
        sim = su.SimulationContext(cfg)
        settings = carb.settings.get_settings()
        settings.set_bool("/physics/disableContactProcessing",False)
        settings.set_bool("/rtx/sdg/force/disableColorRender",False)
        cam = base.camera()
        opcam = base.operator_camera()
        stage_id = int(ctx.get_stage_id())
        contacts = ContactSampler(stage,stage_id)
        sim.reset()
        sv = tensors.create_simulation_view("numpy",stage_id=stage_id)
        if sv.device_ordinal != -1:
            raise RuntimeError("Expected CPU PhysX")
        art = sv.create_articulation_view(TORSO)
        if art.count!=1:
            raise RuntimeError("Expected one mobile L1 articulation")
        food.bind(sv)
        sampler = StateSampler(sv,base,contacts,food,sink,seasoning,water)
        names = list(art.shared_metatype.dof_names)
        home = json.loads((ROOT/"robot/home.json").read_text())
        target = np.array([[home.get(n,.04) for n in names]],dtype=np.float32)
        idx = np.array([0],dtype=np.uint32)
        art.set_dof_positions(target.copy(),idx)
        art.set_dof_velocities(np.zeros_like(target),idx)
        def tick(q):
            art.set_dof_position_targets(q,idx)
            sim.step(render=False)
            return sampler.read(DT,art)

        for step in range(120):
            facts = tick(target)
            values = observer.sample((step-119)*DT,facts)
        nominal = json.loads((ROOT/"layout.json").read_text())["robot_dock"]
        start = facts["base_pose"]
        if np.linalg.norm(np.array(start[:2])-nominal["xy"])>.012 or abs(start[2]-math.radians(nominal["yaw_deg"]))>.02:
            raise RuntimeError(f"Measured mobile L1 reset {start}, expected {nominal}")
        required = {("TomatoLeft","Shelf"),("TomatoRight","Shelf"),("BowlSmall","BowlLarge"),
                    ("BowlLarge","WashBasin"),("Pear","TableB"),("Apple","TableB"),("WaterBowl","TableB")}
        if not required.issubset(set(map(tuple,facts["support"]))) or abs(facts["angle_deg"])>3.:
            raise RuntimeError("Failed kitchen reset: "+str(facts["support"]))
        water_state = facts["water"]
        if (water_state["bowl_ml"], water_state["pot_ml"], water_state["spilled_ml"],
                water_state["attempts"]) != (200., 0., 0., 0):
            raise RuntimeError(f"Failed water bowl reset: {water_state}")
        station = facts["seasoning"]
        if not (station and station["salt_in_tray"] and station["lid_seated"]
                and set(station["jar_ids"]) == set(CUBES)):
            raise RuntimeError(f"Failed seasoning station reset: {station}")
        limits = art.get_dof_limits()[0].tolist()
        ep.reset(names,art.get_dof_positions()[0].tolist(),start,limits)
        ep.observe(0.,values,facts)
        decimation = round(1/(spec["control_hz"]*DT))
        if not np.isclose(decimation*DT*spec["control_hz"],1):
            raise ValueError("Control rate must divide the 120 Hz physics clock")
        elapsed = 0
        max_ticks = round(spec["seconds"]/DT)
        reason = "decision_limit"
        for _ in range(spec["decisions"]):
            policy_rgb, operator_rgb = jpeg_pair(sim, cam, opcam)
            action = ep.action(policy_rgb,art.get_dof_positions()[0].tolist(),facts["base_pose"],operator_rgb)
            if action["done"]:
                reason = "model_done"
                break
            target = np.asarray([action["joints"]],dtype=np.float32)
            for _ in range(min(decimation,max_ticks-elapsed)):
                base.command(action["base_velocity"],facts["base_pose"][2])
                facts = tick(target)
                elapsed += 1
                ep.observe(elapsed*DT,observer.sample(elapsed*DT,facts),facts)
            if elapsed>=max_ticks:
                reason = "time_limit"
                break
        base.command([0.,0.,0.],facts["base_pose"][2])
        for _ in range(round(spec["settle_seconds"]/DT)):
            facts = tick(target)
            elapsed += 1
            ep.observe(elapsed*DT,observer.sample(elapsed*DT,facts),facts)
        receipt = ep.finish(reason)
        print("SUITE RESULT", json.dumps(receipt,ensure_ascii=False),flush=True)
    finally:
        ep.close()
        food.close()


def main():
    # Spawn a new Kit/PhysX process for each row in a multi-episode request.
    # A cached contact subscription, food identity, or articulation cannot carry over.
    early = argparse.ArgumentParser(add_help=False)
    early.add_argument("--request",type=Path,required=True)
    parsed, remaining = early.parse_known_args()
    data = json.loads(parsed.request.read_text())
    episodes = data["episodes"]
    if not episodes or any(e["task"] not in load_catalog() for e in episodes):
        raise ValueError("Request requires a nonempty list of known kitchen tasks")
    if len(episodes)>1:
        with tempfile.TemporaryDirectory(prefix="kitchen-suite-") as td:
            for i,episode in enumerate(episodes):
                single = Path(td)/f"request-{i}.json"
                single.write_text(json.dumps(dict(spec=data["spec"],episodes=[episode])))
                subprocess.run([sys.executable,"-u",str(Path(__file__).resolve()),
                                "--request",str(single),*remaining],check=True)
        return
    from isaaclab.app import add_launcher_args,launch_simulation
    p = argparse.ArgumentParser(parents=[early])
    add_launcher_args(p)
    args = p.parse_args()
    args.headless = args.enable_cameras = True
    import isaaclab.sim as su
    from isaaclab_physx.physics import PhysxCfg
    cfg = su.SimulationCfg(dt=DT,device="cpu",physics=PhysxCfg(solver_type=1),
                           physics_prim_path="/World/SuitePhysics",render_interval=1000000)
    with launch_simulation(cfg,args):
        run_episode(data["spec"],episodes[0],cfg,su)


if __name__=="__main__":
    main()
