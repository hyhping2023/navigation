"""Privileged fixture: release the authored WashBasin into the current sink once."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
SITES = {"center":(.87,3.55), "rim":(.635,3.55), "offcenter":(.92,3.34)}
DT = 1/120


def run(args,cfg,su):
    import carb
    import numpy as np
    import omni.usd
    import omni.physx
    import omni.physics.tensors as tensors
    from pxr import UsdGeom, PhysicsSchemaTools
    from scipy.spatial.transform import Rotation
    from kitchen_eval.runner import FRAME, ITEMS
    from kitchen_eval.suite_plant import ContactSampler, MobileBase, SinkInterior, TORSO
    from kitchen_eval.food_physics import FoodPhysics

    ctx=omni.usd.get_context()
    assert ctx.open_stage(str(ROOT/"scene/kitchen.usda"))
    stage=ctx.get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    assert not stage.GetCompositionErrors()
    stage.GetPrimAtPath("/World/PhysicsScene").SetActive(False)
    base=MobileBase(stage)
    from kitchen_eval.suite_sink import install_sink_liner
    sink=install_sink_liner(stage)
    food=FoodPhysics(stage,cutting=True,cooking=True)
    sim=su.SimulationContext(cfg)
    carb.settings.get_settings().set_bool("/physics/disableContactProcessing",False)
    stage_id=int(ctx.get_stage_id())
    sampler=ContactSampler(stage,stage_id)
    sim.reset()
    sv=tensors.create_simulation_view("numpy",stage_id=stage_id)
    assert sv.device_ordinal==-1
    art=sv.create_articulation_view(TORSO)
    view=sv.create_rigid_body_view(ITEMS+"/WashBasin")
    assert art.count==view.count==1
    food.bind(sv)
    names=list(art.shared_metatype.dof_names)
    home=json.loads((ROOT/"robot/home.json").read_text())
    q=np.array([[home.get(n,.04) for n in names]],dtype=np.float32)
    idx=np.array([0],np.uint32)
    art.set_dof_positions(q.copy(),idx)
    art.set_dof_velocities(np.zeros_like(q),idx)
    def tick():
        art.set_dof_position_targets(q,idx)
        sim.step(render=False)
        food.step(DT)
    def sample(t):
        tf=view.get_transforms()[0]
        xyz=(tf[:3]@base.inv[:3,:3]+base.inv[3,:3]).tolist()
        vel=view.get_velocities()[0]
        support=[parent for child,parent in sampler.read()["support"] if child=="WashBasin"]
        supported_shapes=set()
        for keys,(loads,_) in sampler.active.items():
            if ("WashBasin","Sink") in loads:
                supported_shapes.update(v for k in keys if "/Workstations/Sink/" in (v:=sampler.cache[k][0]))
        return dict(t=t,xyz_m=xyz,linear_m_s=float(np.linalg.norm(vel[:3])),
                    angular_rad_s=float(np.linalg.norm(vel[3:])),
                    upright=float(Rotation.from_quat(tf[3:]).apply([0.,0.,1.])[2]),
                    supports=sorted(support), sink_load_shapes=sorted(supported_shapes),
                    footprint_inside=sink.contains("WashBasin",xyz))
    for _ in range(120):tick()
    before=sample(0.)
    if "Plate" not in before["supports"]:
        raise RuntimeError("Basin did not start supported by the plate")
    nominal=[*SITES[args.site],sink.rim+.035]
    local_to_world=np.linalg.inv(base.inv)
    tf=view.get_transforms().copy()
    tf[0,:3]=np.asarray(nominal)@local_to_world[:3,:3]+local_to_world[3,:3]
    view.set_transforms(tf,idx)
    view.set_velocities(np.zeros((1,6),np.float32),idx)
    trace=[]
    for i in range(360):
        tick()
        trace.append(sample((i+1)*DT))
    hold=trace[-60:]
    fn=lambda r: ("Sink" in r["supports"] and r["footprint_inside"]
                   and r["linear_m_s"]<.025 and r["angular_rad_s"]<.35)
    fraction=lambda pred:sum(bool(pred(r)) for r in hold)/len(hold)
    sources=[ROOT/"scene/kitchen.usda",ROOT/"scene/fixtures.usda",ROOT/"assets/tableware.usda",
             ROOT.parent/"classroom_scene/assets/derived/Sink054.usda",ROOT/"kitchen_eval/suite_plant.py",ROOT/"kitchen_eval/suite_sink.py",
             Path(__file__)]
    receipt=dict(kind="privileged empty-basin fixture, no policy actions",site=args.site,physics="CPU PhysX",
                 hz=120,settle_window_s=.5,sink_rim_z_m=sink.rim,release_pose_layout_m=nominal,
                 original_stack=before,last=trace[-1],
                 min_z_m=min(r["xyz_m"][2] for r in trace),
                 terminal_sink_support_fraction=fraction(lambda r:"Sink" in r["supports"]),
                 terminal_interior_fraction=fraction(lambda r:r["footprint_inside"]),
                 terminal_supported_settled_inside_fraction=fraction(fn),
                 terminal_max_linear_m_s=max(r["linear_m_s"] for r in hold),
                 terminal_max_angular_rad_s=max(r["angular_rad_s"] for r in hold),
                 terminal_peak_to_peak_xyz_m=np.ptp([r["xyz_m"] for r in hold],axis=0).tolist(),
                 sources={str(s.relative_to(ROOT.parent)):hashlib.sha256(s.read_bytes()).hexdigest() for s in sources},
                 trajectory_10hz=trace[11::12])
    args.output.write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n")
    print(args.site, receipt["terminal_supported_settled_inside_fraction"],receipt["last"],flush=True)
    food.close()


if __name__=="__main__":
    from isaaclab.app import add_launcher_args, launch_simulation
    parser=argparse.ArgumentParser()
    add_launcher_args(parser)
    parser.add_argument("--site",choices=SITES,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    args.headless=True
    args.enable_cameras=False
    import isaaclab.sim as su
    from isaaclab_physx.physics import PhysxCfg
    cfg=su.SimulationCfg(dt=DT,device="cpu",physics=PhysxCfg(solver_type=1),
                         physics_prim_path="/World/SuitePhysics",render_interval=1000000)
    with launch_simulation(cfg,args):
        run(args,cfg,su)
