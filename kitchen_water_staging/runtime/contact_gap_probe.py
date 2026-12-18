"""Compare PhysX contact reports with known gaps and gravity-supported boxes."""
import argparse
import json
from pathlib import Path


def main():
    from isaaclab.app import add_launcher_args,launch_simulation
    parser=argparse.ArgumentParser()
    add_launcher_args(parser)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    args.headless=True
    args.enable_cameras=False
    import isaaclab.sim as sim_utils
    from isaaclab_physx.physics import PhysxCfg
    cfg=sim_utils.SimulationCfg(dt=1/60,device="cpu",physics=PhysxCfg(solver_type=1),
                                physics_prim_path="/World/Physics")
    with launch_simulation(cfg,args):
        probe(args.output,sim_utils,cfg)


def probe(out,sim_utils,cfg):
    import carb
    import omni.usd
    from omni.physx import get_physx_simulation_interface
    from pxr import Gf,PhysxSchema,PhysicsSchemaTools,UsdGeom,UsdPhysics
    from evidence import ActiveContacts

    carb.settings.get_settings().set_bool("/physics/disableContactProcessing",False)
    stage=omni.usd.get_context().get_stage()
    sim=sim_utils.SimulationContext(cfg)
    from isaaclab.assets import RigidObjectCfg
    from isaaclab.utils import instantiate
    handles=[]
    bodies=(("Clear",.004,False),("Intersecting",-.002,False),("Loaded",.004,True))
    for i,(name,gap,gravity) in enumerate(bodies):
        for part,height in (("Support",.05),("Block",.15+gap)):
            cube=UsdGeom.Cube.Define(stage,f"/World/GapProbe/{name}/{part}")
            cube.CreateSizeAttr(.1)
            cube.AddTranslateOp().Set(Gf.Vec3d(i,0,height))
            prim=cube.GetPrim()
            UsdPhysics.CollisionAPI.Apply(prim)
            collision=PhysxSchema.PhysxCollisionAPI.Apply(prim)
            collision.CreateContactOffsetAttr(.01)
            collision.CreateRestOffsetAttr(0.)
            if part=="Block":
                UsdPhysics.RigidBodyAPI.Apply(prim)
                UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(.1)
                PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateDisableGravityAttr(not gravity)
                PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0)
        handles.append(instantiate(RigidObjectCfg(prim_path=f"/World/GapProbe/{name}/Block",spawn=None)))
    carb.settings.get_settings().set_bool("/physics/disableContactProcessing",False)
    stream=ActiveContacts([0,0,0],[1,0,0],[0,1,0])
    def collect(headers,data,*extra):
        stream.ingest(headers,data,lambda n:str(PhysicsSchemaTools.intToSdfPath(n)),None)
    sub=get_physx_simulation_interface().subscribe_contact_report_events(collect)
    sim.reset()
    # The startup warmup can resolve the authored overlap before tick 0.
    # Restore the declared negative control once at test initialization.
    import torch
    overlap=handles[1]
    pose=overlap.data.root_link_pose_w.torch.clone()
    pose[:,2]=.148
    overlap.write_root_link_pose_to_sim(pose)
    overlap.write_root_link_velocity_to_sim(torch.zeros((1,6),dtype=torch.float32))
    frames=[]
    for tick in range(90):
        sim.step(render=False)
        for body in handles: body.update(1/60)
        frames.append(dict(tick=tick+1,points=stream.snapshot()))
    sub=None
    measurements={}
    for name,gap,gravity in bodies:
        points=[p for frame in frames for p in frame["points"] if f"/{name}/" in p["a"]]
        separation=[p["separation_m"] for p in points if p["separation_m"] is not None]
        measurements[name]=dict(initial_surface_gap_m=gap,gravity=gravity,reported=len(points),
               min_separation_m=min(separation,default=None),max_separation_m=max(separation,default=None),
               max_impulse_Ns=max((p["impulse"] for p in points),default=None))
    clear=measurements["Clear"]
    loaded=measurements["Loaded"]
    cross=measurements["Intersecting"]
    passed=bool(clear["reported"] and clear["min_separation_m"] is not None
        and abs(clear["min_separation_m"]-.004)<.0005 and clear["max_impulse_Ns"]<1e-7
        and cross["min_separation_m"] is not None and cross["min_separation_m"]<0
        and loaded["max_impulse_Ns"] is not None and loaded["max_impulse_Ns"]>.0001)
    out.mkdir(exist_ok=True,parents=True)
    import gzip
    with gzip.open(out/"contacts.json.gz","wt") as f: json.dump(frames,f,allow_nan=False)
    receipt=dict(engine="CPU PhysX",steps=len(frames),contact_offset_m=.01,rest_offset_m=0,
        measurements=measurements,passed=passed)
    (out/"receipt.json").write_text(json.dumps(receipt,indent=2,allow_nan=False))
    print(json.dumps(receipt),flush=True)
    if not passed: raise RuntimeError("contact gap calibration not satisfied")


if __name__=="__main__":
    main()
