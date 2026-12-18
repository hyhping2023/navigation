"""Run a composed SDK robot + task reset and real 16-channel actions on CPU PhysX.

Development modes: validate a repeatable reset, or run a policy over a JSON-lines pipe.
Only the observation channel is sent to the child. Scene state goes to a separate private log.
"""
import argparse
import gzip
import hashlib
import json
import math
import os
import shlex
import subprocess
import sys
from pathlib import Path

from scene import BENCH, FRAME, FRIDGE, KITCHEN, PROPS, RIG, compose, convex_round_colliders, visual_marks

sys.path.insert(0,str(BENCH))
from tasks.manifest import asset_hashes, canonical, digest, instance, static_errors
from tasks.reach import blocked

ORDER = [f"xarm_{side}_joint{n}" for side in ("left","right") for n in range(1,8)] + [
    "xarm_left_finger_joint1","xarm_right_finger_joint1"]


def main():
    from isaaclab.app import add_launcher_args, launch_simulation
    parser=argparse.ArgumentParser()
    add_launcher_args(parser)
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--task")
    source.add_argument("--manifest-file",type=Path,help="Private saved reset, including an explicitly versioned development variant")
    parser.add_argument("--split",default="dev",choices=("train","dev","id","shift"))
    parser.add_argument("--index",type=int,default=0)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--robot-asset",type=Path,default=BENCH/"robot/l1_bimanual.usda")
    parser.add_argument("--home",type=Path,default=BENCH/"robot/home.json",help="JSON mapping of SDK arm joint names to radians")
    parser.add_argument("--rgbd",action="store_true")
    parser.add_argument("--calibration",type=Path,action="append",default=[],help="Version-bound private scorer calibration")
    parser.add_argument("--evidence",action="store_true",help="Record independent 60 Hz scorer evidence")
    parser.add_argument("--policy",help="JSON-lines policy command; requires --rgbd")
    parser.add_argument("--steps",type=int,default=60,help="Physics ticks after initial settling")
    args=parser.parse_args()
    if args.policy and not args.rgbd: parser.error("--policy requires --rgbd")
    if args.manifest_file:
        manifest=json.loads(args.manifest_file.read_text())
        fields=("dock","objects","regions","door_angle_deg")
        if digest(canonical({k:manifest[k] for k in fields}))!=manifest["physical_id"]:
            parser.error("saved manifest physical hash mismatch")
        if manifest["asset_sha256"]!=asset_hashes():
            parser.error("saved manifest references different kitchen layers")
        dock=manifest["dock"]
        if blocked(*dock["position_m"][:2],dock["yaw_deg"]) or static_errors(manifest):
            parser.error("saved manifest failed static placement checks")
        normal=instance(manifest["task_id"],manifest["split"],manifest["index"])
        if set(normal["objects"])!=set(manifest["objects"]):
            parser.error("saved manifest changed movable inventory")
        if manifest["physical_id"]!=normal["physical_id"]:
            if manifest["split"]!="dev" or manifest["instance_id"]==normal["instance_id"]:
                parser.error("modified starts require a new development instance ID")
    else:
        manifest=instance(args.task,args.split,args.index)
    if not 1 <= args.steps <= manifest["timeout_s"]*60: parser.error("step count outside task budget")
    args.headless=True
    args.enable_cameras=args.rgbd
    import isaaclab.sim as su
    from isaaclab_physx.physics import PhysxCfg
    cfg=su.SimulationCfg(dt=1/60,device="cpu",physics=PhysxCfg(solver_type=1),
        physics_prim_path="/World/BenchmarkPhysics",render_interval=12,enable_scene_query_support=True)
    with launch_simulation(cfg,args):
        execute(args,manifest,su,cfg)


def execute(args, m, su, cfg):
    import base64
    import io
    import numpy as np
    import torch
    import omni.usd
    from pxr import Gf, Usd, UsdGeom, UsdLux
    from scipy.spatial.transform import Rotation as Rot
    from isaaclab.assets import ArticulationCfg, RigidObjectCfg
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.utils import instantiate
    from sensor import Femto

    out=args.output
    out.mkdir(parents=True,exist_ok=True)
    private=out/"private"
    private.mkdir(mode=0o700,exist_ok=False)
    (private/"manifest.json").write_text(json.dumps(m,ensure_ascii=False,indent=2))
    robot_meta=json.loads((BENCH/"robot/asset.json").read_text())
    ctx=omni.usd.get_context()
    if not ctx.open_stage(str(KITCHEN.resolve(strict=True))): raise RuntimeError("cannot open kitchen")
    stage=ctx.get_stage()
    classroom=stage.GetPrimAtPath("/World/ClassroomAxis/Classroom")
    room_meshes=sum(p.IsA(UsdGeom.Mesh) for p in Usd.PrimRange(classroom))
    if not room_meshes: raise RuntimeError("referenced classroom scan has no composed meshes")
    cams=compose(stage,m["dock"],robot=args.robot_asset,objects=m["objects"])
    converted=convex_round_colliders(stage)
    visual_marks(stage,m)
    light=UsdLux.DomeLight.Define(stage,"/World/BenchmarkDome")
    light.CreateIntensityAttr(700.)
    sim=su.SimulationContext(cfg)
    def art(path,regex):
        return instantiate(ArticulationCfg(prim_path=path,spawn=None,
            actuators={"sdk":ImplicitActuatorCfg(joint_names_expr=regex,stiffness=None,damping=None)}))
    bot=art(RIG+robot_meta["articulation"],ORDER)
    fridge=art(FRIDGE+"/body",["door_hinge"])
    props={key:instantiate(RigidObjectCfg(prim_path=PROPS+"/"+key,spawn=None)) for key in m["objects"]}
    rig=Femto(cams) if args.rgbd else None
    from calibration import read_calibrations
    robot_digest=hashlib.sha256(args.robot_asset.read_bytes()).hexdigest()
    fragments=list(args.calibration)
    default_pads=BENCH/"robot/pad_calibration.json"
    if default_pads.is_file() and default_pads.resolve() not in {p.resolve() for p in fragments}:
        if json.loads(default_pads.read_text()).get("robot_layer_sha256")==robot_digest:
            fragments.insert(0,default_pads)
    calibration,calibration_receipts=read_calibrations(fragments,m,robot_digest)
    recorder = None
    if args.evidence:
        import carb
        from evidence import EvidenceRecorder
        carb.settings.get_settings().set_bool("/physics/disableContactProcessing",False)
        recorder=EvidenceRecorder(stage,m,calibration=calibration)
        recorder.begin_episode()
        recorder.subscribe()
    sim.reset()
    names=list(bot.joint_names)
    by_index=[names.index(name) for name in ORDER]
    joints=robot_meta["joints"]
    low=np.array([float(joints[name]["limits"]["lower"]) for name in ORDER])
    high=np.array([float(joints[name]["limits"]["upper"]) for name in ORDER])
    target=np.zeros(16)
    target[-2:]=high[-2:]
    if args.home:
        home=json.loads(args.home.read_text())
        if set(home)!=set(ORDER[:-2]): raise ValueError("home must set all 14 arm axes")
        target[:-2]=[home[n] for n in ORDER[:-2]]
    if not np.isfinite(target).all() or np.any(target<low) or np.any(target>high):
        raise ValueError("home outside SDK limits")
    def command(vec):
        arr=np.asarray(vec,dtype=np.float32)
        if arr.shape!=(16,) or not np.isfinite(arr).all() or np.any(arr<low-1e-6) or np.any(arr>high+1e-6):
            raise ValueError("policy requested invalid 16-axis target")
        bot.set_joint_position_target(torch.from_numpy(arr)[None,:],joint_ids=by_index)
        bot.write_data_to_sim()
    full=bot.data.joint_pos.torch.clone()
    full.zero_()
    full[:,by_index]=torch.as_tensor(target,dtype=full.dtype)
    for i,n in enumerate(names):
        if "finger_joint" in n: full[:,i]=.044
    bot.write_joint_state_to_sim(full,torch.zeros_like(full))
    door=fridge.data.joint_pos.torch.clone()
    door.fill_(math.radians(m["door_angle_deg"]))
    fridge.write_joint_state_to_sim(door,torch.zeros_like(door))
    frame=UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(FRAME))
    inv=np.array(frame.GetInverse())
    rot=Rot.from_matrix(inv[:3,:3].T)
    def state(row):
        if len(row)!=13 or not np.isfinite(row).all(): raise ValueError("invalid measured rigid-body state")
        return {"position_m":(np.asarray(row[:3])@inv[:3,:3]+inv[3,:3]).tolist(),
            "orientation_xyzw":(rot*Rot.from_quat(row[3:7])).as_quat().tolist(),
            "linear_velocity_m_s":rot.apply(row[7:10]).tolist(),"angular_velocity_rad_s":rot.apply(row[10:13]).tolist()}
    def world_state():
        return {n:state(p.data.root_link_state_w.torch[0].cpu().numpy()) for n,p in props.items()}
    def take_step():
        command(target)
        sim.step(render=False)
        for p in [bot,fridge,*props.values()]: p.update(1/60)
    for i in range(60):
        take_step()
        if not torch.isfinite(bot.data.joint_pos.torch).all() or not torch.isfinite(bot.data.root_link_pos_w.torch).all():
            raise RuntimeError(f"Non-finite physical robot state at settle tick {i}; no score")
    start=world_state()
    q0=bot.data.joint_pos.torch[0,by_index].cpu().tolist()
    report={"case":m["instance_id"],"physical_id":m["physical_id"],"kind":"sdk_reset_and_action",
            "classroom_mesh_count":room_meshes,"gpu":os.environ["CUDA_VISIBLE_DEVICES"],"backend":"cpu","action_channels":ORDER,
            "robot_layer_sha256":robot_digest,"calibrations":calibration_receipts,
            "requested_home":target.tolist(),"physics_joint_names":names,"round_proxy_count":len(converted),"collision_version":"round-hull32-v1",
            "settled_door_deg":math.degrees(fridge.data.joint_pos.torch[0,0].item()),
            "settled_q":q0,"settled_objects":start,"score":None,"steps_completed":0}
    expected_torso=(np.r_[m["dock"]["position_m"][:2],.252387592])
    root_pos=bot.data.root_link_pos_w.torch[0].cpu().numpy()@inv[:3,:3]+inv[3,:3]
    report["torso_position_m"]=root_pos.tolist()
    report["dock_mount_error_m"]=float(np.linalg.norm(root_pos-expected_torso))
    report["max_settled_object_speed_m_s"]=float(max(np.linalg.norm(v["linear_velocity_m_s"]) for v in start.values()))
    report["max_settled_placement_error_m"]=float(max(np.linalg.norm(np.subtract(o["position_m"],
            m["objects"][name]["position_m"])) for name,o in start.items()))
    if not np.isfinite(report["dock_mount_error_m"]) or report["dock_mount_error_m"]>.01:
        raise RuntimeError(f"Dock anchor mismatch: {report['dock_mount_error_m']} m")
    (private/"reset.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    report["reset_source_sha256"]=m["asset_sha256"]
    report["reset_protocol"]=m["schema_version"]
    scored_frames=[]
    def record(tick,objects):
        if recorder is None: return
        pose=bot.data.body_link_pose_w.torch[0].cpu().numpy()
        vel=bot.data.body_link_vel_w.torch[0].cpu().numpy()
        links={name:state(np.r_[pose[i],vel[i]]) for i,name in enumerate(bot.body_names)}
        frame=recorder.sample(tick,tick/60,objects,links,
                math.degrees(fridge.data.joint_pos.torch[0,0].item()),
                math.degrees(fridge.data.joint_vel.torch[0,0].item()))
        scored_frames.append(frame)
    record(0,start)
    if recorder is not None:
        with gzip.open(private/"reset-contacts.json.gz","wt") as f:
            json.dump(recorder.last_raw,f,allow_nan=False)
        report["reset_supports"]={k:v["supports"] for k,v in scored_frames[0]["objects"].items()}
        report["reset_violations"]=scored_frames[0]["violations"]
        report["reset_contact_capabilities"]=recorder.capabilities
    policy=None
    if rig:
        frames=rig.frames(sim,6)
        report["camera"]=rig.save(frames,out)
        if not report["camera"]["nonempty"]:
            raise RuntimeError("Invalid sensor observation: empty color or registered depth")
    if args.policy:
        policy=subprocess.Popen(shlex.split(args.policy),stdin=subprocess.PIPE,stdout=subprocess.PIPE,
            text=True,bufsize=1)
    def observation(tick,frames):
        from PIL import Image
        rgb,_,depth=frames
        def encode(arr,fmt):
            buf=io.BytesIO()
            Image.fromarray(arr).save(buf,format=fmt)
            return base64.b64encode(buf.getvalue()).decode("ascii")
        return {"instruction":m["instruction"],"tick":tick,"joint_order":ORDER,
            "q":bot.data.joint_pos.torch[0,by_index].cpu().tolist(),"rgb_jpeg":encode(rgb,"JPEG"),
            "depth_registered_mm_png":encode(np.rint(depth*1000).astype(np.uint16),"PNG"),
            "K_rgb":rig.k["RGB"],"rgb_optical_to_base":rig.rgb_optical_to_base,
            "joint_limits":[list(pair) for pair in zip(low,high)]}
    plan=[target]*4
    try:
        import contextlib
        with contextlib.ExitStack() as files:
            log=files.enter_context(gzip.open(private/"physics.jsonl.gz","xt"))
            sensor_log=files.enter_context(gzip.open(private/"policy-io.jsonl.gz","xt")) if policy else None
            raw_log=files.enter_context(gzip.open(private/"raw-contacts.jsonl.gz","xt")) if recorder else None
            for tick in range(args.steps):
                if policy and tick%12==0:
                    obs=observation(tick,frames if tick==0 else rig.frames(sim))
                    policy.stdin.write(json.dumps(obs)+"\n")
                    policy.stdin.flush()
                    import select
                    if not select.select([policy.stdout],[],[],30)[0]:
                        raise TimeoutError("policy response timed out")
                    answer=json.loads(policy.stdout.readline())
                    sensor_log.write(json.dumps({"observation":obs,"answer":answer},allow_nan=False)+"\n")
                    if answer.get("finish"): break
                    if "joint_trajectory" in answer:
                        plan=answer["joint_trajectory"]
                        if len(plan)!=4: raise ValueError("Expected four 20 Hz setpoints")
                    else:
                        plan=[answer["joint_targets"]]*4
                if policy and tick%3==0:
                    target=plan[(tick%12)//3]
                take_step()
                objects=world_state()
                record(tick+1,objects)
                if raw_log: raw_log.write(json.dumps(recorder.last_raw,allow_nan=False)+"\n")
                log.write(json.dumps({"tick":tick+1,"objects":objects,"door_rad":fridge.data.joint_pos.torch[0,0].item(),
                    "q":bot.data.joint_pos.torch[0,by_index].cpu().tolist(),"command":list(target)})+"\n")
                report["steps_completed"]=tick+1
    finally:
        if policy:
            policy.terminate()
            try: policy.wait(timeout=3)
            except subprocess.TimeoutExpired:
                policy.kill()
                policy.wait()
    if recorder is not None:
        recorder.close()
        trace={"schema":"kitchen-evaluator-v1","instance_id":m["instance_id"],"physical_id":m["physical_id"],
               "physics_hz":60,"capabilities":recorder.capabilities,"frames":scored_frames}
        from scoring.manifest_adapter import score_manifest
        (private/"scorer-calibration.json").write_text(json.dumps(calibration,indent=2,allow_nan=False))
        report["evidence_capabilities"]=recorder.capabilities
        report["score"]=score_manifest(m,trace,calibration=calibration)
        report["formal_evaluation"]=False
        report["policy"]=args.policy or "hold_at_reset"
        with gzip.open(private/"scorer-trace.json.gz","wt") as f:
            json.dump(trace,f,allow_nan=False,separators=(",",":"))
        (private/"contacts.json").write_text(json.dumps(recorder.diagnostics,indent=2,default=str))
    report["status"]="completed"
    (out/"receipt.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("SDK_EPISODE",m["instance_id"],report["steps_completed"],report["dock_mount_error_m"],flush=True)


if __name__=="__main__":
    main()
