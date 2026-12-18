"""Enclosure and measured-geometry checks for constant pure-motion envelopes."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"vlm_memory_lab/src"))
from vlm_memory_lab.estimation.depth_motion import optical_to_base
from vlm_memory_lab.geometry.free_volume import box_vertices,local_from_base
from vlm_memory_lab.geometry.initial_cover import FixedInitialClearance,InitialDepthCover
from vlm_memory_lab.geometry.primitive_envelope import PrimitiveEnvelopeGuard
from vlm_memory_lab.geometry.selective_volume import SelectiveFreeVolumeMemory
from vlm_memory_lab.geometry.swept_body import SweptBodyGuard
from vlm_memory_lab.geometry.v17_pixel_volume import transform


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runtime-dir",type=Path,required=True);p.add_argument("--replay-dir",type=Path,required=True)
    p.add_argument("--config",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True)
    a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False)
    rt=json.loads((a.runtime_dir/"runtime.json").read_text());rep=json.loads((a.replay_dir/"clean_replay.json").read_text());cfg=json.loads(a.config.read_text())
    reference=SweptBodyGuard(rt["collision_bounds_from_current_usd"]);fast=PrimitiveEnvelopeGuard(rt["collision_bounds_from_current_usd"])
    checks={};controls=[];rng=np.random.default_rng(2026111402)
    always=lambda vv,hh:{"geometry_supported":True}
    corner_count=0
    # The complete new envelope must contain every reference command/brake
    # sample including the reference's integration/sampling padding.
    for v,w in [(.03,0),(-.03,0),(0,.1),(0,-.1)]:
        for duration in [.05,.2,1.,2.]:
            pose=np.r_[rng.uniform(-.2,.2,size=2),rng.uniform(-np.pi,np.pi)]
            trace=[];reference.assess(pose,v,w,duration,always,support_valid=True,tracking_valid=True,audit_trace=trace)
            env,_=fast.envelopes(pose,v,w,duration);contained=True
            inverse=np.linalg.inv(local_from_base(pose))
            for t in trace:
                for (_,low,high),box in zip(reference.boxes,env):
                    pad=.04+t["extra_xy_m"]
                    vv=transform(box_vertices(low-[pad,pad,0],high+[pad,pad,0]),local_from_base(t["pose"]))
                    local=transform(vv,inverse)
                    contained &= bool(((local>=box["low_base_m"]-1e-9)&(local<=box["high_base_m"]+1e-9)).all())
                    corner_count+=len(vv)
            controls.append({"v":v,"w":w,"duration_s":duration,"reference_poses":len(trace),"enclosed":contained})
    checks["all_reference_sampled_padded_volumes_enclosed"]=all(x["enclosed"] for x in controls)
    # Analytic collision vetoes exercise off-centre and braking-only space.
    collisions=[]
    points=[np.array([0,.26,.7]),np.array([-.381,0,.15])]
    points+=list(rng.uniform([-.45,-.34,.02],[.4,.34,1.1],size=(30,3)))
    for i,point in enumerate(points):
        v,w=(-.03,0) if i%2 else (0,.1)
        x=reference.assess([0,0,0],v,w,.2,always,support_valid=True,tracking_valid=True,occupied_points=point[None,:])
        y=fast.assess([0,0,0],v,w,.2,always,support_valid=True,tracking_valid=True,occupied_points=point[None,:])
        collisions.append({"point_m":point.tolist(),"reference_supported":x["geometry_supported"],"envelope_supported":y["geometry_supported"]})
    checks["no_occupied_veto_lost"]=all(not x["envelope_supported"] or x["reference_supported"] for x in collisions)
    # A combined twist remains byte-for-byte the original sampled path.
    x=reference.assess([0,0,0],.02,.08,.2,always,support_valid=True,tracking_valid=True)
    y=fast.assess([0,0,0],.02,.08,.2,always,support_valid=True,tracking_valid=True)
    checks["combined_twist_uses_unchanged_fallback"]=x==y
    checks["support_loss_denies_motion"]=not fast.assess([0,0,0],-.03,0,.2,always,support_valid=False,tracking_valid=True)["geometry_supported"]
    checks["tracking_loss_denies_motion"]=not fast.assess([0,0,0],0,-.1,.2,always,support_valid=True,tracking_valid=False)["geometry_supported"]
    poses=np.array(rep["wheel_imu_poses"]);peak=int(np.argmax(poses[:,0]));pose=poses[peak];now=rep["states"][peak]["time_s"]
    first=np.load(a.runtime_dir/f"rgbd_{rep['states'][0]['step']:05d}.npz")
    mem=SelectiveFreeVolumeMemory(cfg["anchor_id"],first["depth_K"],optical_to_base(rt["camera_opengl_to_base_row_matrices"]["depth"]))
    observations={c["step"]:c for c in rt["captures"]}
    for state,p0 in zip(rep["states"][:peak+1],poses):
        f=np.load(a.runtime_dir/f"rgbd_{state['step']:05d}.npz")
        mem.add(f["depth_optical_z_m"],p0,state["time_s"],observations[state["step"]]["depth_frame"][0],anchor_id=mem.anchor_id,tracking_valid=state["valid"])
    prior=FixedInitialClearance(mem.anchor_id,"measured_peak_explicit_static_start",1.,16.,(0,0),.5,(.02,1.15),.005,
        cfg["cropped_front_x_m"],cfg["front_crop_exempt_below_z_m"])
    cover=InitialDepthCover(mem,prior)
    def proof(vv,hh,t=now):return cover.prove(vv,t,horizon_s=hh,anchor_id=mem.anchor_id,static_scene=True,query_origin_xy=pose[:2])
    motions=[]
    for name,v,w in [("forward",.03,0),("reverse",-.03,0),("left",0,.1),("right",0,-.1)]:
        row={"name":name}
        for label,guard in [("reference",reference),("envelope",fast)]:
            start=time.perf_counter();result=guard.assess(pose,v,w,.2,proof,support_valid=True,tracking_valid=True)
            row[label]={"wall_s":time.perf_counter()-start,"result":result}
        motions.append(row);print("PRIMITIVE_RESULT "+json.dumps(row),flush=True)
    checks["all_four_measured_envelopes_supported"]=all(m["envelope"]["result"]["geometry_supported"] for m in motions)
    checks["measured_reference_decisions_preserved"]=all(m["envelope"]["result"]["geometry_supported"]==m["reference"]["result"]["geometry_supported"] for m in motions)
    checks["evidence_horizon_and_braking_preserved"]=all(all(m["envelope"]["result"][key]==m["reference"]["result"][key] for key in ["required_evidence_horizon_s","braking_distance_m","braking_angle_rad"]) for m in motions)
    for t,label in [(4.8,"depth_expired"),(16.1,"initial_prior_expired")]:
        result=fast.assess(pose,-.03,0,.2,lambda vv,hh:proof(vv,hh,t),support_valid=True,tracking_valid=True)
        checks[label+"_still_denies"]=not result["geometry_supported"]
    checks["nominal_envelopes_never_authorize_motors"]=all(not m["envelope"]["result"]["motion_authorized"] for m in motions)
    result={"created_utc":datetime.now(timezone.utc).isoformat(),"scope":"offline conservative primitive envelopes; measured room and analytic enclosure controls",
        "enclosure_controls":controls,"reference_corners_checked":corner_count,"collision_controls":collisions,"measured_motion_queries":motions,
        "checks":checks,"all_checks_passed":all(checks.values()),"native_motion_runs":0,"real_time_accepted":False,
        "limitations":["The envelope can conservatively reject additional space; it does not reduce physical or measurement margins.",
            "Current evidence still uses the explicit static startup prior and uncalibrated pose/depth budgets.",
            "The timing isolates sweep/volume queries and excludes VLM, sensors, estimator and motor loop."]}
    (a.output_dir/"primitive_envelope.json").write_text(json.dumps(result,indent=2)+"\n")
    for source in [Path(__file__),ROOT/"vlm_memory_lab/src/vlm_memory_lab/geometry/primitive_envelope.py",ROOT/"vlm_memory_lab/src/vlm_memory_lab/geometry/selective_volume.py",ROOT/"vlm_memory_lab/src/vlm_memory_lab/geometry/free_volume.py",ROOT/"vlm_memory_lab/src/vlm_memory_lab/geometry/swept_body.py"]:shutil.copy2(source,a.output_dir/source.name)
    print(json.dumps({"checks":checks},indent=2))
    return 0 if all(checks.values()) else 2


if __name__=="__main__":raise SystemExit(main())
