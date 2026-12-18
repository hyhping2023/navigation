"""Compare accelerated volume proofs against the prior frozen implementation."""
import argparse
from dataclasses import replace
from datetime import datetime,timezone
import importlib.util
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
from vlm_memory_lab.geometry.selective_volume import SelectiveFreeVolumeMemory,selective_convex_volume_proof
from vlm_memory_lab.geometry.swept_body import SweptBodyGuard
from vlm_memory_lab.geometry.v17_pixel_volume import convex_volume_pixel_proof,transform


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runtime-dir",type=Path,required=True);p.add_argument("--replay-dir",type=Path,required=True)
    p.add_argument("--config",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True)
    a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False)
    baseline_path=ROOT/"vlm_memory_lab/runs/initial_evidence_validation_20261114/source/src/vlm_memory_lab/geometry/free_volume.py"
    name="vlm_memory_lab.geometry.frozen_initial_depth_baseline"
    spec=importlib.util.spec_from_file_location(name,baseline_path);module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module;spec.loader.exec_module(module);Baseline=module.FreeVolumeMemory
    rt=json.loads((a.runtime_dir/"runtime.json").read_text());rep=json.loads((a.replay_dir/"clean_replay.json").read_text())
    cfg=json.loads(a.config.read_text());poses=np.array(rep["wheel_imu_poses"]);peak=int(np.argmax(poses[:,0]))
    observations={c["step"]:c for c in rt["captures"]}
    first=np.load(a.runtime_dir/f"rgbd_{rep['states'][0]['step']:05d}.npz")
    e=optical_to_base(rt["camera_opengl_to_base_row_matrices"]["depth"]);anchor=cfg["anchor_id"]
    prior=FixedInitialClearance(anchor,"benchmark_explicit_static_setup",1.,16.,(0,0),.5,(.02,1.15),.005,
        cfg["cropped_front_x_m"],cfg["front_crop_exempt_below_z_m"])
    def memory(cls):return cls(anchor,first["depth_K"],e)
    old,new=memory(Baseline),memory(SelectiveFreeVolumeMemory)
    body=SweptBodyGuard(rt["collision_bounds_from_current_usd"])
    comparisons=[];timings=[];checks={}
    peak_old=peak_new=None
    for i,(state,pose) in enumerate(zip(rep["states"],poses)):
        f=np.load(a.runtime_dir/f"rgbd_{state['step']:05d}.npz");frame=observations[state["step"]]["depth_frame"][0]
        for m in [old,new]:m.add(f["depth_optical_z_m"],pose,state["time_s"],frame,anchor_id=anchor,tracking_valid=state["valid"])
        if i in {0,5,10,peak,20,35,len(poses)-1}:
            covers=[InitialDepthCover(m,prior) for m in [old,new]]
            for name,low,high in body.boxes:
                v=transform(box_vertices(low-[.04,.04,0],high+[.04,.04,0]),local_from_base(pose))
                outputs=[]
                for cover in covers:
                    t=time.perf_counter();out=cover.prove(v,state["time_s"],horizon_s=.5,anchor_id=anchor,static_scene=True,query_origin_xy=pose[:2])
                    outputs.append((out,time.perf_counter()-t))
                comparisons.append({"index":i,"body":name,"identical":outputs[0][0]==outputs[1][0],
                    "baseline_supported":outputs[0][0]["geometry_supported"],"fast_supported":outputs[1][0]["geometry_supported"]})
                if i==peak and "BaseCollider" in name:
                    timings.append({"baseline_s":outputs[0][1],"fast_s":outputs[1][1],"identical":outputs[0][0]==outputs[1][0]})
        if i==peak:
            peak_old=memory(Baseline);peak_new=memory(SelectiveFreeVolumeMemory)
            for m,original in [(peak_old,old),(peak_new,new)]:
                m.frames=original.frames.copy();m.last_frame_id=original.last_frame_id;m.last_time_s=original.last_time_s
    checks["all_sampled_body_proofs_identical_to_frozen_baseline"]=all(x["identical"] for x in comparisons)
    checks["no_false_free_body_decisions"]=all(not x["fast_supported"] or x["baseline_supported"] for x in comparisons)
    # Actual sensor volumes throughout the local workspace, fixed seed and a
    # dense set of tiny boxes near the known self-occlusion boundary.
    rng=np.random.default_rng(20261114)
    centers=rng.uniform([.27,-.35,.05],[.8,.35,1.0],size=(96,3))
    cases=[]
    for center in centers:
        half=rng.uniform(.001,.025,size=3);cases.append(box_vertices(center-half,center+half))
    for x in np.linspace(.29,.36,15):
        for y in [-.266,-.217,.217,.266]:cases.append(box_vertices([x-.001,y-.002,.06],[x+.001,y+.002,.24]))
    direct=[];now=rep["states"][peak]["time_s"];pose=poses[peak]
    for i,v in enumerate(cases):
        x=peak_old.prove(v,now,horizon_s=.5,anchor_id=anchor,static_scene=True,query_origin_xy=pose[:2])
        y=peak_new.prove(v,now,horizon_s=.5,anchor_id=anchor,static_scene=True,query_origin_xy=pose[:2])
        direct.append({"index":i,"identical":x==y,"baseline_supported":x["geometry_supported"],"fast_supported":y["geometry_supported"]})
    checks["seeded_actual_depth_volumes_identical"]=all(x["identical"] for x in direct)
    checks["no_false_free_direct_decisions"]=all(not x["fast_supported"] or x["baseline_supported"] for x in direct)
    # Analytic contact, holes, invalid returns, image/pixel boundaries and a
    # nonorthogonal prism exercise the selective clipper separately.
    k=np.array([[30.,0,40],[0,30.,40],[0,0,1.]])
    camera={"K":k,"pixel_center_offset":.5,"depth_min_m":.25,"depth_max_m":2.88}
    settings={"integration_max_depth_m":2.88,"depth_error_constant_m":.005,"depth_error_quadratic_m":.001}
    optical=box_vertices([-.1,-.1,1.],[.1,.1,1.2]);pixels=[]
    for plane in [2.5,1.2,1.2065,.1,4.,np.nan]:
        for hole in [None,(40,40),(39,39),(2,2)]:
            z=np.full((80,80),plane,dtype=np.float32)
            if hole is not None:z[hole]=np.nan
            for shift in [0.,1/60,1e-10,-1e-10]:
                v=optical+[shift,0,0]
                x=convex_volume_pixel_proof(v,np.eye(4),z,camera,settings,True)
                y=selective_convex_volume_proof(v,np.eye(4),z,camera,settings,True)
                pixels.append({"plane":float(plane) if np.isfinite(plane) else None,"hole":hole,"shift":shift,"baseline":x,"fast":y})
    skew=optical.copy();skew[4:,0]+=.01
    z=np.full((80,80),2.5,np.float32)
    checks["nonorthogonal_prism_uses_original_predicate"]=selective_convex_volume_proof(skew,np.eye(4),z,camera,settings,True)==convex_volume_pixel_proof(skew,np.eye(4),z,camera,settings,True)
    checks["analytic_pixel_boundary_cases_identical"]=all(x["baseline"]==x["fast"] for x in pixels)
    # No positive result cache is kept: source eviction, replacement, epoch and
    # expiry must affect the next identical query immediately.
    invalidation={}
    oldp=InitialDepthCover(peak_old,prior);newp=InitialDepthCover(peak_new,prior)
    _,lo,hi=body.boxes[0];v=transform(box_vertices(lo-[.04,.04,0],hi+[.04,.04,0]),local_from_base(pose))
    def query(c,t=now,a_id=anchor,h=.5):return c.prove(v,t,horizon_s=h,anchor_id=a_id,static_scene=True,query_origin_xy=pose[:2])
    for key,t,aid in [("wrong_epoch",now,"different"),("expired_depth",4.8,anchor),("expired_prior",16.1,anchor)]:
        x,y=query(oldp,t,aid),query(newp,t,aid)
        invalidation[key]={"identical":x==y,"rejected":not y["geometry_supported"]}
    full0,full1=peak_old.frames.copy(),peak_new.frames.copy()
    for m in [peak_old,peak_new]:m.frames=m.frames[-1:]
    x,y=query(oldp),query(newp);invalidation["historical_witness_evicted"]={"identical":x==y,"rejected":not y["geometry_supported"]}
    for m,frames in [(peak_old,full0),(peak_new,full1)]:m.frames=frames
    oldp.prior_revoked=newp.prior_revoked=True
    x,y=query(oldp),query(newp);invalidation["prior_revoked"]={"identical":x==y,"rejected":not y["geometry_supported"]}
    oldp.prior_revoked=newp.prior_revoked=False
    for m in [peak_old,peak_new]:m.invalidate()
    x,y=query(oldp),query(newp);invalidation["tracking_invalid"]={"identical":x==y,"rejected":not y["geometry_supported"]}
    checks["all_invalidation_cases_match_and_reject"]=all(x["identical"] and x["rejected"] for x in invalidation.values())
    # Restore new memory instances for interleaved timing, with no profiler.
    for m,frames in [(peak_old,full0),(peak_new,full1)]:m.frames=frames;m.tracking_valid=True
    oldp,newp=InitialDepthCover(peak_old,prior),InitialDepthCover(peak_new,prior)
    for _ in range(5):
        row={};outputs=[]
        for key,c in [("baseline_s",oldp),("fast_s",newp)]:
            start=time.perf_counter();out=query(c);row[key]=time.perf_counter()-start;outputs.append(out)
        row["identical"]=outputs[0]==outputs[1];timings.append(row)
    checks["timed_queries_remain_identical"]=all(x["identical"] for x in timings)
    median_old=float(np.median([x["baseline_s"] for x in timings]));median_new=float(np.median([x["fast_s"] for x in timings]))
    # Speed is reported, not used to lower any geometric or timing safety gate.
    result={"created_utc":datetime.now(timezone.utc).isoformat(),"scope":"offline selective pixel clipping and frame culling against exact frozen baseline",
        "baseline_source":str(baseline_path),"body_comparisons":comparisons,"direct_comparisons":direct,"analytic_comparisons":pixels,
        "invalidation":invalidation,"timings":timings,"median_baseline_s":median_old,"median_fast_s":median_new,"median_speedup":median_old/median_new,
        "checks":checks,"all_checks_passed":all(checks.values()),"motor_authority":False,"real_time_accepted":False,
        "limitations":["Same recorded room and centimetre trajectory; repeated query timing is not an end-to-end or independent-scenario benchmark.",
            "There is no cached positive geometry; source chronology and unknown/occupied conditions retain the original rules.",
            "Nominal accelerated coverage does not validate pose budgets or authorize motors."]}
    (a.output_dir/"selective_volume.json").write_text(json.dumps(result,indent=2)+"\n")
    for source in [Path(__file__),baseline_path,ROOT/"vlm_memory_lab/src/vlm_memory_lab/geometry/selective_volume.py",ROOT/"vlm_memory_lab/src/vlm_memory_lab/geometry/initial_cover.py"]:
        target=a.output_dir/("frozen_baseline_free_volume.py" if source==baseline_path else source.name);shutil.copy2(source,target)
    shutil.copy2(ROOT/"vlm_memory_lab/src/vlm_memory_lab/geometry/free_volume.py",a.output_dir/"current_free_volume.py")
    print(json.dumps({"checks":checks,"baseline_s":median_old,"fast_s":median_new,"speedup":median_old/median_new},indent=2))
    return 0 if all(checks.values()) else 2


if __name__=="__main__":raise SystemExit(main())
