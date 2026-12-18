"""Replay measured motion/depth with explicitly separated startup hypotheses."""
import argparse
from dataclasses import replace
from datetime import datetime,timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"vlm_memory_lab/src"))
from vlm_memory_lab.estimation.depth_motion import optical_to_base
from vlm_memory_lab.geometry.free_volume import FreeVolumeMemory,box_vertices,local_from_base
from vlm_memory_lab.geometry.initial_cover import FixedInitialClearance,InitialDepthCover
from vlm_memory_lab.geometry.swept_body import SweptBodyGuard
from vlm_memory_lab.geometry.v17_pixel_volume import transform
from check_nearfield_memory import surface_points


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runtime-dir",type=Path,required=True)
    p.add_argument("--depth-replay-dir",type=Path,required=True)
    p.add_argument("--config",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    a=p.parse_args()
    if a.output_dir.exists():raise RuntimeError("Every attempt needs a new directory")
    a.output_dir.mkdir(parents=True)
    checks={};results=[]
    runtime=json.loads((a.runtime_dir/"runtime.json").read_text())
    replay=json.loads((a.depth_replay_dir/"clean_replay.json").read_text())
    cfg=json.loads(a.config.read_text())
    cert=runtime["fixed_setup_certificate_eval_only"]
    if (runtime["status"]!="passed" or not runtime["checks"]["every_capture_is_new"] or cert["hits"] or
        cert["radius_m"]!=.5 or cert["z_range_m"]!=[.02,1.15] or not cert["support_verified"]):raise ValueError("unverified_setup_or_capture")
    certificate_sha=hashlib.sha256(json.dumps(cert,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    poses=np.asarray(replay["wheel_imu_poses"])
    observed={c["step"]:c for c in runtime["captures"]}
    first=replay["states"][0];anchor=cfg["anchor_id"]
    first_frame=np.load(a.runtime_dir/f"rgbd_{first['step']:05d}.npz")
    e=optical_to_base(runtime["camera_opengl_to_base_row_matrices"]["depth"])
    def memory():return FreeVolumeMemory(anchor,first_frame["depth_K"],e)
    depth=memory();empty=memory()
    prior=FixedInitialClearance(anchor,certificate_sha,first["time_s"],first["time_s"]+cfg["lifetime_s"],
        tuple(cfg["fixed_center_local_xy_m"]),cfg["radius_m"],tuple(cfg["z_range_m"]),cfg["source_position_budget_m"])
    cropped=replace(prior,front_limit_x_m=cfg["cropped_front_x_m"],
                    front_crop_exempt_below_z_m=cfg.get("front_crop_exempt_below_z_m"))
    kwargs={"minimum_xy_m":cfg["partition_minimum_xy_m"],"maximum_depth":cfg["partition_maximum_depth"],
            "maximum_nodes":cfg["partition_maximum_nodes"]}
    composite=InitialDepthCover(depth,cropped,**kwargs)
    prior_only=InitialDepthCover(empty,cropped,**kwargs)
    without_prior=InitialDepthCover(depth,None,**kwargs)
    full_prior=InitialDepthCover(empty,prior,**kwargs)
    body=SweptBodyGuard(runtime["collision_bounds_from_current_usd"])
    chosen={0,5,10,20,35,len(poses)-1}
    peak=int(np.argmax(poses[:,0]));chosen.add(peak)
    input_records=[];peak_proofs=None;peak_state=None;peak_pose=None;peak_depth_frames=None
    def body_proofs(cover,pose,now,horizon=.5):
        proofs=[]
        for name,low,high in body.boxes:
            v=transform(box_vertices(low-[.04,.04,0],high+[.04,.04,0]),local_from_base(pose))
            proof=cover.prove(v,now,horizon_s=horizon,anchor_id=anchor,static_scene=True,
                query_origin_xy=pose[:2],query_position_budget_m=cfg["query_position_budget_m"],query_yaw_budget_rad=cfg["query_yaw_budget_rad"])
            proofs.append({"body":name,"vertices_m":v.tolist(),"proof":proof})
        return proofs
    for i,(state,pose) in enumerate(zip(replay["states"],poses)):
        c=observed[state["step"]]
        data=np.load(a.runtime_dir/f"rgbd_{state['step']:05d}.npz")
        depth.add(data["depth_optical_z_m"],pose,state["time_s"],c["depth_frame"][0],anchor_id=anchor,tracking_valid=state["valid"])
        composite.record_pose(pose,state["time_s"],c["depth_frame"][0])
        points=surface_points(data["depth_optical_z_m"],data["depth_K"],e,runtime["collision_bounds_from_current_usd"])
        points=transform(points,local_from_base(pose))
        composite.veto_initial_prior(points,state["time_s"],c["depth_frame"][0])
        input_records.append({"depth_file":str(a.runtime_dir/f"rgbd_{state['step']:05d}.npz"),
            "time_s":state["time_s"],"frame_id":c["depth_frame"][0],"local_pose":pose.tolist(),"tracking_valid":state["valid"]})
        if i in chosen:
            mixed=body_proofs(composite,pose,state["time_s"])
            alone=body_proofs(prior_only,pose,state["time_s"])
            none=body_proofs(without_prior,pose,state["time_s"])
            item={"index":i,"time_s":state["time_s"],"pose":pose.tolist(),
                "composite_supported":all(p["proof"]["geometry_supported"] for p in mixed),
                "prior_only_supported":all(p["proof"]["geometry_supported"] for p in alone),
                "no_prior_supported":all(p["proof"]["geometry_supported"] for p in none),
                "prior_leaves":sum(p["proof"]["prior_leaves"] for p in mixed),
                "depth_leaves":sum(p["proof"]["depth_leaves"] for p in mixed),"body_proofs":mixed}
            results.append(item)
            print("COVER_REPLAY "+json.dumps({k:v for k,v in item.items() if k!="body_proofs"}),flush=True)
        if i==peak:
            peak_proofs=mixed;peak_state=state;peak_pose=pose.copy();peak_depth_frames=depth.frames.copy()
    checks["fixed_setup_condition_explicit"]=cfg["source_kind"]=="privileged_fixed_setup_prior" and cfg["static_scene_required"] and not cfg["prior_is_written_to_depth_map"]
    checks["real_inputs_have_no_world_pose_or_commands"]=all(not any(t in key for t in ["world","eval_only","request","command"]) for row in input_records for key in row)
    checks["no_prior_denies_complete_body"]=all(not x["no_prior_supported"] for x in results)
    checks["initial_cropped_prior_can_support_initial_body"]=results[0]["prior_only_supported"]
    peak_result=next(r for r in results if r["index"]==peak)
    checks["cropped_prior_alone_loses_front_coverage"]=not peak_result["prior_only_supported"]
    checks["measured_depth_completes_front_handoff"]=peak_result["composite_supported"] and peak_result["depth_leaves"]>0 and peak_result["prior_leaves"]>0
    checks["all_sampled_actual_poses_completely_covered"]=all(x["composite_supported"] for x in results)
    checks["no_real_returns_contradict_initial_prior"]=not composite.prior_revoked
    # Use the actual peak-time archive, not observations acquired afterwards.
    archived=memory();archived.frames=peak_depth_frames.copy()
    archived.last_frame_id=archived.frames[-1].frame_id;archived.last_time_s=archived.frames[-1].observed_s
    peak_cover=InitialDepthCover(archived,cropped,**kwargs)
    horizon=.5
    def sweep(cover,v,w=0.,pose=peak_pose):
        return body.assess(pose,v,w,.2,
            lambda vv,hh:cover.prove(vv,peak_state["time_s"],horizon_s=hh,anchor_id=anchor,static_scene=True,query_origin_xy=pose[:2]),
            support_valid=True,tracking_valid=True)
    sweeps={name:sweep(peak_cover,v,w) for name,v,w in [("forward",.03,0),("reverse",-.03,0),("left",0,.1),("right",0,-.1)]}
    checks["actual_peak_forward_and_prefix_brakes_supported"]=sweeps["forward"]["geometry_supported"]
    checks["actual_peak_reverse_and_prefix_brakes_supported"]=sweeps["reverse"]["geometry_supported"]
    checks["actual_peak_both_turn_sweeps_supported"]=sweeps["left"]["geometry_supported"] and sweeps["right"]["geometry_supported"]
    checks["nominal_handoff_does_not_grant_motor_authority"]=all(not s["motion_authorized"] for s in sweeps.values())
    # Every accepted partition must cover the full AABB volume, and each leaf
    # retains its original witness through the complete evidence horizon.
    volume_ok=True;causal=True
    for x in results:
        for p in x["body_proofs"]:
            proof=p["proof"]
            if not proof["geometry_supported"]:continue
            v=np.asarray(p["vertices_m"])
            total=sum(float(np.prod(np.array(leaf["high_m"])-leaf["low_m"])) for leaf in proof["leaves"])
            volume_ok &= math.isclose(total,float(np.prod(np.ptp(v,axis=0))),rel_tol=1e-8,abs_tol=1e-12)
            causal &= all(leaf["observed_s"]<=x["time_s"] and leaf["valid_until_s"]>=x["time_s"]+.5 for leaf in proof["leaves"])
    checks["closed_partition_volume_has_no_missing_fraction"]=volume_ok
    checks["every_leaf_keeps_causal_source_and_deadline"]=causal
    # Labelled offline fault injections alter only evidence availability.
    expired=InitialDepthCover(archived,replace(cropped,valid_until_s=peak_state["time_s"]-.01),**kwargs)
    checks["expired_initial_prior_not_replaced_by_trajectory"]=not all(p["proof"]["geometry_supported"] for p in body_proofs(expired,peak_pose,peak_state["time_s"]))
    deadline=InitialDepthCover(archived,replace(cropped,valid_until_s=peak_state["time_s"]+.2),**kwargs)
    checks["initial_prior_covers_entire_stop_horizon"]=not all(p["proof"]["geometry_supported"] for p in body_proofs(deadline,peak_pose,peak_state["time_s"],horizon))
    moved=InitialDepthCover(memory(),cropped,**kwargs)
    before_center=moved.prior.center_xy;before_deadline=moved.prior.valid_until_s
    moved.record_pose([.8,0,.2],peak_state["time_s"],1)
    checks["entry_path_cannot_move_or_renew_initial_prior"]=moved.prior.center_xy==before_center and moved.prior.valid_until_s==before_deadline and len(moved.depth.frames)==0
    checks["path_alone_does_not_prove_new_space"]=not all(p["proof"]["geometry_supported"] for p in body_proofs(moved,np.array([.8,0,0]),peak_state["time_s"]))
    contradicted=InitialDepthCover(archived,cropped,**kwargs)
    contradicted.veto_initial_prior(np.array([[.3,.3,.4]]),peak_state["time_s"],100)
    contradicted.record_pose([0,0,0],peak_state["time_s"]+.1,101)
    checks["contradicting_surface_revokes_prior_without_auto_recovery"]=contradicted.prior_revoked and not all(p["proof"]["geometry_supported"] for p in body_proofs(contradicted,peak_pose,peak_state["time_s"]))
    v=np.asarray(peak_proofs[0]["vertices_m"])
    checks["wrong_anchor_cannot_reuse_initial_or_depth"]=not peak_cover.prove(v,peak_state["time_s"],horizon_s=.5,
        anchor_id="wrong_epoch",static_scene=True,query_origin_xy=peak_pose[:2])["geometry_supported"]
    checks["dynamic_condition_cannot_use_static_prior"]=not peak_cover.prove(v,peak_state["time_s"],horizon_s=.5,
        anchor_id=anchor,static_scene=False,query_origin_xy=peak_pose[:2])["geometry_supported"]
    archived.invalidate()
    checks["tracking_loss_revokes_both_evidence_channels"]=not peak_cover.prove(v,peak_state["time_s"],horizon_s=.5,
        anchor_id=anchor,static_scene=True,query_origin_xy=peak_pose[:2])["geometry_supported"]
    # The full disk is a separate, unmasked startup control. It supplies no
    # measured handoff claim, and is never written into the depth archive.
    checks["uncropped_prior_control_supports_initial_body"]=all(p["proof"]["geometry_supported"] for p in body_proofs(full_prior,poses[0],first["time_s"]))
    checks["initial_prior_does_not_populate_depth_map"]=len(empty.frames)==0 and empty.tracking_valid
    result={"created_utc":datetime.now(timezone.utc).isoformat(),"scope":"offline evidence availability ablation over measured centimetre primitives; no new native motion",
        "runtime_dir":str(a.runtime_dir),"depth_replay_dir":str(a.depth_replay_dir),"config":str(a.config),
        "fixed_setup_certificate_sha256":certificate_sha,"privileged_initial_prior_exposed_explicitly":True,
        "mask_is_artificial_availability_ablation":True,"current_pose_source":"encoders_and_raw_gyro_with_depth_interval_corroboration",
        "peak_index":peak,"snapshots":results,"peak_sweeps":sweeps,"checks":checks,"all_checks_passed":all(checks.values()),
        "limitations":["The startup prior is an explicit privileged static-scene condition, not front-camera inference.",
            "The front crop deliberately withholds known space to isolate depth handoff; it does not remove the actual rear blind zone.",
            "The measured trajectory spans centimetres and a small turn; no approach/arrival/retreat task was completed.",
            "Pose/depth/prior budgets and static lifetime remain experimental and grant no general motor authority.",
            "Ground support is isolated as true for geometry queries; no measured support estimator or dynamic rear safety is accepted."]}
    (a.output_dir/"initial_cover.json").write_text(json.dumps(result,indent=2)+"\n")
    (a.output_dir/"sensor_inputs.json").write_text(json.dumps(input_records,indent=2)+"\n")
    sources=[Path(__file__),a.config,ROOT/"vlm_memory_lab/src/vlm_memory_lab/geometry/initial_cover.py",ROOT/"vlm_memory_lab/src/vlm_memory_lab/geometry/free_volume.py",ROOT/"vlm_memory_lab/src/vlm_memory_lab/geometry/swept_body.py"]
    for source in sources:shutil.copy2(source,a.output_dir/source.name)
    print(json.dumps({"checks":checks,"peak_sweeps":sweeps},indent=2))
    return 0 if all(checks.values()) else 2


if __name__=="__main__":raise SystemExit(main())
