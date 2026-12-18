"""Ablate actual peak-frame history without replacing observations with GT."""
import argparse
from datetime import datetime,timezone
import json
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


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runtime-dir",type=Path,required=True);p.add_argument("--replay-dir",type=Path,required=True)
    p.add_argument("--cover-dir",type=Path,required=True);p.add_argument("--config",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False)
    rt=json.loads((a.runtime_dir/"runtime.json").read_text());rep=json.loads((a.replay_dir/"clean_replay.json").read_text())
    accepted=json.loads((a.cover_dir/"initial_cover.json").read_text());cfg=json.loads(a.config.read_text())
    if not accepted["all_checks_passed"]:raise ValueError("Original peak proof did not pass")
    index=accepted["peak_index"];state=rep["states"][index];pose=np.asarray(rep["wheel_imu_poses"][index]);now=state["time_s"]
    observations={c["step"]:c for c in rt["captures"]};frame=np.load(a.runtime_dir/f"rgbd_{state['step']:05d}.npz")
    anchor=cfg["anchor_id"];e=optical_to_base(rt["camera_opengl_to_base_row_matrices"]["depth"])
    def empty():return FreeVolumeMemory(anchor,frame["depth_K"],e)
    full=empty()
    for s,p in zip(rep["states"][:index+1],rep["wheel_imu_poses"]):
        f=np.load(a.runtime_dir/f"rgbd_{s['step']:05d}.npz")
        full.add(f["depth_optical_z_m"],p,s["time_s"],observations[s["step"]]["depth_frame"][0],anchor_id=anchor,tracking_valid=s["valid"])
    latest=empty();latest.frames=full.frames[-1:];latest.last_frame_id=full.last_frame_id;latest.last_time_s=full.last_time_s
    prior=FixedInitialClearance(anchor,accepted["fixed_setup_certificate_sha256"],1.,16.,(0.,0.),.5,(.02,1.15),.005,
        cfg["cropped_front_x_m"],cfg["front_crop_exempt_below_z_m"])
    body=SweptBodyGuard(rt["collision_bounds_from_current_usd"])
    def evaluate(memory,query_time=now):
        cover=InitialDepthCover(memory,prior)
        proofs=[]
        for name,low,high in body.boxes:
            v=transform(box_vertices(low-[.04,.04,0],high+[.04,.04,0]),local_from_base(pose))
            proofs.append({"body":name,**cover.prove(v,query_time,horizon_s=.5,anchor_id=anchor,static_scene=True,query_origin_xy=pose[:2])})
        return {"geometry_supported":all(p["geometry_supported"] for p in proofs),"body_proofs":proofs}
    baseline=evaluate(full);only_current=evaluate(latest)
    missing=empty();missing.frames=full.frames.copy();missing.last_frame_id=full.last_frame_id;missing.last_time_s=full.last_time_s
    missing.add(np.full_like(frame["depth_optical_z_m"],np.nan),pose,now+.1,full.last_frame_id+1,anchor_id=anchor,tracking_valid=True)
    no_new_returns=evaluate(missing,now+.1)
    # Explicit offline age fault, not a new 4.8 s physical capture.
    old_time=4.8
    expired=evaluate(full,old_time)
    leaf_sources=[p for b in baseline["body_proofs"] for p in b["leaves"] if p["kind"]=="measured_depth"]
    missing_sources=[p for b in no_new_returns["body_proofs"] for p in b["leaves"] if p["kind"]=="measured_depth"]
    checks={"full_real_history_completes_peak_body":baseline["geometry_supported"],
        "latest_real_frame_alone_does_not_complete_body":not only_current["geometry_supported"],
        "positive_depth_witnesses_are_older_than_current_frame":len(leaf_sources)>0 and all(p["source_frame_id"]<full.last_frame_id for p in leaf_sources),
        "current_invalid_depth_does_not_erase_recent_witnesses":no_new_returns["geometry_supported"],
        "invalid_frame_does_not_refresh_old_depth_sources":len(missing_sources)>0 and all(p["source_frame_id"]<=full.last_frame_id and p["observed_s"]<=now for p in missing_sources),
        "depth_age_expires_despite_valid_startup_prior":not expired["geometry_supported"] and old_time+.5<prior.valid_until_s,
        "all_history_queries_deny_motor_authority":all(not p["motion_authorized"] for x in [baseline,only_current,no_new_returns,expired] for p in x["body_proofs"])}
    result={"created_utc":datetime.now(timezone.utc).isoformat(),"scope":"offline history ablation and labelled missing/age faults over the same actual peak pose",
        "peak_time_s":now,"peak_current_frame_id":full.last_frame_id,"startup_valid_until_s":prior.valid_until_s,
        "conditions":{"all_real_history":baseline,"latest_real_frame_only":only_current,"injected_missing_current_depth":no_new_returns,"injected_age_4p8s":expired},
        "measured_witnesses":sorted({(p["source_frame_id"],p["observed_s"],p["valid_until_s"]) for p in leaf_sources}),
        "faults_are_offline_injections":True,"checks":checks,"all_checks_passed":all(checks.values())}
    (a.output_dir/"history_ablation.json").write_text(json.dumps(result,indent=2)+"\n")
    shutil.copy2(Path(__file__),a.output_dir/Path(__file__).name)
    print(json.dumps({"checks":checks,"measured_witnesses":result["measured_witnesses"]},indent=2))
    return 0 if all(checks.values()) else 2


if __name__=="__main__":raise SystemExit(main())
