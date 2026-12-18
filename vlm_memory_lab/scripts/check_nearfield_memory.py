"""Replay real classroom depth and sensor poses into fixed-frame surface memory."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"vlm_memory_lab/src"))
from vlm_memory_lab.estimation.depth_motion import matrix, optical_to_base
from vlm_memory_lab.memory.nearfield import NearfieldMemory


def surface_points(depth,k,e,collision_boxes):
    v,u=np.mgrid[0:depth.shape[0]:4,0:depth.shape[1]:4]
    z=depth[v,u]
    mask=np.isfinite(z)&(z>=.25)&(z<=2.88)
    p=np.stack(((u+.5-k[0,2])*z/k[0,0],(v+.5-k[1,2])*z/k[1,1],z),axis=-1)[mask]
    p=p@e[:3,:3].T+e[:3,3]
    keep=(p[:,2]>.02)&(p[:,2]<=1.15)
    for box in collision_boxes:
        lo,hi=np.array(box["bounds_base_m"])
        keep &= ~((p>=lo)&(p<=hi)).all(axis=1)
    return p[keep]


def outside_view(points_local,pose,e,k,shape):
    local=np.column_stack([points_local[:,:2],np.ones(len(points_local))])
    base_xy=local@np.linalg.inv(matrix(pose)).T
    base=np.column_stack([base_xy[:,:2],points_local[:,2]])
    optical=(base-e[:3,3])@e[:3,:3]
    u=k[0,0]*optical[:,0]/optical[:,2]+k[0,2]
    v=k[1,1]*optical[:,1]/optical[:,2]+k[1,2]
    # A full pixel margin avoids labeling a quantization-boundary point as a blind-zone example.
    return (optical[:,2]<=0)|(u < -1)|(u>=shape[1]+1)|(v < -1)|(v>=shape[0]+1)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runtime-dir",type=Path,required=True)
    p.add_argument("--depth-replay-dir",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    a=p.parse_args()
    if a.output_dir.exists():raise RuntimeError("Use a new output directory")
    a.output_dir.mkdir(parents=True)
    runtime=json.loads((a.runtime_dir/"runtime.json").read_text())
    replay=json.loads((a.depth_replay_dir/"clean_replay.json").read_text())
    if runtime["status"]!="passed":raise ValueError("runtime_not_validated")
    memory=NearfieldMemory("classroom_surface_probe","capture_120")
    e=optical_to_base(runtime["camera_opengl_to_base_row_matrices"]["depth"])
    observations={c["step"]:c for c in runtime["captures"]}
    # Depth qualifies the interval. The accurate wheel/IMU pose remains primary:
    # the current experimental depth blend has not shown a translation benefit.
    poses=np.asarray(replay["wheel_imu_poses"])
    peak=int(np.argmax(poses[:,2]))
    first_keys=None
    snapshots=[]
    blind_examples=[]
    for index,(state,pose) in enumerate(zip(replay["states"],poses)):
        obs=observations[state["step"]]
        frame=np.load(a.runtime_dir/f"rgbd_{state['step']:05d}.npz")
        points=surface_points(frame["depth_optical_z_m"],frame["depth_K"],e,runtime["collision_bounds_from_current_usd"])
        memory.integrate(points,pose,state["time_s"],index,obs["depth_frame"][0],
            anchor_id="capture_120",tracking_valid=state["valid"])
        if index==0:first_keys=list(memory.cells)
        if index in [0,peak,len(poses)-1]:
            items=[{"key":list(key),**memory.query(key,state["time_s"])} for key in memory.cells]
            snapshots.append({"index":index,"step":state["step"],"time_s":state["time_s"],
                "pose":pose.tolist(),"states":dict(Counter(x["state"] for x in items)),"cell_count":len(memory.cells)})
            (a.output_dir/f"memory_{index:03d}.json").write_text(json.dumps(items,separators=(",",":"))+"\n")
        if index==peak:
            keys=[k for k in first_keys if k in memory.cells]
            points_local=np.array([memory.cells[k].point_local_m for k in keys])
            outside=outside_view(points_local,pose,e,frame["depth_K"],frame["depth_optical_z_m"].shape)
            for key,not_visible in zip(keys,outside):
                item=memory.query(key,state["time_s"])
                if not_visible and item["state"]=="historical_not_currently_confirmed":
                    blind_examples.append({"key":list(key),**item})
            if blind_examples:
                memory.retain_event("surface_left_native_depth_fov",observations[replay["states"][0]["step"]]["depth_frame"][0],obs["depth_frame"][0])
            before={k:tuple(v.point_local_m) for k,v in memory.cells.items()}
            _=memory.relative_points(pose)
            view_does_not_mutate=before=={k:tuple(v.point_local_m) for k,v in memory.cells.items()}
    key=next(iter(memory.cells))
    now=memory.last_time_s
    saved_count=len(memory.cells)
    saved_time=memory.cells[key].last_seen_s
    try:
        memory.integrate(points,poses[-1],now+.1,len(poses),memory.last_frame_id,
            anchor_id=memory.anchor_id,tracking_valid=True)
        duplicate_rejected=False
    except ValueError:duplicate_rejected=True
    no_refresh=memory.cells[key].last_seen_s==saved_time
    expired=memory.query(key,now+10.)
    unknown=memory.query((999999,999999,999999),now)
    memory.mark_arrived("lifecycle_test_only_no_physical_arrival")
    arrival_keeps_payload=len(memory.cells)==saved_count
    try:
        memory.integrate(points,poses[-1],now+.1,len(poses),memory.last_frame_id+1,
            anchor_id="different_localization_epoch",tracking_valid=True)
        epoch_rejected=False
    except ValueError:epoch_rejected=True
    invalid_frame_state=memory.query(key,now)
    retained_after_epoch=len(memory.cells)==saved_count
    before_release=len(memory.cells)
    trajectory=memory.trajectory.copy();events=memory.events.copy()
    memory.release_after_exit()
    # Lifecycle completion here is an injected unit event, not an actual retreat result.
    checks={"real_surface_samples_retained":saved_count>100,
        "observed_out_of_fov_surface_retained":len(blind_examples)>0,
        "fixed_frame_query_does_not_warp_map":view_does_not_mutate,
        "duplicate_frame_rejected":duplicate_rejected,"duplicate_does_not_refresh_age":no_refresh,
        "expired_evidence_is_unknown_not_free":expired["state"]=="unknown" and expired["last_known_occupancy"]=="occupied",
        "unobserved_space_is_unknown":unknown["state"]=="unknown",
        "arrival_keeps_memory":arrival_keeps_payload,"wrong_localization_epoch_rejected":epoch_rejected,
        "invalid_tracking_keeps_evidence_without_authority":retained_after_epoch and invalid_frame_state["state"]=="unknown" and not invalid_frame_state["motion_authorized"],
        "release_requires_explicit_exit_event":before_release>0 and memory.released and len(memory.cells)==0,
        "actual_motion_trajectory_used":len(trajectory)==len(poses) and max(math.hypot(*t["local_pose"][:2]) for t in trajectory)<.03}
    result={"created_utc":datetime.now(timezone.utc).isoformat(),"scope":"offline surface-memory replay; no physical retreat or motion authorization",
        "runtime_dir":str(a.runtime_dir),"depth_replay_dir":str(a.depth_replay_dir),"pose_source":"wheel_encoders_and_raw_gyro_with_depth_interval_corroboration",
        "camera_extrinsics_source":"local robot calibration only","world_pose_used":False,"requested_motion_used":False,
        "snapshots":snapshots,"blind_example_count":len(blind_examples),"blind_examples":blind_examples[:20],
        "expired_example":expired,"unknown_example":unknown,"invalid_tracking_example":invalid_frame_state,
        "events":events,"lifecycle_events_injected":True,"checks":checks,"all_checks_passed":all(checks.values()),
        "limitations":["Occupied surface samples only; no free-volume carving or swept-footprint safety certificate.",
            "Position budgets are provisional and uncalibrated; all queries deny motion authorization.",
            "Arrival and exit are explicit lifecycle test events, not successful robot arrival/retreat.",
            "Current actual view loss is from a small turn in a static room; dynamic obstacle safety is untested."]}
    (a.output_dir/"memory.json").write_text(json.dumps(result,indent=2)+"\n")
    (a.output_dir/"entry_trajectory.json").write_text(json.dumps(trajectory,indent=2)+"\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,len(snapshots),figsize=(13,4),layout="constrained")
    for ax,snap in zip(axes,snapshots):
        cells=json.loads((a.output_dir/f"memory_{snap['index']:03d}.json").read_text())
        for kind,color in [("current","tab:blue"),("historical_not_currently_confirmed","tab:orange"),("unknown","grey")]:
            xy=np.array([c["point_local_m"][:2] for c in cells if c["state"]==kind])
            if len(xy):ax.scatter(xy[:,0],xy[:,1],s=2,c=color,label=kind)
        t=np.array([x["local_pose"][:2] for x in trajectory[:snap["index"]+1]])
        ax.plot(t[:,0],t[:,1],c="black",label="measured entry trajectory")
        ax.set(title=f"t={snap['time_s']:.1f}s",xlabel="Fixed local x (m)",ylabel="Fixed local y (m)")
        ax.axis("equal");ax.grid(alpha=.2)
    axes[0].legend(fontsize=6)
    fig.suptitle("Source-attached surface memory | no free-space motion authority")
    fig.savefig(a.output_dir/"nearfield_memory.png",dpi=150)
    for source in [Path(__file__),ROOT/"vlm_memory_lab/src/vlm_memory_lab/memory/nearfield.py"]:shutil.copy2(source,a.output_dir/source.name)
    print(json.dumps({"checks":checks,"blind_example_count":len(blind_examples),"snapshots":snapshots},indent=2))
    return 0 if result["all_checks_passed"] else 2


if __name__=="__main__":raise SystemExit(main())
