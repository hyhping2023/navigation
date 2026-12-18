"""Explain an actual rejected volume using measured rays and robot calibration."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"vlm_memory_lab/src"))
from vlm_memory_lab.estimation.depth_motion import optical_to_base
from vlm_memory_lab.geometry.free_volume import FreeVolumeMemory,box_vertices
from vlm_memory_lab.geometry.v17_pixel_volume import pixel_cell_depth_bounds,transform


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runtime-dir",type=Path,required=True);p.add_argument("--replay-dir",type=Path,required=True)
    p.add_argument("--failed-cover-dir",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True)
    a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False)
    r=json.loads((a.runtime_dir/"runtime.json").read_text());rep=json.loads((a.replay_dir/"clean_replay.json").read_text())
    failed=json.loads((a.failed_cover_dir/"initial_cover.json").read_text())
    snap=next(x for x in failed["snapshots"] if x["index"]==failed["peak_index"])
    blocked=snap["body_proofs"][0]["proof"]["first_unproved_volume_m"]
    v=box_vertices(blocked["low"],blocked["high"]);pose=np.array(snap["pose"])
    s=rep["states"][0];source_pose=np.array(rep["wheel_imu_poses"][0])
    path=a.runtime_dir/f"rgbd_{s['step']:05d}.npz";frame=np.load(path)
    e=optical_to_base(r["camera_opengl_to_base_row_matrices"]["depth"])
    m=FreeVolumeMemory("inspect",frame["depth_K"],e)
    m.add(frame["depth_optical_z_m"],source_pose,s["time_s"],10,anchor_id=m.anchor_id,tracking_valid=True)
    witness=m.frames[0]
    padding=.02+np.max(np.linalg.norm(v[:,:2]-source_pose[:2],axis=1))*.01+np.max(np.linalg.norm(v[:,:2]-pose[:2],axis=1))*.01
    padding+=(snap["time_s"]+.5-s["time_s"])*.002
    expanded=box_vertices(v.min(0)-[padding,padding,0],v.max(0)+[padding,padding,0])
    optical=transform(expanded,witness.camera_from_local);k=frame["depth_K"]
    uv=optical[:,:2]/optical[:,2,None]*np.diag(k)[:2]+k[:2,2]-.5
    low=np.floor(np.nextafter(uv.min(0),-np.inf)).astype(int);high=np.ceil(np.nextafter(uv.max(0),np.inf)).astype(int)
    if (low<0).any() or (high>511).any():raise ValueError("selected_case_not_inside_image")
    xx,yy=np.meshgrid(np.arange(low[0],high[0]+1),np.arange(low[1],high[1]+1))
    bounds=pixel_cell_depth_bounds(optical,xx,yy,{"K":k,"pixel_center_offset":.5})
    measured=witness.depth[yy.ravel(),xx.ravel()];active=np.isfinite(bounds)
    okay=np.isfinite(measured)&(measured-.005-.001*measured**2>bounds)
    items=[]
    for i in np.flatnonzero(active&~okay):
        u,vv=int(xx.ravel()[i]),int(yy.ravel()[i]);z=float(measured[i])
        if not np.isfinite(z):continue
        point=transform(np.array([[(u+.5-k[0,2])*z/k[0,0],(vv+.5-k[1,2])*z/k[1,1],z]]),e)[0]
        own=[b["prim"] for b in r["collision_bounds_from_current_usd"] if
             ((point>=np.asarray(b["bounds_base_m"])[0])&(point<=np.asarray(b["bounds_base_m"])[1])).all()]
        items.append({"pixel_uv":[u,vv],"measured_optical_z_m":z,"required_optical_z_m":float(bounds[i]),
                      "return_point_base_m":point.tolist(),"known_self_collision_bounds":own})
    checks={"failed_query_has_actual_blocking_pixels":len(items)>0,
        "actual_returns_match_known_robot_body":any(x["known_self_collision_bounds"] for x in items),
        "self_occluded_volume_stays_unproven":not m.prove(box_vertices(blocked["low"],blocked["high"]),snap["time_s"],
            horizon_s=.5,anchor_id=m.anchor_id,static_scene=True,query_origin_xy=pose[:2])["geometry_supported"]}
    result={"scope":"actual depth self-occlusion diagnosis, no world geometry or new sensor",
        "source_file":str(path),"source_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
        "source_observed_s":s["time_s"],"query_time_s":snap["time_s"],"volume_local_m":blocked,
        "uncertainty_padding_m":float(padding),"active_pixel_count":int(active.sum()),"blocking_returns":items,
        "checks":checks,"all_checks_passed":all(checks.values()),"self_returns_deleted":False,"motion_authorized":False}
    (a.output_dir/"occlusion.json").write_text(json.dumps(result,indent=2)+"\n")
    shutil.copy2(Path(__file__),a.output_dir/Path(__file__).name)
    print(json.dumps(result,indent=2))
    return 0 if all(checks.values()) else 2


if __name__=="__main__":raise SystemExit(main())
