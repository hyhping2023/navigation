"""Time one stopped peak-frame body query; not an online or real-time benchmark."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import time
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
    p.add_argument("--config",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True)
    a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False)
    r=json.loads((a.runtime_dir/"runtime.json").read_text());rep=json.loads((a.replay_dir/"clean_replay.json").read_text());cfg=json.loads(a.config.read_text())
    poses=np.array(rep["wheel_imu_poses"]);peak=int(np.argmax(poses[:,0]));now=rep["states"][peak]["time_s"]
    first=np.load(a.runtime_dir/f"rgbd_{rep['states'][0]['step']:05d}.npz")
    mem=FreeVolumeMemory(cfg["anchor_id"],first["depth_K"],optical_to_base(r["camera_opengl_to_base_row_matrices"]["depth"]))
    observations={c["step"]:c for c in r["captures"]}
    for state,pose in zip(rep["states"][:peak+1],poses):
        f=np.load(a.runtime_dir/f"rgbd_{state['step']:05d}.npz")
        mem.add(f["depth_optical_z_m"],pose,state["time_s"],observations[state["step"]]["depth_frame"][0],anchor_id=mem.anchor_id,tracking_valid=state["valid"])
    prior=FixedInitialClearance(mem.anchor_id,"profile_static_setup_assumption",1.,16.,(0,0),.5,(.02,1.15),.005,
        cfg["cropped_front_x_m"],cfg.get("front_crop_exempt_below_z_m"))
    cover=InitialDepthCover(mem,prior)
    body=SweptBodyGuard(r["collision_bounds_from_current_usd"])
    name,low,high=body.boxes[0];v=transform(box_vertices(low-[.04,.04,0],high+[.04,.04,0]),local_from_base(poses[peak]))
    rows=[]
    for attempt in range(3):
        began=time.perf_counter()
        proof=cover.prove(v,now,horizon_s=.5,anchor_id=mem.anchor_id,static_scene=True,query_origin_xy=poses[peak][:2])
        rows.append({"wall_seconds":time.perf_counter()-began,"geometry_supported":proof["geometry_supported"],
            "partition_nodes":proof["partition_nodes"],"prior_leaves":proof["prior_leaves"],"depth_leaves":proof["depth_leaves"]})
    result={"scope":"three repeated offline queries for one actual base-body volume; other geometry and I/O excluded",
        "body":name,"source_archive_frames":len(mem.frames),"rows":rows,"online_deadline_accepted":False,
        "limitation":"No end-to-end stop/VLM/controller performance or real-time claim; repeated queries are not independent scenarios."}
    (a.output_dir/"profile.json").write_text(json.dumps(result,indent=2)+"\n")
    import shutil
    shutil.copy2(Path(__file__),a.output_dir/Path(__file__).name)
    print(json.dumps(result,indent=2))


if __name__=="__main__":main()
