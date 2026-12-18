"""Measure RGB-only odometry against held-out recorded physical poses, scoring-only."""

import argparse
from pathlib import Path
import time
import numpy as np
from PIL import Image
from .contracts import load_config,Observation,Action
from .dataset import canonical_split
from .geometry import create_geometry
from .evaluation import read_json,write_json,yaw,wrap


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--frames",type=int,default=0)
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--config",type=Path)
    args=parser.parse_args()
    import torch
    torch.set_num_threads(8)
    if args.device.startswith("cuda"): torch.cuda.set_device(args.device)
    config=load_config(args.config); batch=Path(config["dataset"]["batch"])
    episodes=[p.parent for p in sorted((batch/"renders").glob("*/complete.json")) if
        read_json(p.parent/"episode.json")["task"]["split"]==canonical_split("val")]
    episode=episodes[0]
    metadata=read_json(episode/"episode.json")
    physics=next((batch/"physics").glob("n*/"+episode.name))/"trajectory.npz"
    reference=np.load(physics,allow_pickle=False)["states"]
    labels=np.load(episode/"labels.npz",allow_pickle=False)
    odometry=create_geometry(config,args.device)
    rows=[]; started=time.monotonic()
    images=sorted((episode/"rgb").glob("frame_*.png"))
    if args.frames: images=images[:args.frames]
    for index,image in enumerate(images):
        time_s=float(labels["time_s"][index])
        result=odometry.step(Observation(np.asarray(Image.open(image).convert("RGB")),time_s,Action.PAUSE))
        pose=result.map_from_base
        rows.append([time_s,*pose[:2,3],np.arctan2(pose[1,0],pose[0,0]),int(result.tracked),result.inliers])
    values=np.asarray(rows)
    reference_xy=np.column_stack([np.interp(values[:,0],reference[:,1],reference[:,axis]) for axis in (2,3)])
    initial_yaw=float(yaw(reference[0,5:9])); c,s=np.cos(initial_yaw),np.sin(initial_yaw)
    reference_xy=(reference_xy-reference[0,2:4]) @ np.array([[c,-s],[s,c]])
    reference_yaw=wrap(np.interp(values[:,0],reference[:,1],np.unwrap(yaw(reference[:,5:9])))-initial_yaw)
    error=np.linalg.norm(values[:,1:3]-reference_xy,axis=1)
    heading=abs(wrap(values[:,3]-reference_yaw))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    np.savetxt(args.output.with_suffix(".csv"),np.column_stack((values,reference_xy,reference_yaw,error,heading)),delimiter=",",
        header="time_s,pred_x,pred_y,pred_yaw,tracked,inliers,ref_x,ref_y,ref_yaw,position_error_m,yaw_error_rad",comments="")
    write_json(args.output,{"episode":episode.name,"split":metadata["task"]["split"],"frames":len(rows),
        "scope":"Expert camera replay; ground truth is used after inference only. No fitted rotation/translation/scale alignment.",
        "geometry_backend":config["geometry"]["backend"],"tracking_fraction":float(values[:,4].mean()),
        "position_rmse_m":float(np.sqrt(np.mean(error**2))),"position_error_p95_m":float(np.percentile(error,95)),
        "terminal_position_error_m":float(error[-1]),"heading_mae_rad":float(heading.mean()),
        "wall_seconds":time.monotonic()-started,"oracle_used_for_inference":False,
        "centimeter_localization_validated":bool(np.percentile(error,95)<=.08 and np.percentile(heading,95)<=.12)})


if __name__=="__main__": main()
