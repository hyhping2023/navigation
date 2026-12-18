"""Actual GPU inference on train/validation RGB; never reports a navigation SR."""

import argparse
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image
from .contracts import load_config,Observation,Action
from .geometry import create_geometry
from .perception import Perception
from .evaluation import read_json,write_json
from .dataset import canonical_split


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--frames",type=int,default=5)
    args=parser.parse_args()
    import torch
    torch.set_num_threads(8)
    if args.device.startswith("cuda"): torch.cuda.set_device(args.device)
    config=load_config(args.config)
    batch=Path(config["dataset"]["batch"])
    episodes=[p.parent for p in sorted((batch/"renders").glob("*/complete.json")) if
        read_json(p.parent/"episode.json")["task"]["split"]==canonical_split("val")]
    if not episodes: raise RuntimeError("No committed validation RGB episodes")
    selected=episodes[0]
    metadata=read_json(selected/"episode.json")
    geometry=create_geometry(config,args.device)
    perception=Perception(config,args.device)
    results=[]
    for index,path in enumerate(sorted((selected/"rgb").glob("frame_*.png"))[:args.frames]):
        rgb=np.asarray(Image.open(path).convert("RGB"))
        started=time.monotonic()
        prediction=geometry.step(Observation(rgb,index*.1,Action.PAUSE))
        detections,cosine=perception.step(rgb,metadata["task"]["target"]["name"])
        row={"frame":index,"tracked":prediction.tracked,"inliers":prediction.inliers,
            "valid_predicted_depth_fraction":float(np.isfinite(prediction.depth_m).mean()),
            "median_predicted_depth_m":float(np.nanmedian(prediction.depth_m)),
            "itm_cosine":cosine,"detections":[{"name":d.name,"score":d.score,"label_index":d.label_index,
                "mask_pixels":int(d.mask.sum())} for d in detections],"wall_seconds":time.monotonic()-started}
        results.append(row); print(json.dumps(row),flush=True)
    write_json(args.output,{"passed":len(results)==args.frames and all(np.isfinite(r["itm_cosine"]) for r in results),
        "scope":"Real pretrained model inference on fixed validation RGB; no physical rollout or success rate.",
        "episode":selected.name,"split":"val","category":metadata["task"]["target"]["name"],
        "sensor_depth_enabled":False,"oracle_used_for_control":False,
        "peak_cuda_memory_bytes":torch.cuda.max_memory_allocated() if args.device.startswith("cuda") else None,"frames":results})


if __name__=="__main__": main()
