"""Replay expert camera observations through the real policy, without claiming closed loop."""

import argparse
from pathlib import Path
import numpy as np
from PIL import Image
from .contracts import Observation,Action,load_config
from .dataset import canonical_split
from .evaluation import read_json,write_json
from .server import PolicyClient


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--frames",type=int,default=20)
    parser.add_argument("--port",type=int,default=19543)
    args=parser.parse_args()
    config=load_config(args.config); batch=Path(config["dataset"]["batch"])
    episodes=[p.parent for p in sorted((batch/"renders").glob("*/complete.json")) if
        read_json(p.parent/"episode.json")["task"]["split"]==canonical_split("val")]
    if not episodes: raise RuntimeError("No validation observations")
    episode=episodes[0]; task=read_json(episode/"episode.json")["task"]
    client=PolicyClient(port=args.port)
    rows=[]; previous=Action.PAUSE
    try:
        reset=client.reset(task["target"]["name"])
        for index,path in enumerate(sorted((episode/"rgb").glob("frame_*.png"))[:args.frames]):
            response=client.step(Observation(np.asarray(Image.open(path).convert("RGB")),index*.1,previous))
            rows.append(response); previous=Action(response["action_id"])
            if response.get("terminal") or response.get("failure"): break
        write_json(args.output,{"scope":"Expert-camera replay only; actions do not change the next image; no physical success rate.",
            "episode":episode.name,"split":canonical_split("val"),"reset":reset,"frames":rows})
    finally: client.close()


if __name__=="__main__": main()
