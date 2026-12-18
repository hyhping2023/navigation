"""Run actual models on the first validation RGB frames before wheel execution."""
import argparse
from pathlib import Path
import json
import numpy as np
from PIL import Image
from .contracts import Action, Observation, load_config
from .geometry import create_geometry
from .perception import SAM31
from .policy import Policy
from .evaluation import write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    import torch, cv2
    torch.set_num_threads(8)
    cv2.setNumThreads(4)
    config = load_config(args.config)
    geometry = create_geometry(config, "cuda:0")
    perception = SAM31(config, "cuda:0")
    policy = Policy(config, geometry, perception, args.output/"diagnostics")
    cases = []
    batch = Path(config["dataset"]["batch"])
    for episode in sorted((batch/"renders").glob("task_*/episode.json")):
        task = json.loads(episode.read_text())
        if task["task"]["split"] == "validation_same_layout":
            cases.append((episode.parent, task))
        if len(cases) == 2:
            break
    records = []
    for folder, task in cases:
        policy.reset(task["task"]["target"]["name"])
        # Replay checks integration; images still follow the expert's trajectory.
        for index in [0, 1, 2]:
            rgb = np.array(Image.open(folder/"rgb"/f"frame_{index:05d}.png").convert("RGB"))
            result = policy.step(Observation(rgb, index*.1, Action.PAUSE))
            records.append({"case": folder.name, "index": index, **result})
            print(json.dumps(records[-1]), flush=True)
    write_json(args.output/"offline_check.json", {"kind": "expert_rgb_replay_not_closed_loop",
                                                 "model": perception.receipt, "records": records})


if __name__ == "__main__":
    main()
