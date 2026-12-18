"""Estimate category stopping geometry using TRAIN successful terminal RGB only."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from PIL import Image
from .contracts import load_config
from .geometry import create_depth, base_from_camera, camera_intrinsics, masked_points
from .perception import SAM31
from .evaluation import sha256, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--per-category", type=int, default=3)
    args = p.parse_args()
    config = load_config(args.config)
    import torch, cv2
    torch.set_num_threads(8)
    cv2.setNumThreads(4)
    depth = create_depth(config, "cuda:0")
    sam = SAM31(config, "cuda:0")
    batch = Path(config["dataset"]["batch"])
    selected = defaultdict(list)
    for episode in sorted((batch/"renders").glob("task_*/episode.json")):
        data = json.loads(episode.read_text())
        if data["task"]["split"] != "train" or data["outcome"] != "success":
            continue
        category = data["task"]["target"]["name"]
        if len(selected[category]) < args.per_category:
            selected[category].append(episode)
    records, values = [], defaultdict(list)
    args.output.mkdir(parents=True, exist_ok=True)
    K, extrinsic = camera_intrinsics(config["camera"]), base_from_camera(config["camera"])
    for category, episodes in selected.items():
        for episode in episodes:
            image_path = sorted((episode.parent/"rgb").glob("*.png"))[-1]
            rgb = np.array(Image.open(image_path).convert("RGB"))
            predicted = depth.predict(rgb)
            detections = sam.detect(rgb, category)
            record = {"id": episode.parent.name, "split": "train", "category": category,
                      "image": str(image_path), "image_sha256": sha256(image_path), "detections": len(detections)}
            mask = np.zeros((480, 640), bool)
            if detections:
                detection = max(detections, key=lambda d: d["score"])
                mask = detection["mask"]
                points = masked_points(predicted, mask, K, extrinsic, .15, 4., stride=8)
                if len(points) >= 20:
                    center = np.median(points, axis=0)
                    value = [float(np.linalg.norm(center[:2])), float(np.arctan2(center[1], center[0]))]
                    values[category].append(value)
                    record.update(target_relative_base_xyz=center.tolist(), distance_m=value[0], bearing_rad=value[1], score=detection["score"])
            np.savez_compressed(args.output/(episode.parent.name+".npz"), rgb=rgb, depth_m=predicted, mask=mask)
            records.append(record)
            print(json.dumps(record), flush=True)
    categories = {}
    for category in config["categories"]:
        data = np.asarray(values[category])
        if len(data) >= 2:
            categories[category] = {"distance_m": float(np.median(data[:, 0])),
                                    "bearing_rad": float(np.median(data[:, 1])),
                                    "observations": len(data), "distance_std_m": float(np.std(data[:, 0])),
                                    "status": "estimated_from_train_terminal_rgb"}
        else:
            categories[category] = {"distance_m": .8, "bearing_rad": 0., "observations": len(data),
                                    "status": "uncalibrated_fallback"}
    write_json(args.output/"calibration.json", {"source_split": "train", "test_used": False,
                "categories": categories, "records": records, "model": sam.receipt,
                "limitations": "Camera-depth and mask bias remain; this is not evidence of 8 cm stopping accuracy."})


if __name__ == "__main__":
    main()
