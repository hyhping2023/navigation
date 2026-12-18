"""Compare matched temporal PNG and MP4/NPY reads with process-local decoder caches."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import multiprocessing
import os
import random
import time
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
from navigation_io_utils import write_json
from navigation_training_dataset import NavigationClipReader
from PIL import Image

_READER = None
_SOURCE = None


def initialize_worker(mode: str, root: str, source: str) -> None:
    """Initialize independent decoder handles in spawned loader workers."""
    global _READER, _SOURCE
    _SOURCE = Path(source)
    _READER = NavigationClipReader(Path(root), cache_episodes=4, decoder_threads=1) if mode != "png" else None


def read_request(request: dict) -> dict:
    """Read a full temporal clip and hash its exact depth payload."""
    indices = list(range(request["start"], request["start"] + request["length"]))
    if _READER is None:
        episode = _SOURCE / "renders" / request["episode"]
        colors, depths = [], []
        for index in indices:
            with Image.open(episode / "rgb" / f"frame_{index:06d}.png") as image:
                colors.append(np.array(image.convert("RGB")))
            with Image.open(episode / "depth_mm" / f"frame_{index:06d}.png") as image:
                depths.append(np.asarray(image, dtype="<u2"))
        rgb = np.stack(colors)
        depth = np.stack(depths)
    else:
        data = _READER.read_frames(request["episode"], indices)
        rgb, depth = data["rgb"], data["depth_mm"]
    return {
        "depth_sha256": hashlib.sha256(depth.tobytes()).hexdigest(),
        "frames": len(indices),
        "decoded_bytes": rgb.nbytes + depth.nbytes,
    }


def main() -> None:
    """Measure loader wall time separately from model compute or simulation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--ssd", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--clips", type=int, default=128)
    args = parser.parse_args()
    rng = random.Random(20261018)
    episodes = [r for r in json.loads((args.export / "index.json").read_text()) if r["frames"] >= 16]
    chosen = rng.sample(episodes, min(32, len(episodes)))
    requests = []
    for index in range(args.clips):
        row = chosen[index % len(chosen)]
        requests.append({"episode": row["episode"], "start": rng.randrange(row["frames"] - 15), "length": 16})
    baseline = None
    trials = []
    for repeat, modes in enumerate([["png", "packed_nfs", "packed_ssd"], ["packed_ssd", "packed_nfs", "png"]]):
        for mode in modes:
            started = time.perf_counter()
            root = args.ssd if mode == "packed_ssd" else args.export
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=args.workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=initialize_worker,
                initargs=(mode, str(root), str(args.source)),
            ) as pool:
                results = list(pool.map(read_request, requests))
            wall = time.perf_counter() - started
            if baseline is None:
                baseline = [r["depth_sha256"] for r in results]
            if [r["depth_sha256"] for r in results] != baseline:
                raise ValueError("Compared loaders returned different depth frames")
            trials.append(
                {
                    "mode": mode,
                    "repeat": repeat,
                    "clips": len(requests),
                    "frames": sum(r["frames"] for r in results),
                    "workers": args.workers,
                    "wall_s": wall,
                    "frames_per_s": sum(r["frames"] for r in results) / wall,
                    "depth_exact": True,
                }
            )
            write_json(
                args.output,
                {
                    "scope": "Matched 16-frame clip reads and depth hashing; includes worker/decoder startup; cache not flushed; balanced ordering; no model compute.",
                    "trials": trials,
                },
            )
            print(json.dumps(trials[-1]), flush=True)
    report = json.loads(args.output.read_text())
    report["passed"] = True
    report["requests"] = requests
    write_json(args.output, report)


if __name__ == "__main__":
    main()
