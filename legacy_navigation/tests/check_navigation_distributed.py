#!/usr/bin/env python3
"""Compare uninterrupted versus resumed four-rank CPU training on real H.264 fixtures."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from navigation_training_fixture import create_export


def run_job(arguments: list[str], log: Path) -> float:
    """Capture each torchrun job and stop on rank failures or timeout."""
    started = time.perf_counter()
    environment = os.environ.copy()
    environment.update(OMP_NUM_THREADS="2", CUBLAS_WORKSPACE_CONFIG=":4096:8", CUDA_VISIBLE_DEVICES="")
    with log.open("w") as stream:
        result = subprocess.run(arguments, env=environment, stdout=stream, stderr=subprocess.STDOUT, timeout=600)
    if result.returncode:
        raise RuntimeError(f"Distributed test failed; inspect {log}\n{log.read_text()[-6000:]}")
    return time.perf_counter() - started


def main() -> None:
    """Run four CPU ranks without allocating any GPU or touching the production export."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New empty test directory")
    parser.add_argument("--ranks", type=int, default=4)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Test output directory must be empty")
    args.output.mkdir(parents=True, exist_ok=True)
    root = args.output / "fixture"
    create_export(root)
    project = Path(__file__).resolve().parents[1]
    base = [
        sys.executable,
        str(project / "scripts/launch_navigation_training.py"),
        "--nproc-per-node",
        str(args.ranks),
        "--data-root",
        str(root),
        "--strategy",
        "ddp",
        "--device",
        "cpu",
        "--no-pretrained",
    ]
    overrides = {
        "micro_batch_size": 1,
        "gradient_accumulation_steps": 2,
        "image_size": 32,
        "clip_length": 4,
        "burn_in": 1,
        "train_stride": 2,
        "hidden_size": 16,
        "gru_layers": 2,
        "num_workers": 1,
        "epochs": 3,
        "log_every": 1,
        "checkpoint_every_steps": 0,
        "precision": "fp32",
        "deterministic": True,
    }
    for key, value in overrides.items():
        base += ["--override", f"{key}={json.dumps(value)}"]
    continuous, resumed = args.output / "continuous", args.output / "resumed"
    durations = {}
    durations["continuous"] = run_job(
        base + ["--run-dir", str(continuous), "--max-steps", "3"], args.output / "continuous.log"
    )
    durations["interrupted"] = run_job(
        base + ["--run-dir", str(resumed), "--max-steps", "1"], args.output / "interrupted.log"
    )
    durations["resumed"] = run_job(
        base + ["--run-dir", str(resumed), "--max-steps", "3", "--resume", "latest"], args.output / "resumed.log"
    )
    first = torch.load(continuous / "policy_latest.pt", map_location="cpu", weights_only=True)
    second = torch.load(resumed / "policy_latest.pt", map_location="cpu", weights_only=True)
    maximum = 0.0
    for key in first["model"]:
        torch.testing.assert_close(first["model"][key], second["model"][key], rtol=1e-5, atol=1e-7)
        maximum = max(maximum, (first["model"][key].float() - second["model"][key].float()).abs().max().item())
    for key, value in first["metrics"].items():
        if abs(value - second["metrics"][key]) > 1e-7:
            raise AssertionError(f"Resumed offline metric differs beyond FP32 tolerance: {key}")
    if first["metrics"]["frames"] != 9:
        raise AssertionError("Uneven four-rank validation duplicated or omitted frames")
    for rank in range(args.ranks):
        if not (resumed / "checkpoints/step_00000003" / f"rng_rank_{rank:03d}.pt").is_file():
            raise AssertionError("A rank RNG checkpoint is missing")
    report = {
        "passed": True,
        "ranks": args.ranks,
        "device": "cpu",
        "backend": "gloo",
        "comparison": "FP32 parameters agree within atol=1e-7/rtol=1e-5; offline metrics within 1e-7 after mid-epoch resume",
        "maximum_parameter_difference": maximum,
        "durations_seconds": durations,
        "validation_frames": first["metrics"]["frames"],
        "cuda_multi_gpu_verified": False,
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
