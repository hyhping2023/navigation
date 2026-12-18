#!/usr/bin/env python3
"""Launch four GPU ranks by default; use --preflight or --dry-run without training."""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.train import create_parser, preflight, read_config


def main() -> None:
    """Validate rank count and invoke the training entry point with torchrun."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--nproc-per-node", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    launch, remaining = parser.parse_known_args()
    args = create_parser().parse_args(remaining)
    read_config(args)
    if launch.nproc_per_node < 1:
        raise ValueError("nproc-per-node must be positive")
    if args.preflight:
        preflight(args, requested_world_size=launch.nproc_per_node)
        return
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nnodes=1",
        f"--nproc-per-node={launch.nproc_per_node}",
        str(Path(__file__).with_name("train_navigation.py")),
        *remaining,
    ]
    print(shlex.join(command), flush=True)
    if launch.dry_run:
        return
    if args.device == "cuda":
        import torch

        if torch.cuda.device_count() < launch.nproc_per_node:
            raise RuntimeError(
                f"Requested {launch.nproc_per_node} GPU ranks but only {torch.cuda.device_count()} GPUs visible. "
                "Run outside the single-GPU container or expose all GPUs to it."
            )
    environment = os.environ.copy()
    environment.setdefault("OMP_NUM_THREADS", "4")
    environment.setdefault("TOKENIZERS_PARALLELISM", "false")
    environment.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    raise SystemExit(subprocess.call(command, env=environment))


if __name__ == "__main__":
    main()
