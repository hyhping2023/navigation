#!/usr/bin/env python3
"""Evaluate a portable policy on held-out episode clips; no simulated success metric."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.distributed as distributed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.data import DEFAULT_DATA_ROOT, EvaluationSampler, NavigationDataset, read_manifest
from training.inference import PolicyRunner
from training.runtime import atomic_save, initialize_distributed
from training.train import create_loader, evaluate


def main() -> None:
    """Evaluate all frames once and optionally save the offline metric report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path(DEFAULT_DATA_ROOT))
    parser.add_argument("--split", choices=("validation_same_layout", "test_same_layout"), default="test_same_layout")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        rank, world, device = initialize_distributed(args.device, "ddp", 20261018, False)
        runner = PolicyRunner(args.policy, device=str(device))
        config = dict(runner.artifact["config"])
        config.update(
            num_workers=args.workers,
            micro_batch_size=args.batch_size,
            precision="bf16" if device.type == "cuda" else "fp32",
        )
        rows, summary = read_manifest(args.data_root)
        if summary["fingerprint"] != runner.artifact["data_fingerprint"]:
            raise ValueError("Evaluation export differs from the policy's recorded data fingerprint")
        dataset = NavigationDataset(
            args.data_root, [row for row in rows if row["split"] == args.split], config, training=False
        )
        loader = create_loader(
            dataset, EvaluationSampler(len(dataset), rank, world), config, training=False, device=device, rank=rank
        )
        metrics = evaluate(runner.model, loader, config, device)
        if metrics["frames"] != summary["frames"][args.split]:
            raise RuntimeError("Held-out frames were duplicated or omitted")
        result = {
            "split": args.split,
            "policy": str(args.policy.resolve()),
            "metrics": metrics,
            "assessment": "Offline teacher-forced clips; closed-loop success remains unmeasured",
        }
        if rank == 0:
            print(json.dumps(result, indent=2), flush=True)
            if args.output:
                atomic_save(result, args.output, json_format=True)
    finally:
        if distributed.is_initialized():
            distributed.destroy_process_group()


if __name__ == "__main__":
    main()
