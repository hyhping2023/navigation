"""Distributed runtime, atomic checkpoints and portable policy artifacts."""

from __future__ import annotations

import json
import os
import random
import tempfile
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as distributed


def atomic_save(value: object, path: Path, *, json_format: bool = False) -> None:
    """Write and synchronize a temporary file before replacing the destination."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(descriptor, "wb") as stream:
            if json_format:
                stream.write((json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode())
            else:
                torch.save(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def initialize_distributed(device_name: str, strategy: str, seed: int, deterministic: bool) -> tuple:
    """Assign the local GPU and initialize NCCL, or Gloo for CPU correctness tests."""
    rank, world, local_rank = (
        int(os.environ.get(name, default))
        for name, default in (("RANK", "0"), ("WORLD_SIZE", "1"), ("LOCAL_RANK", "0"))
    )
    for name, value in (("RANK", rank), ("WORLD_SIZE", world), ("LOCAL_RANK", local_rank)):
        os.environ.setdefault(name, str(value))
    if device_name == "cuda":
        if not torch.cuda.is_available() or local_rank >= torch.cuda.device_count():
            raise RuntimeError(f"Rank {rank} cannot access CUDA device {local_rank}")
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
    if strategy == "zero2" and device.type != "cuda":
        raise ValueError("ZeRO-2 requires CUDA here; use DDP for CPU correctness tests")
    if world > 1 or strategy == "zero2":
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29500")
        distributed.init_process_group(
            "nccl" if device.type == "cuda" else "gloo",
            rank=rank,
            world_size=world,
            timeout=timedelta(minutes=15),
            **({"device_id": device} if device.type == "cuda" else {}),
        )
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    random.seed(seed + rank)
    np.random.seed(seed + rank)
    torch.manual_seed(seed + rank)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed + rank)
        torch.backends.cuda.matmul.allow_tf32 = not deterministic
        torch.backends.cudnn.allow_tf32 = not deterministic
    torch.backends.cudnn.benchmark = not deterministic
    if deterministic:
        torch.use_deterministic_algorithms(True)
    return rank, world, device


def barrier() -> None:
    """Synchronize active ranks."""
    if distributed.is_initialized():
        distributed.barrier()


def capture_rng() -> dict:
    """Capture per-rank random state for reproducible checkpoint continuation."""
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state() if torch.cuda.is_initialized() else None,
    }


def restore_rng(state: dict) -> None:
    """Restore random generators after loading models and optimizer state."""
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"])


def save_checkpoint(
    run_dir: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    state: dict,
    *,
    strategy: str,
    rank: int,
    is_best: bool,
) -> Path:
    """Commit all rank shards, then publish latest/best pointers and FP32 policy weights."""
    tag = f"step_{state['global_step']:08d}"
    directory = run_dir / "checkpoints" / tag
    directory.mkdir(parents=True, exist_ok=True)
    if strategy == "zero2":
        # Every rank must participate in DeepSpeed's checkpoint collectives.
        model.save_checkpoint(str(run_dir / "checkpoints"), tag=tag, client_state=state, save_latest=False)
    elif rank == 0:
        module = getattr(model, "module", model)
        atomic_save(
            {
                "model": module.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "state": state,
            },
            directory / "training.pt",
        )
    atomic_save(capture_rng(), directory / f"rng_rank_{rank:03d}.pt")
    barrier()
    if rank == 0:
        atomic_save(state, directory / "complete.json", json_format=True)
        atomic_save({"tag": tag}, run_dir / "checkpoints" / "latest.json", json_format=True)
        if strategy == "zero2":
            from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint

            weights = get_fp32_state_dict_from_zero_checkpoint(str(run_dir / "checkpoints"), tag=tag)
        else:
            weights = getattr(model, "module", model).state_dict()
        policy = {
            "format_version": 1,
            "model": {
                key: value.detach().cpu().float() if value.is_floating_point() else value.detach().cpu()
                for key, value in weights.items()
            },
            "config": state["config"],
            "categories": state["data_summary"]["categories"],
            "data_fingerprint": state["data_summary"]["fingerprint"],
            "global_step": state["global_step"],
            "metrics": state.get("validation"),
            "preprocessing": {
                "depth_unit": "uint16_mm",
                "invalid_depth": 0,
                "range_m": [0.2, 8.0],
                "rgb_order": "RGB",
                "observation_hz": 10,
                "previous_action_unit": ["m/s", "rad/s"],
            },
        }
        atomic_save(policy, run_dir / "policy_latest.pt")
        if is_best:
            atomic_save({"tag": tag}, run_dir / "checkpoints" / "best.json", json_format=True)
            atomic_save(policy, run_dir / "policy_best.pt")
    barrier()
    return directory


def load_checkpoint(
    run_dir: Path,
    selector: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    *,
    strategy: str,
    rank: int,
    world_size: int,
    config: dict,
    fingerprint: str,
) -> dict:
    """Resume a completed checkpoint with matching data, configuration and rank count."""
    tag = (
        json.loads((run_dir / "checkpoints" / f"{selector}.json").read_text())["tag"]
        if selector in ("latest", "best")
        else selector
    )
    if Path(tag).name != tag:
        raise ValueError("Resume selector must be latest, best or a checkpoint tag")
    directory = run_dir / "checkpoints" / tag
    state = json.loads((directory / "complete.json").read_text())
    if state["world_size"] != world_size or state["strategy"] != strategy:
        raise ValueError(
            "Optimizer resume requires the original world size and strategy; use exported policy for inference"
        )
    if state["config"] != config or state["data_summary"]["fingerprint"] != fingerprint:
        raise ValueError("Checkpoint configuration or dataset fingerprint changed")
    if strategy == "zero2":
        loaded, _ = model.load_checkpoint(str(run_dir / "checkpoints"), tag=tag)
        if loaded is None:
            raise RuntimeError(f"DeepSpeed checkpoint could not be loaded: {tag}")
    else:
        # Optimizer/RNG files are trusted artifacts created by this trainer.
        saved = torch.load(directory / "training.pt", map_location="cpu", weights_only=False)
        getattr(model, "module", model).load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
    restore_rng(torch.load(directory / f"rng_rank_{rank:03d}.pt", map_location="cpu", weights_only=False))
    return state
