"""Train the RGB-D recurrent baseline with torchrun DDP or DeepSpeed ZeRO-2."""

from __future__ import annotations

import argparse
import contextlib
import importlib.metadata
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.distributed as distributed
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from torchvision.models import ResNet18_Weights

from training.data import (
    CATEGORIES,
    DEFAULT_DATA_ROOT,
    EpochDistributedSampler,
    EvaluationSampler,
    NavigationDataset,
    initialize_worker,
    read_manifest,
)
from training.model import NavigationPolicy
from training.objective import accumulate_metrics, compute_loss, finalize_metrics
from training.runtime import atomic_save, barrier, initialize_distributed, load_checkpoint, save_checkpoint

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def create_parser() -> argparse.ArgumentParser:
    """Build the common single-process and torchrun training CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(DEFAULT_DATA_ROOT))
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config/navigation_rgbd_gru.json")
    parser.add_argument("--zero-config", type=Path, default=PROJECT_ROOT / "config/deepspeed_zero2.json")
    parser.add_argument("--run-dir", type=Path, default=PROJECT_ROOT / "outputs/training/rgbd_gru_zero2")
    parser.add_argument("--strategy", choices=("zero2", "ddp"), default="zero2")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument(
        "--override", action="append", default=[], metavar="KEY=JSON", help="Override an existing config key"
    )
    parser.add_argument("--resume", metavar="latest|best|TAG")
    parser.add_argument("--no-pretrained", action="store_true", help="Disable ImageNet weights for offline smoke tests")
    parser.add_argument(
        "--max-steps", type=int, default=0, help="Stop after this total optimizer step; 0 uses all epochs"
    )
    parser.add_argument(
        "--preflight", action="store_true", help="Check data/config/dependencies without training or downloads"
    )
    return parser


def read_config(args: argparse.Namespace) -> dict:
    """Load and validate hyperparameters, rejecting unknown overrides."""
    config = json.loads(args.config.read_text())
    for expression in args.override:
        key, separator, value = expression.partition("=")
        if not separator or key not in config:
            raise ValueError(f"Unknown configuration override: {expression}")
        config[key] = json.loads(value)
    positive_integers = (
        "epochs",
        "micro_batch_size",
        "gradient_accumulation_steps",
        "image_size",
        "clip_length",
        "train_stride",
        "reader_cache",
        "prefetch_factor",
        "hidden_size",
        "gru_layers",
        "log_every",
    )
    if any(not isinstance(config[key], int) or config[key] < 1 for key in positive_integers):
        raise ValueError("Batch, image, model and epoch sizes must be positive integers")
    if config["image_size"] < 32 or config["num_categories"] != len(CATEGORIES):
        raise ValueError("Image size must be >= 32 and category vocabulary must match the dataset")
    if config["num_workers"] < 0 or config["checkpoint_every_steps"] < 0 or args.max_steps < 0:
        raise ValueError("Worker count, checkpoint interval and max steps must be nonnegative")
    if config["precision"] not in ("bf16", "fp32"):
        raise ValueError("Supported training precision is bf16 or fp32")
    if args.device == "cpu" and config["precision"] != "fp32":
        raise ValueError("CPU tests require --override 'precision=\"fp32\"'")
    if not 0 <= config["burn_in"] < config["clip_length"] or not 1 <= config["train_stride"] <= (
        config["clip_length"] - config["burn_in"]
    ):
        raise ValueError("Clip stride must not exceed clip_length - burn_in")
    if config["learning_rate"] <= 0 or config["backbone_lr_multiplier"] <= 0 or config["gradient_clipping"] <= 0:
        raise ValueError("Learning rates and gradient clipping must be positive")
    if not 0 <= config["previous_action_dropout"] <= 1 or not 0 <= config["warmup_fraction"] < 1:
        raise ValueError("Invalid dropout or warmup fraction")
    if len(config["action_scale"]) != 2 or min(config["action_scale"]) <= 0:
        raise ValueError("Both velocity scales must be positive")
    return config


def check_action_limits(summary: dict, config: dict) -> None:
    """Reject labels outside the policy's configured output limits."""
    if any(value > limit + 1e-6 for value, limit in zip(summary["train_action_abs_max"], config["action_scale"])):
        raise ValueError("Expert labels exceed configured action_scale")


def preflight(args: argparse.Namespace, *, requested_world_size: int = 4) -> dict:
    """Report dependency versions, split sizes and effective batch without GPU allocation."""
    config = read_config(args)
    rows, summary = read_manifest(args.data_root)
    check_action_limits(summary, config)
    training = NavigationDataset(
        args.data_root, [row for row in rows if row["split"] == "train"], config, training=True
    )
    versions = {}
    for name in ("torch", "torchvision", "decord", "deepspeed", "numpy"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not installed"
    if any(
        value == "not installed" for key, value in versions.items() if key != "deepspeed" or args.strategy == "zero2"
    ):
        raise RuntimeError(f"Training dependencies are missing: {versions}")
    dependency_check = subprocess.run(
        [sys.executable, "-m", "pip", "check"], capture_output=True, text=True, check=False
    )
    messages = (dependency_check.stdout + dependency_check.stderr).strip().splitlines()
    known_decord_tag = "decord 0.6.0 is not supported on this platform"
    if dependency_check.returncode and any(line != known_decord_tag for line in messages):
        raise RuntimeError(f"Training dependency conflict: {messages}")
    # The published py3 Decord wheel embeds a cp36 WHEEL tag. Verify actual FFI decoding
    # before accepting that specific pip-check warning; retain all other dependency errors.
    probe = training.reader.read_frames(rows[0]["episode"], [0, rows[0]["frames"] - 1])
    if probe["rgb"].shape[:3] != probe["depth_mm"].shape or probe["rgb"].shape[-1] != 3:
        raise ValueError("Decoded video and depth image shapes disagree")
    report = {
        "data_root": str(args.data_root.resolve()),
        "data": summary,
        "dependencies": versions,
        "requested_gpus": requested_world_size,
        "visible_gpus": torch.cuda.device_count(),
        "strategy": args.strategy,
        "dependency_warnings": [line for line in messages if line == known_decord_tag],
        "decode_probe_shape": list(probe["rgb"].shape),
        "precision": config["precision"],
        "global_batch_clips": config["micro_batch_size"] * requested_world_size * config["gradient_accumulation_steps"],
        "clip_frames": config["clip_length"],
        "train_windows": len(training),
        "optimizer_steps_per_epoch": len(training)
        // (requested_world_size * config["micro_batch_size"] * config["gradient_accumulation_steps"]),
        "parameter_count": sum(
            parameter.numel() for parameter in NavigationPolicy(config, pretrained=False).parameters()
        ),
        "note": "Preflight does not verify multi-GPU execution or recompute video/depth payload hashes",
    }
    print(json.dumps(report, indent=2), flush=True)
    return report


def create_loader(
    dataset: NavigationDataset,
    sampler: torch.utils.data.Sampler,
    config: dict,
    *,
    training: bool,
    device: torch.device,
    rank: int,
) -> DataLoader:
    """Use bounded persistent CPU decoding workers with CUDA-safe spawn startup."""
    options = {}
    if config["num_workers"]:
        options = {
            "persistent_workers": True,
            "prefetch_factor": config["prefetch_factor"],
            "multiprocessing_context": "spawn",
        }
    return DataLoader(
        dataset,
        batch_size=config["micro_batch_size"],
        sampler=sampler,
        drop_last=training,
        num_workers=config["num_workers"],
        pin_memory=device.type == "cuda",
        worker_init_fn=initialize_worker,
        generator=torch.Generator().manual_seed(config["seed"] + rank),
        **options,
    )


def move_batch(batch: dict, device: torch.device) -> dict:
    """Transfer compact tensors asynchronously from pinned host memory."""
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def forward_policy(model: torch.nn.Module, batch: dict) -> dict:
    """Pass deployment observations only; ground-truth poses never enter the policy."""
    return model(batch["rgb"], batch["depth_mm"], batch["previous_action"], batch["target"])


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader: DataLoader, config: dict, device: torch.device) -> dict:
    """Reduce exact frame metrics across uneven evaluation shards without forward collectives."""
    model.eval()
    totals = torch.zeros(6, device=device, dtype=torch.float64)
    for batch in loader:
        batch = move_batch(batch, device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=config["precision"] == "bf16"):
            prediction = forward_policy(model, batch)
        accumulate_metrics(prediction, batch, totals)
    if distributed.is_initialized():
        distributed.all_reduce(totals)
    return finalize_metrics(totals, config["action_scale"])


def create_scheduler(
    optimizer: torch.optim.Optimizer, config: dict, total_steps: int
) -> torch.optim.lr_scheduler.LambdaLR:
    """Schedule linear warmup followed by cosine decay over optimizer updates."""
    warmup = max(1, int(total_steps * config["warmup_fraction"]))

    def multiplier(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
        return config["minimum_lr_ratio"] + (1 - config["minimum_lr_ratio"]) * 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def write_log(run_dir: Path, event: dict, rank: int) -> None:
    """Write rank-zero machine-readable progress and print the same event."""
    if rank == 0:
        with (run_dir / "metrics.jsonl").open("a") as stream:
            stream.write(json.dumps(event) + "\n")
        print(json.dumps(event), flush=True)


def run_training(args: argparse.Namespace) -> None:
    """Run synchronized training, validation and resumable checkpointing."""
    config = read_config(args)
    rows, summary = read_manifest(args.data_root)
    check_action_limits(summary, config)
    rank, world, device = initialize_distributed(args.device, args.strategy, config["seed"], config["deterministic"])
    if config["precision"] == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("This GPU cannot train with BF16; select precision=fp32")
    run_dir = args.run_dir.resolve()
    if rank == 0:
        if not args.resume and run_dir.exists() and any(run_dir.iterdir()):
            raise ValueError("Run directory is not empty; choose a new directory or --resume latest")
        if args.resume:
            previous_run = json.loads((run_dir / "run.json").read_text())
            if (
                previous_run["config"] != config
                or previous_run["world_size"] != world
                or previous_run["strategy"] != args.strategy
                or previous_run["data"]["fingerprint"] != summary["fingerprint"]
            ):
                raise ValueError("Resume configuration, rank count, strategy or data fingerprint changed")
        run_dir.mkdir(parents=True, exist_ok=True)
        if not args.resume:
            atomic_save(
                {
                    "config": config,
                    "data_root": str(args.data_root.resolve()),
                    "data": summary,
                    "strategy": args.strategy,
                    "world_size": world,
                    "initialization": "random" if args.no_pretrained else "imagenet_resnet18",
                },
                run_dir / "run.json",
                json_format=True,
            )
    barrier()
    train_data = NavigationDataset(
        args.data_root, [row for row in rows if row["split"] == "train"], config, training=True
    )
    validation_data = NavigationDataset(
        args.data_root, [row for row in rows if row["split"] == "validation_same_layout"], config, training=False
    )
    sampler = EpochDistributedSampler(
        train_data, num_replicas=world, rank=rank, shuffle=True, seed=config["seed"], drop_last=True
    )
    train_loader = create_loader(train_data, sampler, config, training=True, device=device, rank=rank)
    validation_loader = create_loader(
        validation_data,
        EvaluationSampler(len(validation_data), rank, world),
        config,
        training=False,
        device=device,
        rank=rank,
    )
    accumulation = config["gradient_accumulation_steps"]
    updates_per_epoch = len(train_loader) // accumulation
    if updates_per_epoch < 1:
        raise ValueError("Too few clips for this world size, microbatch and gradient accumulation")
    if rank == 0:
        if args.no_pretrained and not args.resume:
            print("ImageNet initialization disabled for this run", flush=True)
        elif not args.resume:
            ResNet18_Weights.DEFAULT.get_state_dict(progress=True, check_hash=True)
    barrier()
    model = NavigationPolicy(config, pretrained=not (args.no_pretrained or args.resume)).to(device)
    backbone = list(model.rgb_encoder.parameters())
    backbone_ids = {id(parameter) for parameter in backbone}
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone, "lr": config["learning_rate"] * config["backbone_lr_multiplier"]},
            {
                "params": [parameter for parameter in model.parameters() if id(parameter) not in backbone_ids],
                "lr": config["learning_rate"],
            },
        ],
        weight_decay=config["weight_decay"],
    )
    scheduler = create_scheduler(optimizer, config, config["epochs"] * updates_per_epoch)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    if args.strategy == "zero2":
        import deepspeed

        zero_config = json.loads(args.zero_config.read_text())
        if zero_config.get("zero_optimization", {}).get("stage") != 2:
            raise ValueError("This trainer requires ZeRO stage 2 for replicated-parameter evaluation/export")
        zero_config.update(
            {
                "train_micro_batch_size_per_gpu": config["micro_batch_size"],
                "gradient_accumulation_steps": accumulation,
                "train_batch_size": config["micro_batch_size"] * world * accumulation,
                "gradient_clipping": config["gradient_clipping"],
                "bf16": {"enabled": config["precision"] == "bf16"},
                "fp16": {"enabled": False},
            }
        )
        model, optimizer, _, scheduler = deepspeed.initialize(
            model=model, optimizer=optimizer, lr_scheduler=scheduler, config=zero_config, dist_init_required=False
        )
        if rank == 0:
            atomic_save(zero_config, run_dir / "deepspeed_resolved.json", json_format=True)
    elif world > 1:
        model = DistributedDataParallel(
            model, device_ids=[device.index] if device.type == "cuda" else None, broadcast_buffers=False
        )
    state = {
        "config": config,
        "data_summary": summary,
        "world_size": world,
        "strategy": args.strategy,
        "global_step": 0,
        "next_epoch": 0,
        "next_update": 0,
        "best_score": None,
        "updates_per_epoch": updates_per_epoch,
    }
    if args.resume:
        state = load_checkpoint(
            run_dir,
            args.resume,
            model,
            optimizer,
            scheduler,
            scaler,
            strategy=args.strategy,
            rank=rank,
            world_size=world,
            config=config,
            fingerprint=summary["fingerprint"],
        )
        if state["updates_per_epoch"] != updates_per_epoch:
            raise ValueError("The number of optimizer steps per epoch changed")
    write_log(
        run_dir,
        {
            "event": "start",
            "global_step": state["global_step"],
            "world_size": world,
            "global_batch_clips": config["micro_batch_size"] * world * accumulation,
            "updates_per_epoch": updates_per_epoch,
            "train_windows": len(train_data),
            "dropped_windows_per_epoch": len(train_data)
            - updates_per_epoch * world * config["micro_batch_size"] * accumulation,
        },
        rank,
    )
    if args.max_steps and state["global_step"] >= args.max_steps:
        raise ValueError("Checkpoint already reached max-steps; raise the limit to continue")
    start_epoch = state["next_epoch"]
    for epoch in range(start_epoch, config["epochs"]):
        sampler.set_epoch(epoch)
        model.train()
        iterator = iter(train_loader)
        resume_update = state["next_update"] if epoch == start_epoch else 0
        for _ in range(resume_update * accumulation):
            next(iterator)
        for update in range(resume_update, updates_per_epoch):
            started = time.perf_counter()
            batches = [next(iterator) for _ in range(accumulation)]
            mask_count = torch.tensor(
                sum(batch["mask"].sum().item() for batch in batches), device=device, dtype=torch.float32
            )
            if distributed.is_initialized():
                distributed.all_reduce(mask_count)
            if args.strategy == "ddp":
                optimizer.zero_grad(set_to_none=True)
            local_loss = torch.zeros((), device=device)
            local_frames = 0
            for micro_step, cpu_batch in enumerate(batches):
                batch = move_batch(cpu_batch, device)
                context = (
                    model.no_sync()
                    if isinstance(model, DistributedDataParallel) and micro_step < accumulation - 1
                    else contextlib.nullcontext()
                )
                with context:
                    with torch.autocast(
                        device_type=device.type,
                        dtype=torch.bfloat16,
                        enabled=config["precision"] == "bf16" and args.strategy == "ddp",
                    ):
                        prediction = forward_policy(model, batch)
                    loss = compute_loss(prediction, batch, config, summary["stop_positive_weight"])
                    # DDP averages ranks; DeepSpeed also divides by accumulation.
                    # Scale by global valid frames for equivalence to one concatenated batch.
                    weighted_loss = loss * batch["mask"].sum() * world / mask_count
                    if args.strategy == "zero2":
                        model.backward(weighted_loss * accumulation)
                        model.step()
                    else:
                        weighted_loss.backward()
                    local_loss += loss.detach() * batch["mask"].sum()
                    local_frames += batch["mask"].numel()
            if args.strategy == "ddp":
                torch.nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clipping"], error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
            if distributed.is_initialized():
                distributed.all_reduce(local_loss)
            if not torch.isfinite(local_loss):
                raise RuntimeError("Nonfinite training loss")
            state["global_step"] += 1
            end_epoch = update + 1 == updates_per_epoch
            state["next_epoch"] = epoch + 1 if end_epoch else epoch
            state["next_update"] = 0 if end_epoch else update + 1
            elapsed = torch.tensor(time.perf_counter() - started, device=device, dtype=torch.float64)
            if distributed.is_initialized():
                distributed.all_reduce(elapsed, op=distributed.ReduceOp.MAX)
            elapsed_seconds = elapsed.item()
            if state["global_step"] % config["log_every"] == 0 or state["global_step"] == 1:
                write_log(
                    run_dir,
                    {
                        "event": "train",
                        "epoch": epoch,
                        "global_step": state["global_step"],
                        "loss": (local_loss / mask_count).item(),
                        "seconds_per_update": elapsed_seconds,
                        "input_frames_per_second": local_frames * world / elapsed_seconds,
                        "scored_frames": int(mask_count.item()),
                        "lr": optimizer.param_groups[-1]["lr"],
                        "peak_gpu_memory_gib": (
                            torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0
                        ),
                    },
                    rank,
                )
            reached_limit = bool(args.max_steps and state["global_step"] >= args.max_steps)
            if end_epoch or reached_limit:
                # ZeRO-2 keeps complete parameters; bypass engine/DDP forward collectives.
                metrics = evaluate(getattr(model, "module", model), validation_loader, config, device)
                if metrics["frames"] != summary["frames"]["validation_same_layout"]:
                    raise RuntimeError("Evaluation did not score each held-out frame exactly once")
                state["validation"] = metrics
                improved = state["best_score"] is None or metrics["selection_score"] < state["best_score"]
                if improved:
                    state["best_score"] = metrics["selection_score"]
                write_log(run_dir, {"event": "validation", "global_step": state["global_step"], **metrics}, rank)
                save_checkpoint(
                    run_dir,
                    model,
                    optimizer,
                    scheduler,
                    scaler,
                    state,
                    strategy=args.strategy,
                    rank=rank,
                    is_best=improved,
                )
                model.train()
            elif config["checkpoint_every_steps"] and state["global_step"] % config["checkpoint_every_steps"] == 0:
                save_checkpoint(
                    run_dir,
                    model,
                    optimizer,
                    scheduler,
                    scaler,
                    state,
                    strategy=args.strategy,
                    rank=rank,
                    is_best=False,
                )
            if reached_limit:
                write_log(run_dir, {"event": "stopped_at_max_steps", "global_step": state["global_step"]}, rank)
                return
    write_log(run_dir, {"event": "completed", "global_step": state["global_step"]}, rank)


def main() -> None:
    """Run preflight or training and release the distributed process group on exit."""
    args = create_parser().parse_args()
    if args.preflight:
        preflight(args)
        return
    try:
        run_training(args)
    finally:
        if distributed.is_initialized():
            distributed.destroy_process_group()
