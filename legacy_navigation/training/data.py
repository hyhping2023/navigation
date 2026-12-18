"""Load aligned MP4/NPY clips with episode-family split isolation."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional
from torch.utils.data import Dataset, DistributedSampler, Sampler

from scripts.navigation_training_dataset import NavigationClipReader

DEFAULT_DATA_ROOT = (
    "/data2/share/huangyehua/Kitchen-FYP-Data/l1_navigation_rgbd_v1/"
    "training_exports/hybrid_random200_20261017_mp4_depth_v1"
)
CATEGORIES = ("sink", "stove", "fridge", "toaster", "microwave")
SPLITS = ("train", "validation_same_layout", "test_same_layout")


def read_manifest(root: Path) -> tuple[list[dict], dict]:
    """Check committed episodes, labels and family splits without reading privileged state."""
    root = root.resolve()
    raw = (root / "index.json").read_bytes()
    rows = json.loads(raw)
    if not isinstance(rows, list) or not rows:
        raise ValueError("Dataset index must be a nonempty list")
    seen, families, counts = set(), {}, Counter()
    digest = hashlib.sha256(raw)
    stop_count, train_frames = 0, 0
    action_max = np.zeros(2)
    for row in rows:
        name, split = row["episode"], row["split"]
        path = (root / row["directory"]).resolve()
        if not path.is_relative_to(root) or path == root:
            raise ValueError("Episode path escapes the data root")
        if name in seen or split not in SPLITS or row["frames"] < 1:
            raise ValueError("Duplicate episode, invalid split or empty episode")
        seen.add(name)
        for filename in ("rgb.mp4", "depth.npy", "samples.jsonl", "complete.json", "episode.json"):
            if not (path / filename).is_file():
                raise ValueError(f"Missing committed episode file: {path / filename}")
        marker = (path / "complete.json").read_bytes()
        if hashlib.sha256(marker).hexdigest() != row["complete_sha256"]:
            raise ValueError(f"Completion marker mismatch: {name}")
        commit = json.loads(marker)
        if not commit.get("committed") or commit.get("benchmark_only") or commit.get("frames") != row["frames"]:
            raise ValueError(f"Invalid completion marker: {name}")
        metadata_raw = (path / "episode.json").read_bytes()
        metadata = json.loads(metadata_raw)
        if metadata["split"] != split or metadata["frames"] != row["frames"]:
            raise ValueError(f"Episode metadata disagrees with the index: {name}")
        if not metadata.get("training_eligible") or metadata.get("training_export", {}).get("benchmark_only"):
            raise ValueError(f"Episode is not eligible for training: {name}")
        family = metadata["family_id"]
        if family in families and families[family] != split:
            raise ValueError(f"Episode family leaks across splits: {family}")
        families[family] = split
        labels_raw = (path / "samples.jsonl").read_bytes()
        for filename, payload in (("episode.json", metadata_raw), ("samples.jsonl", labels_raw)):
            if hashlib.sha256(payload).hexdigest() != commit["file_sha256"][filename]:
                raise ValueError(f"Metadata checksum mismatch: {name}/{filename}")
        labels = [json.loads(line) for line in labels_raw.splitlines()]
        if len(labels) != row["frames"] or row["target_category"] not in CATEGORIES:
            raise ValueError(f"Invalid frame count or target category: {name}")
        for index, sample in enumerate(labels):
            if (
                sample["index"] != index
                or sample["rgb_frame_index"] != index
                or sample["depth_frame_index"] != index
                or sample["target_category"] != row["target_category"]
            ):
                raise ValueError(f"Unaligned observations and actions: {name}/{index}")
            action = np.asarray(sample["expert_action_vw"], dtype=np.float64)
            previous = np.asarray(sample["previous_applied_vw"], dtype=np.float64)
            if action.shape != (2,) or previous.shape != (2,) or not np.isfinite([action, previous]).all():
                raise ValueError(f"Invalid action: {name}/{index}")
            if split == "train":
                action_max = np.maximum(action_max, np.abs(action))
                stop_count += bool(sample["stop"])
                train_frames += 1
        for payload in (marker, metadata_raw, labels_raw):
            digest.update(payload)
        counts[split] += 1
    if any(counts[split] == 0 for split in SPLITS):
        raise ValueError("The export must retain train, validation and test episode splits")
    if stop_count == 0:
        raise ValueError("Training split has no positive stop examples")
    return rows, {
        "fingerprint": digest.hexdigest(),
        "episodes": dict(counts),
        "frames": {split: sum(row["frames"] for row in rows if row["split"] == split) for split in SPLITS},
        "train_action_abs_max": action_max.tolist(),
        "train_stop_positives": stop_count,
        "stop_positive_weight": min(200.0, (train_frames - stop_count) / stop_count),
        "categories": list(CATEGORIES),
        "payload_hashes_rechecked": False,
    }


@dataclass(frozen=True)
class ClipWindow:
    """A context window and the first global frame contributing to its loss."""

    episode: str
    start: int
    frames: int
    score_from: int


def build_windows(rows: list[dict], *, length: int, burn_in: int, stride: int, training: bool) -> list[ClipWindow]:
    """Include terminal frames and score every evaluation frame exactly once."""
    if length < 2 or not 0 <= burn_in < length or not 1 <= stride <= length - burn_in:
        raise ValueError("Require length >= 2, burn_in < length and stride <= length - burn_in")
    windows = []
    for row in rows:
        frames = row["frames"]
        last = max(0, frames - length)
        step = stride if training else length - burn_in
        starts = sorted(set([*range(0, last + 1, step), last]))
        covered = 0
        for start in starts:
            score_from = min(start + burn_in, frames - 1) if training and start else covered
            windows.append(ClipWindow(row["episode"], start, frames, score_from))
            covered = min(frames, start + length)
    return windows


class NavigationDataset(Dataset):
    """Resize clips on CPU while retaining compact RGB and millimeter depth tensors.

    Args:
        root: Export directory read directly; no dataset copying or rewriting.
        rows: Manifest entries for exactly one split.
        config: Validated training configuration.
        training: Enable deterministic clip-consistent photometric augmentation.
    """

    def __init__(self, root: Path, rows: list[dict], config: dict, *, training: bool) -> None:
        self.reader = NavigationClipReader(root, cache_episodes=config["reader_cache"], decoder_threads=1)
        self.config = config
        self.training = training
        self.windows = build_windows(
            rows,
            length=config["clip_length"],
            burn_in=config["burn_in"],
            stride=config["train_stride"],
            training=training,
        )

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, key: int | tuple[int, int]) -> dict[str, torch.Tensor]:
        epoch, index = key if isinstance(key, tuple) else (0, key)
        window = self.windows[index]
        length = self.config["clip_length"]
        indices = [min(window.frames - 1, window.start + offset) for offset in range(length)]
        clip = self.reader.read_frames(window.episode, indices)
        size = (self.config["image_size"],) * 2
        rgb = torch.from_numpy(clip["rgb"]).permute(0, 3, 1, 2).float()
        rgb = functional.interpolate(rgb, size=size, mode="bilinear", align_corners=False, antialias=True)
        generator = torch.Generator().manual_seed(self.config["seed"] + epoch * 1_000_003 + index)
        previous = torch.from_numpy(clip["previous_applied_vw"])
        if self.training:
            brightness = 0.9 + 0.2 * torch.rand((), generator=generator)
            contrast = 0.9 + 0.2 * torch.rand((), generator=generator)
            rgb = ((rgb - 127.5) * contrast + 127.5) * brightness
            if torch.rand((), generator=generator) < self.config["previous_action_dropout"]:
                previous = torch.zeros_like(previous)
        depth = torch.from_numpy(clip["depth_mm"].astype(np.float32)).unsqueeze(1)
        depth = functional.interpolate(depth, size=size, mode="nearest").to(torch.uint16)
        frame_ids = torch.arange(window.start, window.start + length)
        mask = (frame_ids >= window.score_from) & (frame_ids < window.frames)
        return {
            "rgb": rgb.clamp(0, 255).round().to(torch.uint8),
            "depth_mm": depth,
            "previous_action": previous,
            "target": torch.tensor(CATEGORIES.index(clip["target_category"]), dtype=torch.long),
            "action": torch.from_numpy(clip["expert_action_vw"]),
            "stop": torch.from_numpy(clip["stop"]).float(),
            "mask": mask,
        }


class EpochDistributedSampler(DistributedSampler):
    """Send epoch in every sample key so persistent workers reproduce augmentations."""

    def __iter__(self) -> Iterator[tuple[int, int]]:
        return iter((self.epoch, index) for index in super().__iter__())


class EvaluationSampler(Sampler):
    """Shard evaluation without padding or duplicating examples across ranks."""

    def __init__(self, size: int, rank: int, world_size: int) -> None:
        self.indices = range(rank, size, world_size)

    def __iter__(self) -> Iterator[int]:
        return iter(self.indices)

    def __len__(self) -> int:
        return len(self.indices)


def initialize_worker(worker_id: int) -> None:
    """Limit each data worker to one CPU compute thread; Decord is also single-threaded."""
    torch.set_num_threads(1)
