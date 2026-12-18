"""Build tiny synchronized MP4/NPY exports for training integration tests."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np


def create_export(root: Path) -> None:
    """Write two training trajectories and deliberately uneven held-out shards."""
    index = []
    specifications = [("train", 24), ("train", 24), ("validation_same_layout", 9), ("test_same_layout", 7)]
    for episode_index, (split, frames) in enumerate(specifications):
        name = f"fixture_{episode_index:02d}"
        path = root / "episodes" / name
        path.mkdir(parents=True)
        rgb = np.full((frames, 64, 64, 3), 80, dtype=np.uint8)
        rgb[:, :, :, 0] = np.arange(frames, dtype=np.uint8)[:, None, None] * 5
        command = [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            "64x64",
            "-framerate",
            "10",
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "1",
            "-filter_threads",
            "1",
            "-pix_fmt",
            "yuv420p",
            "-g",
            "4",
            "-bf",
            "0",
            str(path / "rgb.mp4"),
        ]
        subprocess.run(command, input=rgb.tobytes(), check=True, capture_output=True)
        depth = np.full((frames, 64, 64), 1000, dtype="<u2")
        depth[:, :, :8] = 0
        np.save(path / "depth.npy", depth, allow_pickle=False)
        samples = [
            {
                "index": frame,
                "rgb_frame_index": frame,
                "depth_frame_index": frame,
                "time_s": frame / 10,
                "rgb": "rgb.mp4",
                "depth_mm": "depth.npy",
                "target_category": "sink",
                "previous_applied_vw": [0.1, 0.1],
                "expert_action_vw": [0.1, 0.2] if frame < frames - 1 else [0.0, 0.0],
                "stop": frame == frames - 1,
            }
            for frame in range(frames)
        ]
        (path / "samples.jsonl").write_text("".join(json.dumps(sample) + "\n" for sample in samples))
        metadata = {
            "id": name,
            "split": split,
            "frames": frames,
            "family_id": name,
            "training_eligible": True,
            "training_export": {"benchmark_only": False},
        }
        (path / "episode.json").write_text(json.dumps(metadata))
        # Invalid privileged data ensures the trainer cannot depend on ground-truth poses.
        (path / "privileged_frames.jsonl").write_text("THIS FILE MUST NEVER BE READ\n")
        marker = {
            "committed": True,
            "frames": frames,
            "benchmark_only": False,
            "file_sha256": {
                filename: hashlib.sha256((path / filename).read_bytes()).hexdigest()
                for filename in ("episode.json", "samples.jsonl")
            },
        }
        (path / "complete.json").write_text(json.dumps(marker))
        index.append(
            {
                "episode": name,
                "directory": f"episodes/{name}",
                "frames": frames,
                "split": split,
                "target_category": "sink",
                "complete_sha256": hashlib.sha256((path / "complete.json").read_bytes()).hexdigest(),
            }
        )
    (root / "index.json").write_text(json.dumps(index))
