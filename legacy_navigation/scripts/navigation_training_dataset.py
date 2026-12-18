"""Read synchronized navigation video clips and memory-mapped millimeter depth."""

from __future__ import annotations

import json
import os
from collections import OrderedDict
from pathlib import Path

import decord
import numpy as np


class NavigationClipReader:
    """Keep a bounded process-local cache of Decord readers and depth mappings.

    Args:
        root: Completed training export containing ``index.json``.
        cache_episodes: Maximum open episode readers in this process.
        decoder_threads: CPU decoder threads per open video; start with one.
    """

    def __init__(self, root: Path, *, cache_episodes: int = 4, decoder_threads: int = 1) -> None:
        if cache_episodes < 1 or decoder_threads < 1:
            raise ValueError("Reader cache and thread limits must be positive")
        self.root = Path(root)
        self.index = {row["episode"]: row for row in json.loads((self.root / "index.json").read_text())}
        self.cache_episodes = cache_episodes
        self.decoder_threads = decoder_threads
        self._pid = os.getpid()
        self._readers = OrderedDict()

    def _open_episode(self, episode: str) -> tuple:
        if os.getpid() != self._pid:
            self._readers = OrderedDict()
            self._pid = os.getpid()
        if episode not in self.index:
            raise KeyError(episode)
        if episode not in self._readers:
            row = self.index[episode]
            path = self.root / row["directory"]
            if not (path / "complete.json").is_file():
                raise ValueError("Episode lacks its completion marker")
            video = decord.VideoReader(str(path / "rgb.mp4"), ctx=decord.cpu(0), num_threads=self.decoder_threads)
            depth = np.load(path / "depth.npy", mmap_mode="r", allow_pickle=False)
            samples = [json.loads(line) for line in (path / "samples.jsonl").read_text().splitlines()]
            if len(video) != row["frames"] or depth.shape[0] != len(video) or len(samples) != len(video):
                raise ValueError("Video, depth, metadata and index counts disagree")
            self._readers[episode] = (video, depth, samples)
            while len(self._readers) > self.cache_episodes:
                self._readers.popitem(last=False)
        self._readers.move_to_end(episode)
        return self._readers[episode]

    def read_frames(self, episode: str, indices: list[int]) -> dict:
        """Return arbitrary or repeated aligned frames without exposing privileged state."""
        if not indices:
            raise ValueError("Frame indices cannot be empty")
        video, depth, samples = self._open_episode(episode)
        if any(not isinstance(index, int) or index < 0 or index >= len(video) for index in indices):
            raise IndexError("Frame index outside episode")
        rows = [samples[index] for index in indices]
        return {
            "rgb": video.get_batch(indices).asnumpy(),
            "depth_mm": np.asarray(depth[indices]),
            "time_s": np.asarray([row["time_s"] for row in rows], dtype=np.float64),
            "expert_action_vw": np.asarray([row["expert_action_vw"] for row in rows], dtype=np.float32),
            "previous_applied_vw": np.asarray([row["previous_applied_vw"] for row in rows], dtype=np.float32),
            "stop": np.asarray([row["stop"] for row in rows], dtype=bool),
            "target_category": rows[0]["target_category"],
            "frame_index": np.asarray(indices, dtype=np.int64),
        }

    def read_clip(self, episode: str, start: int, length: int = 16, stride: int = 1) -> dict:
        """Read a temporal clip in one batch decoder call."""
        if length < 1 or stride < 1:
            raise ValueError("Clip length and stride must be positive")
        return self.read_frames(episode, list(range(start, start + length * stride, stride)))

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_readers"] = OrderedDict()
        return state
