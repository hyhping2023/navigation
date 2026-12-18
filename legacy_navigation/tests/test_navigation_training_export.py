"""Check frame alignment, exact depth, codec compatibility and export recovery."""

from __future__ import annotations

import hashlib
import json
import pickle
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if not SCRIPTS.exists():
    SCRIPTS = Path(__file__).parent
sys.path.insert(0, str(SCRIPTS))

from export_navigation_training import convert_episode, load_source, verify_commit
from navigation_io_utils import hash_file, write_json
from navigation_training_dataset import NavigationClipReader


class TrainingExportTests(unittest.TestCase):
    """Exercise data-sensitive behavior against real H.264 and independent decoders."""

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.source = self.root / "source" / "task_000000_a00"
        self.output = self.root / "output"
        self.frames = 35
        self.options = {
            "preset": "veryfast",
            "crf": 16,
            "gop": 16,
            "encoder_threads": 1,
            "minimum_psnr_db": 30.0,
            "maximum_rgb_mae": 3.0,
        }
        self.expected = []
        samples, privileged = [], []
        yy, xx = np.indices((32, 64))
        for index in range(self.frames):
            rgb = np.stack(
                [(xx * 3 + index * 3) % 255, (yy * 3 + index * 2) % 255, np.full(xx.shape, index * 5)], axis=-1
            ).astype(np.uint8)
            depth = (200 + xx * 111 + yy * 30 + index).astype(np.uint16)
            depth[0, :4] = [0, 200, 8000, 65535]
            self.expected.append(depth)
            for modality, array in [("rgb", rgb), ("depth_mm", depth)]:
                path = self.source / modality / f"frame_{index:06d}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(array).save(path)
            samples.append(
                {
                    "index": index,
                    "time_s": index / 10,
                    "rgb": f"rgb/frame_{index:06d}.png",
                    "depth_mm": f"depth_mm/frame_{index:06d}.png",
                    "target_category": "sink",
                    "expert_action_vw": [0.1, index / 100],
                    "previous_applied_vw": [0.1, max(0, index - 1) / 100],
                    "stop": index == self.frames - 1,
                }
            )
            privileged.append(
                {"index": index, "time_s": index / 10, "physics_step": index * 12, "position_m": [index / 10, 0, 0]}
            )
        for filename, values in [("samples.jsonl", samples), ("privileged_frames.jsonl", privileged)]:
            (self.source / filename).write_text("".join(json.dumps(row) + "\n" for row in values))
        write_json(self.source / "calibration.json", {"observation_hz": 10, "resolution_hw": [32, 64]})
        write_json(self.source / "episode.json", {"split": "train", "training_eligible": True, "frames": self.frames})
        self.refresh_marker()
        self.job = {
            "source": str(self.source),
            "output": str(self.output),
            "spool": str(self.root / "spool"),
            "options": self.options,
            "ffmpeg": imageio_ffmpeg.get_ffmpeg_exe(),
        }

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def refresh_marker(self) -> None:
        hashes = {
            str(p.relative_to(self.source)): hash_file(p)
            for p in self.source.rglob("*")
            if p.is_file() and p.name != "complete.json"
        }
        write_json(self.source / "complete.json", {"committed": True, "frames": self.frames, "source_hashes": hashes})

    def test_real_codec_depth_labels_random_reader_and_resume(self) -> None:
        """All frames remain indexed and depth, stop and command labels stay exact."""
        result = convert_episode(self.job)
        episode = self.output / "episodes" / self.source.name
        depth = np.load(episode / "depth.npy", mmap_mode="r", allow_pickle=False)
        np.testing.assert_array_equal(depth, np.stack(self.expected))
        self.assertEqual(depth.dtype, np.uint16)
        self.assertEqual(result["validation"]["decord_full_decode_frames"], self.frames)
        self.assertEqual(result["validation"]["keyframes"], [0, 16, 32])
        write_json(
            self.output / "index.json",
            [
                {
                    "episode": self.source.name,
                    "directory": f"episodes/{self.source.name}",
                    "frames": self.frames,
                    "split": "train",
                }
            ],
        )
        reader = NavigationClipReader(self.output, cache_episodes=1)
        indices = [34, 0, 16, 16, 2]
        data = reader.read_frames(self.source.name, indices)
        np.testing.assert_array_equal(data["depth_mm"], np.stack(self.expected)[indices])
        np.testing.assert_array_equal(data["stop"], [True, False, False, False, False])
        np.testing.assert_allclose(data["expert_action_vw"][:, 1], np.asarray(indices) / 100)
        self.assertNotIn("position_m", data)
        self.assertEqual(reader.read_clip(self.source.name, 0)["rgb"].shape, (16, 32, 64, 3))
        restored = pickle.loads(pickle.dumps(reader))
        self.assertEqual(len(restored._readers), 0)
        self.assertEqual(restored.read_clip(self.source.name, 0)["depth_mm"].shape, (16, 32, 64))
        with self.assertRaises(IndexError):
            reader.read_clip(self.source.name, 30)
        before = {p.name: p.stat().st_mtime_ns for p in episode.iterdir()}
        self.assertTrue(convert_episode(self.job)["reused"])
        self.assertEqual(before, {p.name: p.stat().st_mtime_ns for p in episode.iterdir()})

    def test_corrupted_source_refuses_publication(self) -> None:
        """A source PNG modified after production commit must never become training input."""
        (self.source / "rgb/frame_000003.png").write_bytes(b"corrupted")
        with self.assertRaisesRegex(ValueError, "Source checksum"):
            convert_episode(self.job)
        self.assertFalse((self.output / "episodes" / self.source.name).exists())

    def test_metadata_cadence_mismatch_is_rejected(self) -> None:
        """An apparently committed but misaligned source must fail before encoding."""
        path = self.source / "samples.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[1]["time_s"] += 0.1
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        self.refresh_marker()
        with self.assertRaisesRegex(ValueError, "timestamp"):
            load_source(self.source)

    def test_source_path_traversal_is_rejected(self) -> None:
        """Canonical frame-name checks must reject escaping paths before image access."""
        path = self.source / "samples.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0]["rgb"] = "../outside.png"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        self.refresh_marker()
        with self.assertRaisesRegex(ValueError, "Unexpected source image path"):
            load_source(self.source)

    def test_changed_export_is_not_silently_overwritten(self) -> None:
        """Resume must reject damage behind an existing final completion marker."""
        convert_episode(self.job)
        episode = self.output / "episodes" / self.source.name
        with (episode / "depth.npy").open("r+b") as stream:
            stream.seek(-2, 2)
            stream.write(b"xx")
        with self.assertRaisesRegex(ValueError, "Export checksum"):
            verify_commit(episode)
        with self.assertRaisesRegex(ValueError, "Export checksum"):
            convert_episode(self.job)

    def test_changed_codec_settings_require_new_export(self) -> None:
        """A different codec configuration cannot silently reuse an old result."""
        convert_episode(self.job)
        job = {**self.job, "options": {**self.options, "crf": 18}}
        with self.assertRaisesRegex(ValueError, "Conflicting export"):
            convert_episode(job)

    def test_quality_gate_blocks_publication(self) -> None:
        """An encode that violates the declared RGB quality threshold remains uncommitted."""
        job = {**self.job, "options": {**self.options, "minimum_psnr_db": 1000}}
        with self.assertRaisesRegex(ValueError, "RGB quality gate"):
            convert_episode(job)
        self.assertFalse((self.output / "episodes" / self.source.name).exists())

    def test_benchmark_exclusion_and_lost_ssd_cache_recovery(self) -> None:
        """Partial timing exports stay excluded and a lost cache rebuilds from the verified commit."""
        job = {**self.job, "limit": 20, "keep_local": True}
        convert_episode(job)
        remote = self.output / "episodes" / self.source.name
        local = self.root / "spool/cache/episodes" / self.source.name
        self.assertTrue(read_json_for_test(remote / "complete.json")["benchmark_only"])
        self.assertFalse(read_json_for_test(remote / "episode.json")["training_eligible"])
        self.assertEqual(np.load(local / "depth.npy").shape[0], 20)
        shared_before = {p.name: p.stat().st_mtime_ns for p in remote.iterdir()}
        shutil.rmtree(local)
        self.assertTrue(convert_episode(job)["reused"])
        self.assertEqual(verify_commit(remote), verify_commit(local))
        self.assertEqual(shared_before, {p.name: p.stat().st_mtime_ns for p in remote.iterdir()})


def read_json_for_test(path: Path) -> dict:
    """Read a small fixture document."""
    return json.loads(path.read_text())


if __name__ == "__main__":
    unittest.main()
