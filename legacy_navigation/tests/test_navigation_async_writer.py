"""Validate asynchronous RGB-D ownership, durable recovery and atomic archive publication."""

from __future__ import annotations

import asyncio
import json
import os
import runpy
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
WRITER = runpy.run_path(str(SCRIPTS / "navigation_async_writer.py"))
ARCHIVE = runpy.run_path(str(SCRIPTS / "archive_navigation_spool.py"))
STORE = runpy.run_path(str(SCRIPTS / "navigation_batch_store.py"))
QUALITY = {"rgb_render_scale": 1, "rgb_downsample": "box", "rgb_reconstruction_sigma_px": 0}


def options(**overrides: object) -> dict:
    """Build small but bounded local test settings."""
    return {
        "encode_workers": 2,
        "max_inflight_frames": 2,
        "raw_buffer_bytes": 8 * 1024**2,
        "png_compress_level": 1,
        "checkpoint_frames": 2,
        "checkpoint_seconds": 0.05,
        "ssd_min_free_gib": 0,
        **overrides,
    }


def packet(index: int) -> tuple:
    """Create paired image and metadata sentinels with difficult depth boundary values."""
    rgb = np.full((480, 640, 4), 60 + index, dtype=np.uint8)
    depth = np.full((480, 640), 0.4 + index * 0.02, dtype=np.float32)
    depth[0, :8] = [np.nan, np.inf, 0, 0.199, 0.2, 8, 8.001, 1.2345]
    frame = {
        "index": index,
        "physics_step": index * 12,
        "time_s": index / 10,
        "position_m": [float(index), 0, 0],
        "orientation_wxyz": [1, 0, 0, 0],
    }
    name = f"frame_{index:06d}.png"
    sample = {
        "index": index,
        "time_s": index / 10,
        "rgb": f"rgb/{name}",
        "depth_mm": f"depth_mm/{name}",
        "target_category": "sink",
        "previous_applied_vw": [0, 0],
        "expert_action_vw": [0.1, 0],
        "action_source": "automatic_expert",
        "stop": False,
    }
    return rgb, depth, frame, sample


def validator(source: Path, count: int):
    """Use the production pose, PNG and learner-field validator on a known trace."""
    source.mkdir(exist_ok=True)
    states = np.zeros(((count - 1) * 12 + 1, 11))
    for index in range(count):
        states[index * 12, 2:9] = [index, 0, 0, 1, 0, 0, 0]
    np.savez(source / "trajectory.npz", states=states)
    return lambda output: STORE["validate_render"](output, source, np.arange(count) * 12)


async def finalize(writer, root: Path, count: int, episode: str = "task_000000_a00") -> Path:
    """Complete one test episode using real production QA."""
    validate = validator(root / "source", count)
    await writer.finalize_episode(
        episode,
        {"depth_unit": "uint16 millimeter PNG; invalid=0"},
        {"frames": count, "training_eligible": False},
        validate,
    )
    return writer.spool / "episodes" / episode


class AsyncWriterTests(unittest.IsolatedAsyncioTestCase):
    """Exercise failure-sensitive behavior rather than mirroring implementation details."""

    async def test_owned_buffers_ordered_metadata_and_depth_match_reference(self) -> None:
        """Reusing source arrays and completing workers out of order must preserve frame identity."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            writer = WRITER["AsyncFrameWriter"](root / "spool", options(), QUALITY)
            original = writer._encode

            def delayed(*args):
                time.sleep(0.03 if args[3]["index"] % 2 == 0 else 0)
                return original(*args)

            writer._encode = delayed
            try:
                await writer.prepare_episode("task_000000_a00", {"frames": 6})
                for index in range(6):
                    rgb, depth, frame, sample = packet(index)
                    await writer.submit("task_000000_a00", rgb, depth, frame, sample)
                    rgb.fill(255)
                    depth.fill(0)
                    frame["position_m"][0] = -999
                    sample["target_category"] = "wrong"
                output = await finalize(writer, root, 6)
                for index in range(6):
                    rgb, depth, _, _ = packet(index)
                    with Image.open(output / "rgb" / f"frame_{index:06d}.png") as image:
                        self.assertTrue(np.array_equal(np.array(image), rgb[..., :3]))
                    valid = np.isfinite(depth) & (depth >= 0.2) & (depth <= 8)
                    expected = np.zeros(depth.shape, dtype=np.uint16)
                    expected[valid] = np.rint(depth[valid] * 1000).astype(np.uint16)
                    with Image.open(output / "depth_mm" / f"frame_{index:06d}.png") as image:
                        self.assertEqual(np.array(image).dtype, np.uint16)
                        self.assertTrue(np.array_equal(np.array(image), expected))
                samples = [json.loads(line) for line in (output / "samples.jsonl").read_text().splitlines()]
                self.assertEqual([row["index"] for row in samples], list(range(6)))
                self.assertTrue(all(row["target_category"] == "sink" for row in samples))
                self.assertLessEqual(writer.peak_frames, 2)
                self.assertLessEqual(writer.peak_bytes, options()["raw_buffer_bytes"])
            finally:
                await writer.close()

    async def test_second_writer_cannot_modify_an_owned_spool(self) -> None:
        """Concurrent constructors must fail before touching the active writer's journal."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            first = WRITER["AsyncFrameWriter"](root, options(), QUALITY)
            try:
                with self.assertRaisesRegex(RuntimeError, "Another frame writer"):
                    WRITER["AsyncFrameWriter"](root, options(), QUALITY)
                await first.prepare_episode("task", {})
                await first.submit("task", *packet(0))
                await first.flush()
                self.assertEqual(first.frames_durable, 1)
            finally:
                await first.close()
            second = WRITER["AsyncFrameWriter"](root, options(), QUALITY)
            try:
                self.assertEqual(await second.prepare_episode("task", {}), {0})
            finally:
                await second.close()

    async def test_journal_initialization_failure_releases_ownership(self) -> None:
        """A failed SQLite open must not leave a lease preventing later recovery."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with patch("sqlite3.connect", side_effect=OSError("SSD unavailable")):
                with self.assertRaises(OSError):
                    WRITER["AsyncFrameWriter"](root, options(), QUALITY)
            writer = WRITER["AsyncFrameWriter"](root, options(), QUALITY)
            await writer.close()

    async def test_archive_only_retry_completes_a_pending_batch(self) -> None:
        """A later archive command must reconcile completion after the renderer has exited."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            spool = root / "spool"
            batch = root / "batch"
            batch.mkdir()
            writer = WRITER["AsyncFrameWriter"](spool, options(), QUALITY)
            await writer.prepare_episode("task_000000_a00", {})
            await writer.submit("task_000000_a00", *packet(0))
            await finalize(writer, root, 1)
            await writer.close()
            io = WRITER["IO"]
            io["write_json"](spool / "job.json", {"storage": {"min_free_gib": 0, "max_batch_gib": 1}})
            io["write_json"](spool / "producer_done.json", {"episodes": ["task_000000_a00"], "stopped": False})
            io["write_json"](spool / "run_finished.json", {})
            io["write_json"](spool / "status.json", {"phase": "archive_pending"})
            ARCHIVE["run_archive"](spool, batch, watch=False, cleanup=True)
            self.assertEqual(io["read_json"](spool / "status.json")["phase"], "phase_complete")
            self.assertEqual(io["read_json"](batch / "status.json")["phase"], "phase_complete")
            ARCHIVE["verify_commit"](batch / "renders/task_000000_a00")

    async def test_backpressure_is_bounded_and_releases_waiting_producer(self) -> None:
        """The third producer must wait until an owned slot becomes available."""
        with tempfile.TemporaryDirectory() as folder:
            writer = WRITER["AsyncFrameWriter"](Path(folder), options(), QUALITY)
            gate = threading.Event()
            encode = writer._encode

            def blocked(*args):
                gate.wait(3)
                return encode(*args)

            writer._encode = blocked
            try:
                await writer.prepare_episode("task", {})
                await writer.submit("task", *packet(0))
                await writer.submit("task", *packet(1))
                third = asyncio.create_task(writer.submit("task", *packet(2)))
                await asyncio.sleep(0.03)
                self.assertFalse(third.done())
                self.assertEqual(writer.inflight_frames, 2)
                gate.set()
                await asyncio.wait_for(third, 3)
                await writer.flush()
                self.assertEqual(writer.frames_durable, 3)
                self.assertLessEqual(writer.peak_frames, 2)
            finally:
                gate.set()
                await writer.close()

    async def test_reopen_preserves_good_frames_and_repairs_corruption(self) -> None:
        """A durable prefix survives STOP while a corrupt PNG invalidates only its own frame."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            writer = WRITER["AsyncFrameWriter"](root / "spool", options(), QUALITY)
            await writer.prepare_episode("task_000000_a00", {"frames": 3})
            for index in range(3):
                await writer.submit("task_000000_a00", *packet(index))
            await writer.close()
            first = root / "spool/episodes/task_000000_a00/rgb/frame_000000.png"
            timestamp = first.stat().st_mtime_ns
            (first.parent / "frame_000001.png").write_bytes(b"corrupt")
            writer = WRITER["AsyncFrameWriter"](root / "spool", options(), QUALITY)
            try:
                known = await writer.prepare_episode("task_000000_a00", {"frames": 3})
                self.assertEqual(known, {0, 2})
                await writer.submit("task_000000_a00", *packet(1))
                await finalize(writer, root, 3)
                self.assertEqual(first.stat().st_mtime_ns, timestamp)
                with self.assertRaisesRegex(ValueError, "Duplicate"):
                    await writer.submit("task_000000_a00", *packet(0))
                with self.assertRaisesRegex(RuntimeError, "immutable"):
                    await writer.prepare_episode("task_000000_a00", {"frames": 99})
            finally:
                await writer.close()

    async def test_byte_budget_blocks_before_frame_count_limit(self) -> None:
        """A large packet must consume bytes shared by queued and running encoders."""
        with tempfile.TemporaryDirectory() as folder:
            values = packet(0)
            byte_limit = values[0].nbytes + values[1].nbytes
            writer = WRITER["AsyncFrameWriter"](
                Path(folder), options(max_inflight_frames=32, raw_buffer_bytes=byte_limit), QUALITY
            )
            gate = threading.Event()
            encode = writer._encode

            def blocked(*args):
                gate.wait(3)
                return encode(*args)

            writer._encode = blocked
            try:
                await writer.prepare_episode("task", {})
                await writer.submit("task", *values)
                waiting = asyncio.create_task(writer.submit("task", *packet(1)))
                await asyncio.sleep(0.03)
                self.assertFalse(waiting.done())
                self.assertEqual(writer.inflight_bytes, byte_limit)
                gate.set()
                await asyncio.wait_for(waiting, 3)
                await writer.flush()
                self.assertEqual(writer.peak_bytes, byte_limit)
            finally:
                gate.set()
                await writer.close()

    async def test_qa_failure_cannot_publish_local_readiness(self) -> None:
        """Metadata validation must gate readiness even when all image files are durable."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            writer = WRITER["AsyncFrameWriter"](root / "spool", options(), QUALITY)
            try:
                await writer.prepare_episode("task_000000_a00", {})
                rgb, depth, frame, sample = packet(0)
                sample["world_map"] = "privileged"
                await writer.submit("task_000000_a00", rgb, depth, frame, sample)
                with self.assertRaisesRegex(RuntimeError, "Privileged"):
                    await finalize(writer, root, 1)
                self.assertFalse((writer.spool / "episodes/task_000000_a00/local_complete.json").exists())
            finally:
                await writer.close()

    async def test_process_exit_before_checkpoint_replays_only_unconfirmed_frame(self) -> None:
        """A real process exit must roll back its unconfirmed row without losing prior checkpoints."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            script = root / "crash.py"
            script.write_text(
                "import asyncio,runpy,os\nfrom pathlib import Path\n"
                f"t=runpy.run_path({str(Path(__file__))!r})\n"
                "async def main():\n"
                f" w=t['WRITER']['AsyncFrameWriter'](Path({str(root / 'spool')!r}),t['options'](checkpoint_frames=9999,checkpoint_seconds=9999),t['QUALITY'])\n"
                " await w.prepare_episode('task',{})\n await w.submit('task',*t['packet'](0))\n await w.flush()\n"
                " await w.submit('task',*t['packet'](1))\n await asyncio.gather(*list(w.pending))\n os._exit(17)\n"
                "asyncio.run(main())\n"
            )
            process = await asyncio.create_subprocess_exec(sys.executable, str(script))
            self.assertEqual(await process.wait(), 17)
            writer = WRITER["AsyncFrameWriter"](root / "spool", options(), QUALITY)
            try:
                self.assertEqual(await writer.prepare_episode("task", {}), {0})
                await writer.submit("task", *packet(1))
                await writer.flush()
                self.assertEqual(writer.frames_durable, 2)
            finally:
                await writer.close()

    async def test_background_error_prevents_ready_marker_and_propagates(self) -> None:
        """A disk reserve failure must be visible to the caller and never become a complete episode."""
        with tempfile.TemporaryDirectory() as folder:
            writer = WRITER["AsyncFrameWriter"](Path(folder), options(ssd_min_free_gib=10**9), QUALITY)
            await writer.prepare_episode("task", {})
            await writer.submit("task", *packet(0))
            with self.assertRaisesRegex(RuntimeError, "Background"):
                await writer.flush()
            self.assertFalse((Path(folder) / "episodes/task/local_complete.json").exists())
            with self.assertRaisesRegex(RuntimeError, "Background"):
                await writer.close()

    async def test_archive_failure_and_commit_receipt_recovery(self) -> None:
        """Interrupted NFS copying and a lost receipt must resume without rewriting committed PNGs."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            spool = root / "spool"
            batch = root / "batch"
            batch.mkdir()
            writer = WRITER["AsyncFrameWriter"](spool, options(), QUALITY)
            await writer.prepare_episode("task_000000_a00", {})
            for index in range(2):
                await writer.submit("task_000000_a00", *packet(index))
            output = await finalize(writer, root, 2)
            await writer.close()
            WRITER["IO"]["write_json"](spool / "job.json", {"storage": {"min_free_gib": 0, "max_batch_gib": 1}})
            with patch("shutil.copyfileobj", side_effect=OSError("network unavailable")):
                with self.assertRaises(OSError):
                    ARCHIVE["archive_episode"](spool, batch, output.name)
            self.assertFalse((batch / "renders" / output.name).exists())
            self.assertTrue((output / "local_complete.json").exists())
            original = ARCHIVE["IO"]["write_json"]

            def fail_receipt(path, value):
                if path.parent.name == "receipts":
                    raise OSError("exit after archive publication")
                original(path, value)

            with patch.dict(ARCHIVE["IO"], {"write_json": fail_receipt}):
                with self.assertRaises(OSError):
                    ARCHIVE["archive_episode"](spool, batch, output.name)
            final = batch / "renders" / output.name
            ARCHIVE["verify_commit"](final)
            png = final / "rgb/frame_000000.png"
            timestamp = png.stat().st_mtime_ns
            receipt = ARCHIVE["archive_episode"](spool, batch, output.name)
            self.assertEqual(receipt["frames"], 2)
            self.assertEqual(png.stat().st_mtime_ns, timestamp)
            self.assertFalse(output.exists())
            self.assertTrue((spool / "receipts" / f"{output.name}.json").exists())

    async def test_corrupt_archive_is_rejected_and_ssd_is_retained(self) -> None:
        """A matching marker cannot hide a changed destination artifact."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            spool = root / "spool"
            batch = root / "batch"
            batch.mkdir()
            writer = WRITER["AsyncFrameWriter"](spool, options(), QUALITY)
            await writer.prepare_episode("task_000000_a00", {})
            await writer.submit("task_000000_a00", *packet(0))
            output = await finalize(writer, root, 1)
            await writer.close()
            WRITER["IO"]["write_json"](spool / "job.json", {"storage": {"min_free_gib": 0, "max_batch_gib": 1}})
            ARCHIVE["archive_episode"](spool, batch, output.name, cleanup=False)
            (batch / "renders" / output.name / "rgb/frame_000000.png").write_bytes(b"broken")
            with self.assertRaisesRegex(RuntimeError, "checksum"):
                ARCHIVE["archive_episode"](spool, batch, output.name)
            self.assertTrue(output.exists())

    async def test_local_status_does_not_double_count_previous_archive_receipts(self) -> None:
        """A resumed batch must count each archived episode only once."""
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"NAV_CAPTURE_SPOOL_ROOT": folder}):
            root = Path(folder)
            batch = root / "missing_nfs_batch"
            spool = root / "spool"
            spool.mkdir()
            io = WRITER["IO"]
            io["register_spool"](batch, spool)
            io["write_json"](
                spool / "base_summary.json",
                {"rendered_episodes": 1, "rendered_frames": 3, "base_rendered_ids": ["old"]},
            )
            io["write_json"](spool / "status.json", {"phase": "rendering"})
            io["write_json"](spool / "receipts/old.json", {"frames": 3})
            io["write_json"](spool / "receipts/new.json", {"frames": 5})
            result = STORE["summarize_status"](batch)
            self.assertEqual(result["rendered_episodes"], 2)
            self.assertEqual(result["rendered_frames"], 8)
            self.assertFalse(batch.exists())


if __name__ == "__main__":
    unittest.main()
