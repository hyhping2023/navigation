"""Exercise the complete replay adapter, local STOP and archive process without a GPU."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import runpy
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
RUNTIME = runpy.run_path(str(SCRIPTS / "navigation_async_runtime.py"))
STORE = runpy.run_path(str(SCRIPTS / "navigation_batch_store.py"))
ARCHIVE = runpy.run_path(str(SCRIPTS / "archive_navigation_spool.py"))


class FakePrim:
    """Accept camera render-product settings in an offline fixture."""

    def GetPrim(self):
        return self

    def ApplyAPI(self, name):
        return None

    def GetAttribute(self, name):
        return self

    def Set(self, value):
        return None

    def GetSessionLayer(self):
        return None


class FakeWorker:
    """Expose deterministic camera arrays tied to the requested source pose."""

    def __init__(self, batch: Path, stop_after: int | None = None) -> None:
        self.folder = batch
        self.sensors = []
        self.prefixes = ["/World/env0"]
        self.config = {"base_path": "/World/Base", "camera_path": "/World/Camera"}
        self.quality = {"rgb_render_scale": 4, "rgb_downsample": "box", "rgb_reconstruction_sigma_px": 0.6}
        self.plan = {"camera_calibration": {"resolution_hw": [480, 640]}}
        self.stage = FakePrim()
        self.position = np.zeros(3)
        self.steps = 0
        self.stop_after = stop_after

    async def build_stage(self, *args, **kwargs):
        return 0

    def should_stop(self):
        return False

    def set_world_poses(self, *, positions, orientations):
        self.position = np.array(positions[0])

    async def step_async(self, **kwargs):
        self.steps += 1
        if self.stop_after is not None and self.steps >= self.stop_after:
            (self.io_control_path / "STOP").touch()
        await asyncio.sleep(0)

    def camera(self, camera, *, resolution, annotators):
        worker = self

        class Sensor:
            render_product = FakePrim()

            def get_data(self, name):
                value = float(worker.position[0])
                if name == "rgb":
                    return np.full((1920, 2560, 4), 80 + round(value), dtype=np.uint8), {}
                return np.full((480, 640), 1 + value / 10, dtype=np.float32), {}

        return Sensor()

    def capture(self):
        return {
            "Usd": SimpleNamespace(EditContext=lambda *args: contextlib.nullcontext()),
            "XformPrim": lambda *args, **kwargs: self,
            "CameraSensor": self.camera,
            "RtxCamera": lambda *args, **kwargs: None,
            "rep": SimpleNamespace(orchestrator=self),
            "as_numpy": np.asarray,
        }


def prepare_fixture(root: Path) -> Path:
    """Prepare a miniature signed physical trace and its frozen replay scripts."""
    batch = root / "batch"
    batch.mkdir()
    shutil.copytree(SCRIPTS, batch / "runtime_snapshot", ignore=shutil.ignore_patterns("__pycache__"))
    (batch / "assets").mkdir()
    episode = batch / "physics/n2/task_000000_a00"
    episode.mkdir(parents=True)
    states = np.zeros((49, 11))
    states[:, 0] = np.arange(49)
    states[:, 1] = np.arange(49) / 120
    states[:, 2] = np.arange(49) / 12
    states[:, 5] = 1
    np.savez(episode / "trajectory.npz", states=states)
    info = {
        "id": episode.name,
        "task": {"task_id": "task_000000", "family_id": "fixture", "split": "train", "target": {"name": "sink"}},
        "human_takeovers": 0,
    }
    io = RUNTIME["IO"]
    io["write_json"](episode / "episode.json", info)
    (episode / "control_sources.jsonl").write_text(
        "".join(json.dumps({"source": "automatic_expert"}) + "\n" for _ in range(13))
    )
    io["write_json"](
        episode / "qa.json", {"source_hashes": {"trajectory.npz": io["hash_file"](episode / "trajectory.npz")}}
    )
    io["write_json"](
        episode / "complete.json",
        {
            "task_id": "task_000000",
            "attempt_id": episode.name,
            "committed": True,
            "accepted": True,
            "outcome": "success",
            "qa_sha256": io["hash_file"](episode / "qa.json"),
        },
    )
    io["write_json"](
        batch / "manifest.json",
        {
            "task_count": 1,
            "training_eligible_after_qa": False,
            "environment": {"revision": "test"},
            "source_hashes": {
                "runtime_snapshot/navigation_io_utils.py": io["hash_file"](
                    batch / "runtime_snapshot/navigation_io_utils.py"
                )
            },
        },
    )
    io["write_json"](batch / "tasks.json", {})
    io["write_json"](batch / "status.json", {"phase": "prepared"})
    io["write_json"](
        batch / "batch_config.json",
        {
            "max_attempts": 2,
            "render": {"observation_hz": 10},
            "storage": {"min_free_gib": 0, "max_batch_gib": 1},
            "io": {
                "mode": "async_ssd",
                "spool_root": str(root / "spools"),
                "ssd_min_free_gib": 0,
                "ssd_high_gib": 0.5,
                "ssd_low_gib": 0.25,
                "max_inflight_frames": 2,
                "raw_buffer_bytes": 64 * 1024**2,
                "encode_workers": 2,
                "checkpoint_frames": 2,
                "checkpoint_seconds": 0.05,
                "archive_wait_seconds": 15,
            },
        },
    )
    return batch


class AsyncRuntimeTests(unittest.IsolatedAsyncioTestCase):
    """Verify the actual adapter calls and standalone stdlib archiver together."""

    async def finish_archiver(self, worker: FakeWorker) -> None:
        """Wait for the child to release its lease before another resume."""
        RUNTIME["IO"]["write_json"](worker.io_control_path / "run_finished.json", {})
        await asyncio.wait_for(asyncio.to_thread(worker.archive_process.wait), 10)
        self.assertEqual(worker.archive_process.returncode, 0, (worker.io_control_path / "archive.log").read_text())

    async def test_stop_resume_real_adapter_preserves_prefix_and_publishes_once(self) -> None:
        """A partial replay must resume from durable frames and preserve source labels."""
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"NAV_CAPTURE_SPOOL_ROOT": folder}):
            root = Path(folder)
            batch = prepare_fixture(root)
            worker = FakeWorker(batch, stop_after=4)
            first = await RUNTIME["render_pending_async"](worker, STORE, worker.capture(), batch)
            self.assertEqual(first["frames_written"], 2)
            spool = worker.io_control_path
            self.assertEqual(
                json.loads((batch / "io_registry.json").read_text())["manifest_sha256"],
                RUNTIME["IO"]["hash_file"](batch / "manifest.json"),
            )
            self.assertEqual(
                json.loads((spool / "job.json").read_text())["manifest_sha256"],
                RUNTIME["IO"]["hash_file"](batch / "manifest.json"),
            )
            path = spool / "episodes/task_000000_a00/rgb/frame_000000.png"
            digest = RUNTIME["IO"]["hash_file"](path)
            timestamp = path.stat().st_mtime_ns
            self.assertFalse(list((batch / "renders").glob("*/complete.json")))
            await self.finish_archiver(worker)
            (spool / "STOP").unlink()
            worker = FakeWorker(batch)
            second = await RUNTIME["render_pending_async"](worker, STORE, worker.capture(), batch)
            self.assertEqual(second["frames_written"], 3)
            self.assertFalse(second["archive_pending"])
            await self.finish_archiver(worker)
            final = batch / "renders/task_000000_a00"
            ARCHIVE["verify_commit"](final)
            self.assertEqual(RUNTIME["IO"]["hash_file"](final / "rgb/frame_000000.png"), digest)
            samples = [json.loads(line) for line in (final / "samples.jsonl").read_text().splitlines()]
            self.assertEqual([row["index"] for row in samples], list(range(5)))
            self.assertTrue(samples[-1]["stop"])
            self.assertEqual(STORE["summarize_status"](batch)["rendered_frames"], 5)
            self.assertEqual(STORE["summarize_status"](batch)["rendered_episodes"], 1)
            for index in range(5):
                with Image.open(final / "rgb" / f"frame_{index:06d}.png") as im:
                    self.assertTrue(np.all(np.array(im) == 80 + index))
                with Image.open(final / "depth_mm" / f"frame_{index:06d}.png") as im:
                    self.assertTrue(np.all(np.array(im) == 1000 + index * 100))

    async def test_archive_pending_resume_does_not_rerender_ready_ssd_episode(self) -> None:
        """An archiver claiming a ready episode cannot race recovery into duplicate rendering."""
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"NAV_CAPTURE_SPOOL_ROOT": folder}):
            root = Path(folder)
            batch = prepare_fixture(root)
            config = json.loads((batch / "batch_config.json").read_text())
            config["io"]["archive_wait_seconds"] = 0.2
            RUNTIME["IO"]["write_json"](batch / "batch_config.json", config)
            (batch / "renders").write_text("Simulated archive outage")
            worker = FakeWorker(batch)
            first = await RUNTIME["render_pending_async"](worker, STORE, worker.capture(), batch)
            self.assertTrue(first["archive_pending"])
            self.assertEqual(first["frames_written"], 5)
            spool = worker.io_control_path
            self.assertTrue((spool / "episodes/task_000000_a00/local_complete.json").exists())
            (spool / "ARCHIVE_STOP").touch()
            await self.finish_archiver(worker)
            (batch / "renders").unlink()
            config["io"]["archive_wait_seconds"] = 15
            RUNTIME["IO"]["write_json"](batch / "batch_config.json", config)
            original = RUNTIME["WRITER"]["AsyncFrameWriter"].prepare_episode

            async def delayed_prepare(writer, *args):
                await asyncio.sleep(1.5)
                return await original(writer, *args)

            worker = FakeWorker(batch)
            with patch.object(RUNTIME["WRITER"]["AsyncFrameWriter"], "prepare_episode", delayed_prepare):
                second = await RUNTIME["render_pending_async"](worker, STORE, worker.capture(), batch)
            self.assertEqual(second["frames_written"], 0)
            self.assertFalse(second["archive_pending"])
            await self.finish_archiver(worker)
            ARCHIVE["verify_commit"](batch / "renders/task_000000_a00")

    async def test_ssd_high_water_pauses_until_low_water_without_losing_frames(self) -> None:
        """Disk backpressure must resume with every planned frame still present."""
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"NAV_CAPTURE_SPOOL_ROOT": folder}):
            root = Path(folder)
            batch = prepare_fixture(root)
            worker = FakeWorker(batch)
            calls = 0

            def usage(path):
                nonlocal calls
                calls += 1
                return 1024**3 if calls < 3 else 0

            with patch.dict(RUNTIME["IO"], {"folder_bytes": usage}):
                result = await RUNTIME["render_pending_async"](worker, STORE, worker.capture(), batch)
            self.assertGreaterEqual(result["stage_timings"]["backpressure_s"], 0.25)
            self.assertEqual(result["frames_written"], 5)
            await self.finish_archiver(worker)
            ARCHIVE["verify_commit"](batch / "renders/task_000000_a00")

    async def test_stop_while_ssd_is_full_drains_without_deadlock(self) -> None:
        """A full spool must still accept local STOP and avoid a false completion."""
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"NAV_CAPTURE_SPOOL_ROOT": folder}):
            root = Path(folder)
            batch = prepare_fixture(root)
            worker = FakeWorker(batch)
            with patch.dict(RUNTIME["IO"], {"folder_bytes": lambda path: 1024**3}):
                task = asyncio.create_task(RUNTIME["render_pending_async"](worker, STORE, worker.capture(), batch))
                for _ in range(100):
                    if hasattr(worker, "io_control_path"):
                        path = worker.io_control_path / "status.json"
                        if path.exists() and json.loads(path.read_text()).get("phase") == "ssd_backpressure":
                            other = FakeWorker(batch)
                            with self.assertRaisesRegex(RuntimeError, "Another renderer"):
                                await RUNTIME["render_pending_async"](other, STORE, other.capture(), batch)
                            (worker.io_control_path / "STOP").touch()
                            break
                    await asyncio.sleep(0.02)
                result = await asyncio.wait_for(task, 5)
            self.assertEqual(result["frames_written"], 0)
            self.assertEqual(result["writer"]["inflight_frames"], 0)
            self.assertTrue(result["archive_pending"])
            await self.finish_archiver(worker)

    async def test_bad_sensor_output_propagates_and_stops_archive_child(self) -> None:
        """A failed background encoder must release the renderer and its daemon lifecycle."""
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"NAV_CAPTURE_SPOOL_ROOT": folder}):
            root = Path(folder)
            batch = prepare_fixture(root)
            worker = FakeWorker(batch)
            capture = worker.capture()
            camera = capture["CameraSensor"]

            def invalid_camera(*args, **kwargs):
                sensor = camera(*args, **kwargs)
                get = sensor.get_data
                sensor.get_data = lambda name: (
                    (np.zeros((480, 640), dtype=np.float32), {}) if name == "distance_to_image_plane" else get(name)
                )
                return sensor

            capture["CameraSensor"] = invalid_camera
            with self.assertRaisesRegex(RuntimeError, "Background"):
                await RUNTIME["render_pending_async"](worker, STORE, capture, batch)
            self.assertTrue((worker.io_control_path / "ARCHIVE_STOP").exists())
            self.assertFalse(list((batch / "renders").glob("*/complete.json")))
            await self.finish_archiver(worker)


if __name__ == "__main__":
    unittest.main()
