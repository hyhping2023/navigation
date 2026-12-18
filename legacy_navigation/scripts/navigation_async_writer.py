"""Encode owned RGB-D frame packets on bounded workers and checkpoint to local SSD."""

from __future__ import annotations

import asyncio
import copy
import fcntl
import json
import os
import runpy
import shutil
import sqlite3
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

IO = runpy.run_path(str(Path(__file__).with_name("navigation_io_utils.py")))
QUALITY = runpy.run_path(str(Path(__file__).with_name("rgb_capture_quality.py")))


class AsyncFrameWriter:
    """Own bounded frame buffers until background encoding and SSD writes finish.

    Args:
        spool: Host-local persistent working directory.
        options: Buffer, worker, durability, compression and free-space limits.
        quality: Frozen spatial RGB reconstruction parameters.
    """

    def __init__(self, spool: Path, options: dict, quality: dict) -> None:
        asyncio.get_running_loop()
        self.spool = Path(spool)
        self.options = options
        self.quality = copy.deepcopy(quality)
        self.spool.mkdir(parents=True, exist_ok=True)
        self.max_frames = int(options.get("max_inflight_frames", 32))
        self.max_bytes = int(options.get("raw_buffer_bytes", 1024**3))
        self.compression = int(options.get("png_compress_level", 1))
        self.workers = int(options.get("encode_workers", 4))
        if min(self.max_frames, self.max_bytes, self.workers) <= 0 or not 0 <= self.compression <= 9:
            raise ValueError("Invalid asynchronous buffer or encoder options")
        self.lease = (self.spool / ".writer.lock").open("a+")
        try:
            fcntl.flock(self.lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            self.lease.close()
            raise RuntimeError("Another frame writer owns this SSD spool") from error
        self.pool = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="nav-png")
        self.journal_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="nav-journal")
        self.finish_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="nav-qa")
        self.condition = asyncio.Condition()
        self.pending: dict[asyncio.Task, str] = {}
        self.scheduled: set[tuple[str, int]] = set()
        self.known: dict[str, set[int]] = {}
        self.error: BaseException | None = None
        self.closed = False
        self.inflight_bytes = self.inflight_frames = 0
        self.peak_bytes = self.peak_frames = 0
        self.frames_submitted = self.frames_durable = 0
        self.timings: dict[str, list[float]] = {}
        self.metrics_lock = threading.Lock()
        try:
            self.db = sqlite3.connect(self.spool / "frames.sqlite", check_same_thread=False)
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("PRAGMA synchronous=FULL")
            self.db.execute("CREATE TABLE IF NOT EXISTS episodes (name TEXT PRIMARY KEY, signature TEXT NOT NULL)")
            self.db.execute(
                "CREATE TABLE IF NOT EXISTS frames (episode TEXT, idx INTEGER, frame TEXT, sample TEXT, hashes TEXT, "
                "PRIMARY KEY (episode, idx))"
            )
            self.db.commit()
            self.frames_durable = self.db.execute("SELECT count(*) FROM frames").fetchone()[0]
        except BaseException:
            if hasattr(self, "db"):
                self.db.close()
            self.pool.shutdown(wait=True)
            self.finish_pool.shutdown(wait=True)
            self.journal_pool.shutdown(wait=True)
            self.lease.close()
            raise
        self.unsynced: list[Path] = []
        self.unsynced_rows = 0
        self.last_checkpoint = time.monotonic()
        self.checkpoint_task = asyncio.create_task(self._checkpoint_loop())

    def _time(self, name: str, seconds: float) -> None:
        with self.metrics_lock:
            self.timings.setdefault(name, []).append(seconds)

    async def _journal(self, function: Callable, *args: object) -> object:
        return await asyncio.get_running_loop().run_in_executor(self.journal_pool, function, *args)

    def _raise_error(self) -> None:
        if self.error is not None:
            raise RuntimeError("Background RGB-D writer failed") from self.error
        if self.closed:
            raise RuntimeError("RGB-D writer is closed")

    async def prepare_episode(self, episode: str, signature: dict) -> set[int]:
        """Recover verified frame indices or reject a different immutable render job."""
        self._raise_error()
        if any(name == episode and not task.done() for task, name in self.pending.items()):
            raise RuntimeError("Cannot reopen an episode while its frame writes are active")
        IO["check_name"](episode)
        known = await self._journal(self._prepare_episode, episode, copy.deepcopy(signature))
        self.known[episode] = known
        self.scheduled = {key for key in self.scheduled if key[0] != episode}
        return set(known)

    def _prepare_episode(self, episode: str, signature: dict) -> set[int]:
        self._checkpoint()
        encoded = json.dumps(signature, sort_keys=True)
        row = self.db.execute("SELECT signature FROM episodes WHERE name=?", (episode,)).fetchone()
        if row and row[0] != encoded:
            raise RuntimeError("Partial render does not match immutable source, quality and storage settings")
        self.db.execute("INSERT OR IGNORE INTO episodes VALUES (?, ?)", (episode, encoded))
        self.db.commit()
        output = self.spool / "episodes" / episode
        for name in ("rgb", "depth_mm"):
            (output / name).mkdir(parents=True, exist_ok=True)
        IO["write_json"](output / "render_job.json", signature)
        good = set()
        for index, hashes in self.db.execute("SELECT idx, hashes FROM frames WHERE episode=?", (episode,)).fetchall():
            values = json.loads(hashes)
            try:
                valid = all(
                    IO["hash_file"](IO["safe_child"](output, name)) == digest for name, digest in values.items()
                )
            except OSError:
                valid = False
            if valid:
                good.add(index)
            else:
                self.db.execute("DELETE FROM frames WHERE episode=? AND idx=?", (episode, index))
                (output / "local_complete.json").unlink(missing_ok=True)
        self.db.commit()
        self.frames_durable = self.db.execute("SELECT count(*) FROM frames").fetchone()[0]
        return good

    async def submit(self, episode: str, rgb: np.ndarray, depth: np.ndarray, frame: dict, sample: dict) -> None:
        """Reserve capacity and copy one paired observation before returning to rendering."""
        self._raise_error()
        if episode not in self.known:
            raise ValueError("Prepare the episode before submitting frames")
        index = int(frame["index"])
        key = (episode, index)
        if frame["index"] != sample["index"] or frame["time_s"] != sample["time_s"] or index < 0:
            raise ValueError("RGB-D packet metadata is not aligned")
        if key in self.scheduled or index in self.known[episode]:
            raise ValueError(f"Duplicate frame key: {key}")
        size = rgb.nbytes + depth.nbytes
        if size > self.max_bytes:
            raise ValueError("One frame exceeds the entire raw-buffer byte budget")
        started = time.perf_counter()
        async with self.condition:
            while self.inflight_frames >= self.max_frames or self.inflight_bytes + size > self.max_bytes:
                self._raise_error()
                await self.condition.wait()
            self._raise_error()
            self.inflight_frames += 1
            self.inflight_bytes += size
            self.peak_frames = max(self.peak_frames, self.inflight_frames)
            self.peak_bytes = max(self.peak_bytes, self.inflight_bytes)
        self._time("queue_wait_s", time.perf_counter() - started)
        try:
            started = time.perf_counter()
            owned_rgb = np.array(rgb, copy=True, order="C")
            owned_depth = np.array(depth, copy=True, order="C")
            self._time("owned_copy_s", time.perf_counter() - started)
            owned_frame, owned_sample = copy.deepcopy(frame), copy.deepcopy(sample)
            self.scheduled.add(key)
            future = asyncio.get_running_loop().run_in_executor(
                self.pool, self._encode, episode, owned_rgb, owned_depth, owned_frame, owned_sample
            )
            task = asyncio.create_task(self._finish_frame(future, episode, size))
            self.pending[task] = episode
            self.frames_submitted += 1
        except BaseException:
            async with self.condition:
                self.inflight_frames -= 1
                self.inflight_bytes -= size
                self.condition.notify_all()
            raise

    def _encode(self, episode: str, rgb: np.ndarray, depth: np.ndarray, frame: dict, sample: dict) -> dict:
        if depth.shape != (480, 640):
            raise ValueError("Native depth must have shape 480x640")
        if shutil.disk_usage(self.spool).free < self.options.get("ssd_min_free_gib", 80) * 1024**3:
            raise RuntimeError("SSD free-space reserve reached")
        started = time.perf_counter()
        image = QUALITY["reconstruct_rgb"](rgb, self.quality)
        valid = np.isfinite(depth) & (depth >= 0.2) & (depth <= 8)
        if np.asarray(image).mean() < 20 or valid.mean() < 0.15:
            raise RuntimeError("Invalid RGB-D output")
        depth_mm = np.zeros(depth.shape, dtype=np.uint16)
        depth_mm[valid] = np.rint(depth[valid] * 1000).astype(np.uint16)
        frame["valid_depth_fraction"] = float(valid.mean())
        self._time("reconstruction_depth_s", time.perf_counter() - started)
        hashes, paths = {}, []
        output = self.spool / "episodes" / episode
        name = f"frame_{frame['index']:06d}.png"
        for modality, value in (("rgb", image), ("depth_mm", Image.fromarray(depth_mm))):
            relative = f"{modality}/{name}"
            if sample[modality] != relative:
                raise ValueError("Packet file names do not match its frame index")
            path = output / relative
            temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
            try:
                started = time.perf_counter()
                value.save(temporary, format="PNG", compress_level=self.compression)
                temporary.replace(path)
                hashes[relative] = IO["hash_file"](path)
                self._time("png_write_hash_s", time.perf_counter() - started)
            finally:
                temporary.unlink(missing_ok=True)
            paths.append(path)
        return {"episode": episode, "frame": frame, "sample": sample, "hashes": hashes, "paths": paths}

    async def _finish_frame(self, future: asyncio.Future, episode: str, size: int) -> None:
        try:
            result = await future
            await self._journal(self._record, result)
            self.known[episode].add(result["frame"]["index"])
        except BaseException as error:
            self.error = error
        finally:
            async with self.condition:
                self.inflight_frames -= 1
                self.inflight_bytes -= size
                self.condition.notify_all()

    def _record(self, result: dict) -> None:
        self.db.execute(
            "INSERT INTO frames VALUES (?, ?, ?, ?, ?)",
            (
                result["episode"],
                result["frame"]["index"],
                json.dumps(result["frame"]),
                json.dumps(result["sample"]),
                json.dumps(result["hashes"]),
            ),
        )
        self.unsynced.extend(result["paths"])
        self.unsynced_rows += 1
        if self.unsynced_rows >= self.options.get("checkpoint_frames", 16):
            self._checkpoint()

    def _checkpoint(self) -> None:
        if not self.unsynced_rows:
            return
        started = time.perf_counter()
        try:
            for path in self.unsynced:
                with path.open("rb") as stream:
                    os.fsync(stream.fileno())
            for parent in {path.parent for path in self.unsynced}:
                IO["sync_directory"](parent)
            self.db.commit()
            self.frames_durable = self.db.execute("SELECT count(*) FROM frames").fetchone()[0]
            self.unsynced.clear()
            self.unsynced_rows = 0
            self.last_checkpoint = time.monotonic()
        except BaseException:
            self.db.rollback()
            raise
        finally:
            self._time("checkpoint_s", time.perf_counter() - started)

    async def _checkpoint_loop(self) -> None:
        try:
            while True:
                await asyncio.sleep(float(self.options.get("checkpoint_seconds", 2)))
                await self._journal(self._checkpoint)
        except asyncio.CancelledError:
            return
        except BaseException as error:
            self.error = error
            async with self.condition:
                self.condition.notify_all()

    async def flush(self, episode: str | None = None) -> None:
        """Drain selected frame work and durably checkpoint all acknowledged files."""
        tasks = [task for task, name in self.pending.items() if episode is None or name == episode]
        if tasks:
            await asyncio.gather(*tasks)
        for task in tasks:
            self.pending.pop(task, None)
        self._raise_error()
        await self._journal(self._checkpoint)

    async def finalize_episode(
        self, episode: str, calibration: dict, episode_info: dict, validate: Callable[[Path], dict]
    ) -> dict:
        """Export ordered metadata and publish local readiness only after complete QA."""
        await self.flush(episode)
        rows = await self._journal(
            lambda: self.db.execute(
                "SELECT idx, frame, sample FROM frames WHERE episode=? ORDER BY idx", (episode,)
            ).fetchall()
        )
        expected = int(episode_info["frames"])
        if [row[0] for row in rows] != list(range(expected)):
            raise RuntimeError("Cannot finalize a trajectory with missing or extra frame indices")
        return await asyncio.get_running_loop().run_in_executor(
            self.finish_pool,
            self._finalize,
            episode,
            rows,
            copy.deepcopy(calibration),
            copy.deepcopy(episode_info),
            validate,
        )

    def _finalize(self, episode: str, rows: list, calibration: dict, info: dict, validate: Callable) -> dict:
        started = time.perf_counter()
        output = self.spool / "episodes" / episode
        for name, position in (("privileged_frames.jsonl", 1), ("samples.jsonl", 2)):
            path = output / name
            with path.open("w") as stream:
                stream.write("".join(row[position] + "\n" for row in rows))
                stream.flush()
                os.fsync(stream.fileno())
        IO["write_json"](output / "calibration.json", calibration)
        IO["write_json"](output / "episode.json", info)
        validate(output)
        hashes = {
            str(path.relative_to(output)): IO["hash_file"](path)
            for path in sorted(output.rglob("*"))
            if path.is_file() and path.name != "local_complete.json" and not path.name.endswith(".tmp")
        }
        ready = {
            "committed": True,
            "frames": info["frames"],
            "training_eligible": info["training_eligible"],
            "source_hashes": hashes,
        }
        IO["write_json"](output / "local_complete.json", ready)
        self._time("local_finalize_qa_s", time.perf_counter() - started)
        return ready

    def status(self) -> dict:
        """Report actual buffer bounds and locally confirmed frame counts."""
        with self.metrics_lock:
            timings = {
                name: {"count": len(values), "total_s": sum(values), "mean_s": sum(values) / len(values)}
                for name, values in self.timings.items()
                if values
            }
        return {
            "captured_frames_this_run": self.frames_submitted,
            "locally_durable_frames": self.frames_durable,
            "inflight_frames": self.inflight_frames,
            "inflight_bytes": self.inflight_bytes,
            "peak_inflight_frames": self.peak_frames,
            "peak_inflight_bytes": self.peak_bytes,
            "max_inflight_frames": self.max_frames,
            "raw_buffer_bytes": self.max_bytes,
            "timings": timings,
            "error": repr(self.error) if self.error else None,
        }

    async def close(self) -> None:
        """Drain local work, close the journal and propagate background failures."""
        if self.closed:
            return
        self.checkpoint_task.cancel()
        await asyncio.gather(self.checkpoint_task, return_exceptions=True)
        try:
            await self.flush()
        finally:
            try:
                await self._journal(self.db.close)
            finally:
                self.pool.shutdown(wait=True)
                self.finish_pool.shutdown(wait=True)
                self.journal_pool.shutdown(wait=True)
                self.lease.close()
                self.closed = True
