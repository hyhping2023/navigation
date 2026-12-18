"""Export committed navigation PNG episodes as indexed H.264 and exact uint16 arrays."""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import fcntl
import hashlib
import io
import json
import math
import multiprocessing
import os
import shutil
import subprocess
import time
import uuid
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import av
import decord
import numpy as np
from navigation_io_utils import check_name, hash_file, read_json, safe_child, sync_directory, write_json
from PIL import Image


def hash_value(value: dict) -> str:
    """Hash a stable encoding of immutable settings."""
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def sync_file(path: Path) -> None:
    """Make one closed output durable before publishing a commit."""
    with path.open("rb") as stream:
        os.fsync(stream.fileno())


def read_verified(path: Path, expected: str) -> bytes:
    """Read a source once and verify its existing production checksum."""
    value = path.read_bytes()
    if hashlib.sha256(value).hexdigest() != expected:
        raise ValueError(f"Source checksum mismatch: {path}")
    return value


def load_source(source: Path, limit: int = 0) -> dict:
    """Bind frame order, timestamps and source checksums before conversion."""
    marker_bytes = (source / "complete.json").read_bytes()
    marker = json.loads(marker_bytes)
    if not marker.get("committed"):
        raise ValueError(f"Uncommitted source: {source}")
    hashes = marker["source_hashes"]
    documents = {}
    for name in ["samples.jsonl", "privileged_frames.jsonl", "episode.json", "calibration.json"]:
        documents[name] = read_verified(source / name, hashes[name])
    samples = [json.loads(line) for line in documents["samples.jsonl"].splitlines()]
    frames = [json.loads(line) for line in documents["privileged_frames.jsonl"].splitlines()]
    info = json.loads(documents["episode.json"])
    calibration = json.loads(documents["calibration.json"])
    count = int(marker["frames"])
    fps = int(calibration["observation_hz"])
    if count <= 0 or len(samples) != count or len(frames) != count or fps <= 0 or 120 % fps:
        raise ValueError(f"Invalid source frame counts or cadence: {source}")
    for index, (sample, frame) in enumerate(zip(samples, frames)):
        if sample["index"] != index or frame["index"] != index:
            raise ValueError(f"Noncontiguous source frame index: {source}:{index}")
        if not math.isclose(sample["time_s"], frame["time_s"], abs_tol=1e-7):
            raise ValueError(f"Source timestamp disagreement: {source}:{index}")
        if not math.isclose(sample["time_s"], index / fps, abs_tol=1e-7):
            raise ValueError(f"Source cadence disagreement: {source}:{index}")
        if frame["physics_step"] != index * (120 // fps):
            raise ValueError(f"Source physics alignment disagreement: {source}:{index}")
        for field in ["rgb", "depth_mm"]:
            # Exact generated names exclude traversal without thousands of NFS `lstat` calls.
            if sample[field] != f"{field}/frame_{index:06d}.png" or sample[field] not in hashes:
                raise ValueError(f"Unexpected source image path: {source}:{index}")
    length = min(count, limit) if limit else count
    return {
        "samples": samples[:length],
        "frames": frames[:length],
        "info": info,
        "calibration": calibration,
        "hashes": hashes,
        "source_marker_sha256": hashlib.sha256(marker_bytes).hexdigest(),
        "source_frames": count,
        "frames_count": length,
        "fps": fps,
    }


def verify_commit(episode: Path, signature: str | None = None) -> dict:
    """Verify every published payload without trusting its completion marker alone."""
    marker = read_json(episode / "complete.json")
    if not marker.get("committed") or (signature and marker["signature"] != signature):
        raise ValueError(f"Conflicting export commit: {episode}")
    for name, expected in marker["file_sha256"].items():
        if hash_file(safe_child(episode, name)) != expected:
            raise ValueError(f"Export checksum mismatch: {episode}/{name}")
    return marker


def build_command(encoder: str, output: Path, count: int, width: int, height: int, fps: int, options: dict) -> list:
    """Choose an NVDEC-friendly 8-bit 4:2:0 stream with bounded seek distance."""
    return [
        encoder,
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-y",
        "-filter_threads",
        "1",
        "-filter_complex_threads",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-video_size",
        f"{width}x{height}",
        "-framerate",
        str(fps),
        "-i",
        "pipe:0",
        "-an",
        "-frames:v",
        str(count),
        "-c:v",
        "libx264",
        "-preset",
        options["preset"],
        "-crf",
        str(options["crf"]),
        "-pix_fmt",
        "yuv420p",
        "-profile:v",
        "high",
        "-level:v",
        "3.1",
        "-g",
        str(options["gop"]),
        "-keyint_min",
        str(options["gop"]),
        "-sc_threshold",
        "0",
        "-bf",
        "0",
        "-threads",
        str(options["encoder_threads"]),
        "-color_range",
        "tv",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-vf",
        "scale=in_range=full:out_range=tv:out_color_matrix=bt709",
        "-movflags",
        "+faststart",
        "-video_track_timescale",
        "10000",
        str(output),
    ]


def verify_arrays_and_video(work: Path, source: dict, options: dict, expected_depth_digest: str) -> dict:
    """Check every depth value, video frame, timestamp and Decord random-access result."""
    count = source["frames_count"]
    height, width = source["calibration"]["resolution_hw"]
    fps = source["fps"]
    depth = np.load(work / "depth.npy", mmap_mode="r", allow_pickle=False)
    if depth.shape != (count, height, width) or depth.dtype != np.dtype("<u2"):
        raise ValueError("Invalid exported depth shape or dtype")
    digest = hashlib.sha256()
    for index in range(count):
        digest.update(depth[index].tobytes())
    if digest.hexdigest() != expected_depth_digest:
        raise ValueError("Exported depth values changed")
    reference = np.load(work / ".rgb_reference.npy", mmap_mode="r+", allow_pickle=False)
    decoded_hashes = []
    total_absolute = 0.0
    total_squared = 0.0
    minimum_psnr = math.inf
    keyframes = []
    with av.open(str(work / "rgb.mp4")) as container:
        stream = container.streams.video[0]
        stream.thread_type = "SLICE"
        stream.codec_context.thread_count = 1
        if stream.codec_context.name != "h264" or stream.codec_context.format.name != "yuv420p":
            raise ValueError("Video is not H.264 yuv420p")
        if stream.average_rate != fps:
            raise ValueError("Incorrect video frame rate")
        profile = stream.codec_context.profile
        for index, frame in enumerate(container.decode(stream)):
            if index >= count or not math.isclose(float(frame.pts * frame.time_base), index / fps, abs_tol=1e-6):
                raise ValueError("Video frame count or presentation timestamp changed")
            image = frame.to_ndarray(format="rgb24")
            if image.shape != (height, width, 3):
                raise ValueError("Video dimensions changed")
            difference = image.astype(np.int16) - reference[index].astype(np.int16)
            squared = float(np.square(difference.astype(np.float32)).sum(dtype=np.float64))
            absolute = float(np.abs(difference).sum(dtype=np.int64))
            mse = squared / image.size
            minimum_psnr = min(minimum_psnr, 10 * math.log10(255**2 / mse) if mse else 100.0)
            total_absolute += absolute
            total_squared += squared
            decoded_hashes.append(hashlib.sha256(image.tobytes()).hexdigest())
            reference[index] = image
            if frame.key_frame:
                keyframes.append(index)
    if len(decoded_hashes) != count:
        raise ValueError("Decoded video is incomplete")
    pixels = count * height * width * 3
    mae = total_absolute / pixels
    psnr = 10 * math.log10(255**2 / (total_squared / pixels)) if total_squared else 100.0
    if psnr < options["minimum_psnr_db"] or mae > options["maximum_rgb_mae"]:
        raise ValueError(f"RGB quality gate failed: PSNR={psnr}, MAE={mae}")
    gaps = np.diff([*keyframes, count])
    if not keyframes or keyframes[0] != 0 or max(gaps) > options["gop"]:
        raise ValueError("Video keyframe spacing exceeds seek budget")
    # Decord independently decodes every frame and seeks in shuffled, repeated order.
    decoder = decord.VideoReader(str(work / "rgb.mp4"), ctx=decord.cpu(0), num_threads=1)
    if len(decoder) != count:
        raise ValueError("Decord frame count differs")
    maximum_decoder_difference = 0
    indices = list(range(count))
    for begin in range(0, count, 32):
        images = decoder.get_batch(indices[begin : begin + 32]).asnumpy()
        for offset, image in enumerate(images):
            if hashlib.sha256(image.tobytes()).hexdigest() != decoded_hashes[begin + offset]:
                # Different FFmpeg versions can round RGB conversion differently.
                delta = int(np.abs(image.astype(np.int16) - reference[begin + offset].astype(np.int16)).max())
                maximum_decoder_difference = max(maximum_decoder_difference, delta)
                if delta > 3:
                    raise ValueError("Decord and PyAV disagree on frame contents")
    picks = [count - 1, 0, count // 2, min(options["gop"], count - 1), 0]
    random_frames = decoder.get_batch(picks).asnumpy()
    random_hashes = [hashlib.sha256(image.tobytes()).hexdigest() for image in random_frames]
    sequential_hashes = []
    for index in picks:
        sequential_hashes.append(hashlib.sha256(decoder[index].asnumpy().tobytes()).hexdigest())
    if random_hashes != sequential_hashes:
        raise ValueError("Decord shuffled/repeated frame indexing failed")
    return {
        "passed": True,
        "frames": count,
        "depth_pixels_exact": count * height * width,
        "depth_payload_sha256": expected_depth_digest,
        "rgb_codec": "h264",
        "rgb_profile": profile,
        "rgb_pixel_format": "yuv420p",
        "fps": fps,
        "keyframes": keyframes,
        "rgb_psnr_db": psnr,
        "minimum_frame_psnr_db": minimum_psnr,
        "rgb_mean_absolute_error": mae,
        "rgb_lossless": False,
        "pyav_full_decode_frames": count,
        "decord_full_decode_frames": count,
        "decord_random_repeat_indices": picks,
        "decoder_maximum_rgb_difference": maximum_decoder_difference,
        "metadata_aligned": True,
        "depth_dtype": "uint16",
        "depth_unit": "millimeter",
        "depth_invalid": 0,
    }


def retain_local_cache(source: Path, spool: Path, name: str, signature: str, *, move: bool = False) -> None:
    """Retain or reconstruct a verified SSD copy without rewriting published data."""
    final = spool / "cache" / "episodes" / name
    final.parent.mkdir(parents=True, exist_ok=True)
    if final.exists():
        verify_commit(final, signature)
        if move:
            shutil.rmtree(source)
        return
    temporary = spool / "cache" / ".incoming" / f"{name}.{uuid.uuid4().hex}"
    temporary.parent.mkdir(parents=True, exist_ok=True)
    if move:
        source.replace(temporary)
    else:
        shutil.copytree(source, temporary)
    verify_commit(temporary, signature)
    temporary.replace(final)
    sync_directory(final.parent)


def convert_episode(job: dict) -> dict:
    """Convert, validate and atomically publish one independently recoverable episode."""
    started = time.perf_counter()
    source_path, output, spool = (Path(job[name]) for name in ["source", "output", "spool"])
    name = check_name(source_path.name)
    options = job["options"]
    source = load_source(source_path, job.get("limit", 0))
    benchmark_only = bool(job.get("limit") or job.get("benchmark_only"))
    signature = hash_value(
        {
            "source": source["source_marker_sha256"],
            "options": options,
            "frames": source["frames_count"],
            "benchmark_only": benchmark_only,
            "exporter_sha256": hash_file(Path(__file__)),
        }
    )
    final = output / "episodes" / name
    lock_path = output / ".locks" / f"{name}.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (final / "complete.json").exists():
            marker = verify_commit(final, signature)
            if job.get("keep_local"):
                retain_local_cache(final, spool, name, signature)
            return {
                "episode": name,
                "frames": marker["frames"],
                "reused": True,
                "wall_s": time.perf_counter() - started,
            }
        if final.exists():
            raise ValueError(f"Uncommitted final path already exists: {final}")
        work = spool / "work" / f"{name}.{uuid.uuid4().hex}"
        work.mkdir(parents=True)
        count = source["frames_count"]
        height, width = source["calibration"]["resolution_hw"]
        if height % 2 or width % 2:
            raise ValueError("yuv420p requires even image dimensions")
        depth = np.lib.format.open_memmap(work / "depth.npy", mode="w+", dtype="<u2", shape=(count, height, width))
        reference = np.lib.format.open_memmap(
            work / ".rgb_reference.npy", mode="w+", dtype=np.uint8, shape=(count, height, width, 3)
        )
        depth_digest = hashlib.sha256()
        command = build_command(job["ffmpeg"], work / "rgb.mp4", count, width, height, source["fps"], options)
        with (work / "encoder.log").open("wb") as log:
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log)
            try:
                for index, sample in enumerate(source["samples"]):
                    rgb_bytes = read_verified(source_path / sample["rgb"], source["hashes"][sample["rgb"]])
                    depth_bytes = read_verified(source_path / sample["depth_mm"], source["hashes"][sample["depth_mm"]])
                    with Image.open(io.BytesIO(rgb_bytes)) as image:
                        rgb = np.array(image.convert("RGB"))
                    with Image.open(io.BytesIO(depth_bytes)) as image:
                        values = np.asarray(image)
                    if rgb.shape != (height, width, 3) or values.shape != (height, width):
                        raise ValueError("Source dimensions differ from calibration")
                    if values.dtype.kind not in "ui" or values.min() < 0 or values.max() > 65535:
                        raise ValueError("Source depth is not a uint16-compatible integer array")
                    values = np.asarray(values, dtype="<u2")
                    depth[index] = values
                    depth_digest.update(values.tobytes())
                    reference[index] = rgb
                    process.stdin.write(rgb.tobytes())
                process.stdin.close()
                if process.wait(timeout=180):
                    raise RuntimeError(f"Video encoding failed: {(work / 'encoder.log').read_text()}")
            except BaseException:
                process.kill()
                process.wait()
                process.stdin.close()
                raise
        depth.flush()
        reference.flush()
        del depth, reference
        sync_file(work / "depth.npy")
        sync_file(work / "rgb.mp4")
        validation = verify_arrays_and_video(work, source, options, depth_digest.hexdigest())
        (work / ".rgb_reference.npy").unlink()
        (work / "encoder.log").unlink()
        samples = []
        for index, sample in enumerate(source["samples"]):
            samples.append(
                {
                    **sample,
                    "rgb": "rgb.mp4",
                    "rgb_frame_index": index,
                    "depth_mm": "depth.npy",
                    "depth_frame_index": index,
                }
            )
        for filename, values in [("samples.jsonl", samples), ("privileged_frames.jsonl", source["frames"])]:
            (work / filename).write_text("".join(json.dumps(row) + "\n" for row in values))
        write_json(work / "calibration.json", source["calibration"])
        write_json(
            work / "episode.json",
            {
                **source["info"],
                "frames": count,
                "training_eligible": bool(source["info"].get("training_eligible")) and not benchmark_only,
                "training_export": {
                    "source": str(source_path),
                    "source_marker_sha256": source["source_marker_sha256"],
                    "benchmark_only": benchmark_only,
                    "rgb_lossless": False,
                },
            },
        )
        write_json(work / "validation.json", validation)
        files = sorted(p for p in work.iterdir() if p.is_file())
        for path in files:
            sync_file(path)
        marker = {
            "committed": True,
            "schema_version": 1,
            "episode": name,
            "signature": signature,
            "source_marker_sha256": source["source_marker_sha256"],
            "frames": count,
            "split": source["info"]["split"],
            "target_category": samples[0]["target_category"],
            "benchmark_only": benchmark_only,
            "file_sha256": {p.name: hash_file(p) for p in files},
            "file_bytes": {p.name: p.stat().st_size for p in files},
            "validation": validation,
        }
        incoming = output / ".incoming" / f"{name}.{uuid.uuid4().hex}"
        incoming.mkdir(parents=True)
        for path in files:
            destination = incoming / path.name
            shutil.copyfile(path, destination)
            sync_file(destination)
        write_json(incoming / "complete.json", marker)
        verify_commit(incoming, signature)
        final.parent.mkdir(parents=True, exist_ok=True)
        incoming.replace(final)
        sync_directory(final.parent)
        if job.get("keep_local"):
            write_json(work / "complete.json", marker)
            retain_local_cache(work, spool, name, signature, move=True)
        else:
            shutil.rmtree(work)
        return {
            "episode": name,
            "frames": count,
            "reused": False,
            "wall_s": time.perf_counter() - started,
            "bytes": sum(marker["file_bytes"].values()),
            "validation": validation,
        }


def list_sources(batch: Path) -> list[Path]:
    """Read the accepted source set, including its committed image exports."""
    rows = read_json(batch / "attempts_index.json")
    sources = [batch / "renders" / check_name(row["attempt_id"]) for row in rows if row.get("accepted")]
    if not sources or any(not (p / "complete.json").is_file() for p in sources):
        raise ValueError("Every accepted source episode must be completely rendered")
    return sorted(sources)


def run_jobs(jobs: list[dict], workers: int, status_path: Path) -> dict:
    """Bound process and codec parallelism and expose durable progress."""
    started = time.perf_counter()
    results = []
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        futures = {pool.submit(convert_episode, job): job["source"] for job in jobs}
        for future in concurrent.futures.as_completed(futures):
            try:
                results.append(future.result())
            except BaseException as error:
                write_json(
                    status_path,
                    {"phase": "failed", "source": futures[future], "error": repr(error), "completed": len(results)},
                )
                for pending in futures:
                    pending.cancel()
                raise
            write_json(
                status_path,
                {
                    "phase": "converting",
                    "workers": workers,
                    "completed": len(results),
                    "total": len(jobs),
                    "frames": sum(r["frames"] for r in results),
                    "elapsed_s": time.perf_counter() - started,
                    "last_episode": results[-1]["episode"],
                },
            )
    wall = time.perf_counter() - started
    report = {
        "workers": workers,
        "episodes": len(results),
        "frames": sum(r["frames"] for r in results),
        "wall_s": wall,
        "frames_per_s": sum(r["frames"] for r in results) / wall,
        "results": results,
    }
    write_json(status_path, {"phase": "complete", **{k: v for k, v in report.items() if k != "results"}})
    return report


def make_jobs(
    sources: list[Path], output: Path, spool: Path, options: dict, ffmpeg: str, limit: int = 0, keep_local: bool = False
) -> list[dict]:
    """Serialize independent episode tasks for spawn-based workers."""
    return [
        {
            "source": str(p),
            "output": str(output),
            "spool": str(spool),
            "options": options,
            "ffmpeg": ffmpeg,
            "limit": limit,
            "keep_local": keep_local,
        }
        for p in sources
    ]


def run_benchmark(args: argparse.Namespace, options: dict, sources: list[Path], ffmpeg: str) -> None:
    """Measure end-to-end source reads, encoding, QA and shared-storage publication."""
    settings = [int(x) for x in args.concurrency.split(",")]
    selected = [sources[i] for i in np.linspace(0, len(sources) - 1, min(args.episodes, len(sources)), dtype=int)]
    if max(settings) > len(selected) or min(settings) < 1:
        raise ValueError("Benchmark needs at least one independent task per requested worker")
    reports = []
    for workers in settings:
        trial = args.output / "benchmark_payloads" / f"workers_{workers}"
        if trial.exists():
            raise ValueError(f"Benchmark trial already exists: {trial}")
        jobs = make_jobs(selected, trial, args.spool / f"benchmark_{workers}", options, ffmpeg, args.frames)
        report = run_jobs(jobs, workers, args.output / "benchmark_status.json")
        reports.append(report)
        best = max(reports, key=lambda item: item["frames_per_s"])
        write_json(
            args.output / "concurrency_benchmark.json",
            {
                "scope": "End-to-end PNG read/hash, H.264, exact depth, full PyAV/Decord validation and verified NFS publication; one sweep; includes process startup; filesystem cache may warm.",
                "options": options,
                "selected_workers": best["workers"],
                "trials": reports,
            },
        )
        print(json.dumps({k: v for k, v in report.items() if k != "results"}), flush=True)
        # Only this command's explicitly marked smoke outputs are removed; reports remain.
        shutil.rmtree(trial)


def run_conversion(args: argparse.Namespace, options: dict, sources: list[Path], ffmpeg: str) -> None:
    """Freeze export identity and build a portable episode index after all commits."""
    identity = {
        "schema_version": 1,
        "source_batch": str(args.batch.resolve()),
        "source_manifest_sha256": hash_file(args.batch / "manifest.json"),
        "options": options,
        "episodes": [p.name for p in sources],
    }
    manifest_path = args.output / "export_manifest.json"
    if manifest_path.exists() and read_json(manifest_path) != identity:
        raise ValueError("Export settings or source set changed; use a new output directory")
    write_json(manifest_path, identity)
    report = run_jobs(
        make_jobs(sources, args.output, args.spool, options, ffmpeg, keep_local=args.keep_local),
        args.workers,
        args.output / "conversion_status.json",
    )
    index = []
    for source in sources:
        marker = read_json(args.output / "episodes" / source.name / "complete.json")
        index.append(
            {
                "episode": source.name,
                "directory": f"episodes/{source.name}",
                "frames": marker["frames"],
                "split": marker["split"],
                "target_category": marker["target_category"],
                "complete_sha256": hash_file(args.output / "episodes" / source.name / "complete.json"),
            }
        )
    write_json(args.output / "index.json", index)
    if args.keep_local:
        write_json(args.spool / "cache" / "index.json", index)
    report["split_frames"] = dict(
        collections.Counter(
            {split: sum(r["frames"] for r in index if r["split"] == split) for split in {r["split"] for r in index}}
        )
    )
    report["options"] = options
    report["passed"] = True
    report["versions"] = {
        "numpy": np.__version__,
        "pillow": Image.__version__,
        "av": av.__version__,
        "decord": decord.__version__,
        "ffmpeg": subprocess.check_output([ffmpeg, "-version"], text=True).splitlines()[0],
    }
    write_json(args.output / "conversion_report.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "results"}), flush=True)


def main() -> None:
    """Run a measured parallel export or independently recheck published commits."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["benchmark", "convert", "verify"])
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--spool", type=Path, required=True)
    parser.add_argument("--ffmpeg")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--keep-local", action="store_true", help="Retain verified artifacts and index on the SSD")
    parser.add_argument("--concurrency", default="4,8,16,32,64")
    parser.add_argument("--episodes", type=int, default=64)
    parser.add_argument("--frames", type=int, default=64)
    parser.add_argument("--encoder-threads", type=int, default=2)
    parser.add_argument("--crf", type=int, default=16)
    parser.add_argument("--gop", type=int, default=16)
    parser.add_argument("--preset", default="veryfast")
    parser.add_argument("--minimum-psnr-db", type=float, default=32.0)
    parser.add_argument("--maximum-rgb-mae", type=float, default=3.0)
    args = parser.parse_args()
    if args.workers < 1 or args.encoder_threads < 1 or args.gop < 1 or not 0 <= args.crf <= 51 or args.frames < 1:
        parser.error("Invalid worker, codec or benchmark limits")
    for parent in [args.output.resolve(), args.spool.resolve()]:
        if parent.is_relative_to(args.batch.resolve()) or args.batch.resolve().is_relative_to(parent):
            parser.error("Export and SSD work directories must be separate from the source batch")
    args.output.mkdir(parents=True, exist_ok=True)
    args.spool.mkdir(parents=True, exist_ok=True)
    options = {
        "encoder": "libx264",
        "profile": "high",
        "level": "3.1",
        "pixel_format": "yuv420p",
        "b_frames": 0,
        "color_matrix": "bt709",
        "preset": args.preset,
        "crf": args.crf,
        "gop": args.gop,
        "encoder_threads": args.encoder_threads,
        "minimum_psnr_db": args.minimum_psnr_db,
        "maximum_rgb_mae": args.maximum_rgb_mae,
    }
    with (args.output / ".export.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sources = list_sources(args.batch)
        if args.command == "verify":
            for source in sources:
                marker = verify_commit(args.output / "episodes" / source.name)
                if marker["source_marker_sha256"] != hash_file(source / "complete.json"):
                    raise ValueError("Source commit changed after conversion")
            print(json.dumps({"passed": True, "episodes": len(sources)}))
            return
        if shutil.disk_usage(args.spool).free < 80 * 1024**3:
            raise OSError("SSD reserve is below 80 GiB")
        ffmpeg = args.ffmpeg
        if not ffmpeg:
            import imageio_ffmpeg

            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        if args.command == "benchmark":
            run_benchmark(args, options, sources, ffmpeg)
        else:
            run_conversion(args, options, sources, ffmpeg)


if __name__ == "__main__":
    main()
