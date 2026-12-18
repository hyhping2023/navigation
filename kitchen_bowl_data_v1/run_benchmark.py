#!/usr/bin/env python3
"""Run the fixed 20-task kitchen benchmark from a model entry and publish scores."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
import threading
import uuid
from urllib.parse import urlsplit

from kitchen_eval.catalog import ROOT, load_catalog, recorded_catalog
from kitchen_eval.model_entry import serve_model
from kitchen_eval.suite_episode import PROTOCOL, file_sha, save
from kitchen_eval.suite_report import publish, read_episode, read_json


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


HOST_LAUNCHERS = {"run_benchmark.py", "runtime/on_gpu.sh"}


def physical_versions(versions):
    return {
        p: h for p, h in versions.items() if p not in HOST_LAUNCHERS and p != "kitchen_eval/suite_report.py"
    }


def same_protocol(recorded, proposed):
    """Changing only placement of the unchanged simulator on a host is resumable."""
    old, new = dict(recorded), dict(proposed)
    for config in (old, new):
        for k in ("run_id", "fingerprint", "dispatches", "environment_hash"):
            config.pop(k, None)
        config["versions"] = physical_versions(config["versions"])
    return old == new


def source_versions():
    paths = set()
    for pattern in ("assets/*.usda", "scene/*.usda", "kitchen_eval/suite_*.py", "kitchen_eval/*physics*.py"):
        paths.update(p for p in ROOT.glob(pattern) if not p.name.startswith("test_"))
    paths.update(
        ROOT / p
        for p in (
            "TASK_SCENARIOS.md",
            "layout.json",
            "robot/l1_bimanual.usda",
            "robot/l1_sdk_resolved.urdf",
            "robot/home.json",
            "kitchen_eval/catalog.py",
            "kitchen_eval/scoring.py",
            "kitchen_eval/criteria.json",
            "kitchen_eval/cooking.py",
            "kitchen_eval/seasoning.py",
            "kitchen_eval/water.py",
            "kitchen_eval/runner.py",
            "kitchen_eval/model_entry.py",
            "runtime/on_gpu.sh",
            "run_benchmark.py",
        )
    )
    layers = read_json(ROOT / "validation/fridge_pull.json")["resolved_layer_sha256"]
    for name in map(Path, layers):
        # The calibration names project-owned layers relative to the original checkout.
        if name.parts[0] == "kitchen_benchmark":
            paths.add(ROOT / name.relative_to("kitchen_benchmark"))
        else:
            paths.add(ROOT.parent / name)
    from kitchen_eval.runner import CAMERA_TEMPLATE

    paths.add(CAMERA_TEMPLATE)
    return {os.path.relpath(path, ROOT): file_sha(path) for path in sorted(paths)}


def reference_tasks(index, spec, catalog):
    if not index:
        return []
    data = read_json(index)
    verified = []
    for task_id, entry in data.items():
        if task_id not in catalog or not entry.get("counterexamples"):
            raise ValueError(f"Reference index requires a task and targeted counterexamples: {task_id}")

        def check(directory):
            path = (index.parent / directory).resolve()
            manifest = read_json(path / "manifest.json")
            reference = read_json(path.parents[2] / "run.json")
            if physical_versions(reference["versions"]) != physical_versions(spec["versions"]):
                raise ValueError(f"Reference simulation, scoring or model protocol differs for {path}")
            for key in ("control_hz", "settle_seconds", "seconds", "decisions"):
                if reference[key] != spec[key]:
                    raise ValueError(f"Reference {key} differs for {path}")
            receipt, _, _ = read_episode(
                path,
                catalog[task_id],
                manifest["seed"],
                fingerprint=reference["fingerprint"],
                episode_id=f'{reference["run_id"]}/{task_id}/{manifest["seed"]}',
            )
            return receipt["final"]

        if check(entry["positive"])["success"] is not True:
            raise ValueError("Reference success missing for " + task_id)
        for case in entry["counterexamples"]:
            f = check(case["episode"])
            if f["success"] is not False or f["states"][case["criterion"]] is not False:
                raise ValueError("Reference counterexample failed for " + task_id)
        verified.append(task_id)
    return sorted(verified)


def attach_references(root, index=None):
    """Reference qualification is report metadata and does not change an episode's score."""
    cfg = read_json(root / "run.json")
    if index is None:
        index = ROOT / "runs/suite_b1_reference_20261206/reference-index.json"
        if not index.is_file() or "B1" not in cfg["tasks"] or cfg.get("reference_tasks"):
            return
        sample = read_json(index.parent / "positive/run.json")
        if physical_versions(sample["versions"]) != physical_versions(cfg["versions"]):
            return
        if any(sample[k] != cfg[k] for k in ("control_hz", "settle_seconds", "seconds", "decisions")):
            return
    verified = reference_tasks(index, cfg, recorded_catalog(cfg))
    entries = read_json(index)
    evidence = {}
    for task in verified:
        entry = entries[task]
        evidence[task] = dict(
            positive_sha256=file_sha(index.parent / entry["positive"] / "result.json"),
            counterexamples=[
                dict(
                    criterion=c["criterion"],
                    result_sha256=file_sha(index.parent / c["episode"] / "result.json"),
                )
                for c in entry["counterexamples"]
            ],
        )
    save(
        root / "reference_review.json",
        dict(fingerprint=cfg["fingerprint"], index_sha256=file_sha(index), evidence=evidence),
    )


def select_gpus(requested):
    allowed = {0, 1, 3, 4, 5, 6}
    if requested is not None:
        if not set(requested) <= allowed or len(set(requested)) != len(requested):
            raise ValueError("Physical GPU list must be distinct and allowed by runtime/on_gpu.sh")
        return requested
    for i in sorted(allowed):
        if subprocess.run(["bash", str(ROOT / "runtime/on_gpu.sh"), "--available", str(i)]).returncode == 0:
            return [i]
    raise RuntimeError("No idle permitted simulator GPU; retry or choose one with --gpus")


def schedule(root, spec, endpoint, gpus, active_versions):
    catalog = recorded_catalog(spec)
    pending = queue.Queue()
    for seed in spec["seeds"]:
        for task in spec["tasks"]:
            path = root / "episodes" / task / str(seed)
            if (path / "result.json").is_file():
                read_episode(
                    path,
                    catalog[task],
                    seed,
                    fingerprint=spec["fingerprint"],
                    episode_id=f'{spec["run_id"]}/{task}/{seed}',
                )
            else:
                pending.put((task, seed, path))
    if pending.empty():
        return
    version_paths = [ROOT / p for p in active_versions]

    def stamps():
        return tuple((s.st_mtime_ns, s.st_size) for s in (p.stat() for p in version_paths))

    initial_stamps = stamps()

    def verify_snapshot():
        if stamps() != initial_stamps and source_versions() != active_versions:
            raise RuntimeError(
                "Benchmark files changed while this run was active. Start a new output for the revised environment."
            )

    session_spec = {
        k: spec[k]
        for k in (
            "protocol",
            "fingerprint",
            "run_id",
            "model_name",
            "timeout",
            "decisions",
            "seconds",
            "control_hz",
            "settle_seconds",
        )
    }
    session_spec["endpoint"] = endpoint
    stop = threading.Event()

    def worker(gpu):
        while not stop.is_set():
            try:
                task, seed, path = pending.get_nowait()
            except queue.Empty:
                return
            work = root / "workers" / f"{task}-{seed}"
            if work.exists() or path.exists():
                old = root / "attempts" / f"{task}-{seed}-{uuid.uuid4().hex[:10]}"
                old.mkdir(parents=True)
                if work.exists():
                    work.rename(old / "worker")
                if path.exists():
                    path.rename(old / "episode")
            work.mkdir(parents=True)
            request = dict(
                spec=session_spec,
                launcher={p: active_versions[p] for p in HOST_LAUNCHERS},
                gpu=gpu,
                episodes=[dict(task=task, seed=seed, out=str(path))],
            )
            save(work / "request.json", request)
            cmd = [
                "bash",
                str(ROOT / "runtime/on_gpu.sh"),
                str(gpu),
                str(ROOT / "kitchen_eval/suite_sim.py"),
                "--request",
                str(work / "request.json"),
            ]
            env = os.environ.copy()
            env.setdefault("BENCH_GPU_WAIT_S", "90")
            print(f"[GPU {gpu}] {task} seed {seed} started", flush=True)
            try:
                verify_snapshot()
                with (work / "sim.log").open("wb") as log:
                    with subprocess.Popen(
                        cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True
                    ) as proc:
                        while proc.poll() is None:
                            if stop.wait(0.25):
                                if proc.poll() is None:
                                    os.killpg(proc.pid, signal.SIGTERM)
                                try:
                                    proc.wait(timeout=8)
                                except subprocess.TimeoutExpired:
                                    os.killpg(proc.pid, signal.SIGKILL)
                                raise InterruptedError("Run interrupted")
                        if proc.returncode:
                            raise RuntimeError(
                                f"simulator exit {proc.returncode}; see {work.relative_to(root)}/sim.log"
                            )
                verify_snapshot()
                receipt, _, _ = read_episode(
                    path,
                    catalog[task],
                    seed,
                    fingerprint=spec["fingerprint"],
                    episode_id=f'{spec["run_id"]}/{task}/{seed}',
                )
                final = receipt["final"]
                print(
                    f"[GPU {gpu}] {task} seed {seed}: {final['met']}/{final['total']}, success={final['success']}",
                    flush=True,
                )
            except Exception as exc:
                path.mkdir(parents=True, exist_ok=True)
                if (path / "result.json").exists():
                    (path / "result.json").rename(work / "invalid-result.json")
                save(path / "error.json", dict(task=task, seed=seed, error=str(exc)))
                print(f"[GPU {gpu}] {task} seed {seed}: {exc}", file=sys.stderr, flush=True)
            finally:
                pending.task_done()

    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        futures = [pool.submit(worker, g) for g in gpus]
        try:
            for future in futures:
                future.result()
        except BaseException:
            stop.set()
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", help="module:callable or /absolute/path.py:callable")
    source.add_argument("--endpoint", help="full POST URL of a public-protocol model server")
    source.add_argument(
        "--report-only", metavar="RUN", type=Path, help="replay and rebuild an existing run offline"
    )
    parser.add_argument(
        "--model-python", default=sys.executable, help="interpreter with participant dependencies"
    )
    parser.add_argument("--model-name", help="display name (defaults to model entry or HTTP host)")
    parser.add_argument("--revision", help="participant checkpoint/version identifier")
    parser.add_argument("--output", "--out", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 23, 47])
    parser.add_argument("--tasks", nargs="+", choices=list(load_catalog()))
    parser.add_argument(
        "--gpus", "--gpu", nargs="+", type=int, help="physical simulator GPUs; default uses one idle GPU"
    )
    parser.add_argument("--control-hz", type=int, choices=[5, 10, 15, 20, 30], default=5)
    parser.add_argument("--seconds", type=float, default=240)
    parser.add_argument("--decisions", type=int, default=1200)
    parser.add_argument("--settle-seconds", type=float, default=1.0)
    parser.add_argument("--timeout", type=float, default=120, help="maximum seconds per model request")
    parser.add_argument("--startup-timeout", type=float, default=300, help="model import timeout")
    parser.add_argument(
        "--resume", action="store_true", help="retry missing/error runs with identical configuration"
    )
    parser.add_argument(
        "--reference-index", type=Path, help="index of reviewed physical reference and failure episodes"
    )
    args = parser.parse_args(argv)
    if args.report_only:
        if args.reference_index or not (args.report_only / "reference_review.json").exists():
            attach_references(args.report_only, args.reference_index)
        result = publish(args.report_only)
        print((args.report_only / "index.html").resolve())
        return 1 if result["coverage"]["errors"] or result["coverage"]["pending"] else 0

    catalog = load_catalog()
    tasks = args.tasks or list(catalog)
    if (
        len(set(args.seeds)) != len(args.seeds)
        or len(set(tasks)) != len(tasks)
        or args.decisions < 1
        or not all(math.isfinite(v) and v > 0 for v in (args.seconds, args.timeout, args.startup_timeout))
        or not 0 <= args.settle_seconds <= 10
    ):
        parser.error("Seeds/tasks must be distinct and timing parameters valid")
    if args.endpoint:
        parsed = urlsplit(args.endpoint)
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.hostname
            or parsed.username
            or parsed.password
        ):
            parser.error("--endpoint requires a full http(s) URL without embedded credentials")
    root = (
        args.output
        or (
            ROOT
            / "runs"
            / ("suite-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6])
        )
    ).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.resume:
            if not (root / "run.json").exists():
                raise ValueError("--resume requires an existing run.json")
        elif any(p.name != ".lock" for p in root.iterdir()):
            raise ValueError(f"Output already contains data: {root}. Choose a new output or --resume.")
        versions = source_versions()
        entry = args.model
        model_hash = None
        if entry and entry.rpartition(":")[0].endswith(".py"):
            path, _, fn = entry.rpartition(":")
            path = Path(path).resolve(strict=True)
            model_hash = hashlib.sha256(path.read_bytes()).hexdigest()
            entry = f"{path}:{fn}"
        spec = dict(
            protocol=PROTOCOL,
            model_name=args.model_name or (entry if entry else parsed.hostname),
            model_entry=entry or args.endpoint,
            model_source_sha256=model_hash,
            revision=args.revision,
            environment_hash=digest(versions),
            versions=versions,
            seeds=args.seeds,
            tasks=tasks,
            task_catalog=catalog,
            decisions=args.decisions,
            seconds=args.seconds,
            control_hz=args.control_hz,
            settle_seconds=args.settle_seconds,
            timeout=args.timeout,
        )
        spec["reference_tasks"] = reference_tasks(args.reference_index, spec, catalog)
        if args.reference_index:
            spec["reference_index_sha256"] = hashlib.sha256(args.reference_index.read_bytes()).hexdigest()
        fingerprint = digest(spec)
        if args.resume:
            recorded = read_json(root / "run.json")
            if not same_protocol(recorded, spec):
                raise ValueError("Model, code, evidence references or protocol changed; use a new output")
            spec = recorded
        else:
            spec.update(fingerprint=fingerprint, run_id=uuid.uuid4().hex)
            save(root / "run.json", spec)
        if (root / "run_error.json").is_file():
            attempt = root / "attempts" / ("launch-" + uuid.uuid4().hex[:10])
            attempt.mkdir(parents=True)
            (root / "run_error.json").rename(attempt / "run_error.json")
        try:
            pending = any(
                not (root / "episodes" / task / str(seed) / "result.json").exists()
                for task in tasks
                for seed in args.seeds
            )
            if pending:
                service = (
                    serve_model(entry, args.model_python, root, args.startup_timeout)
                    if entry
                    else nullcontext(args.endpoint)
                )
                with service as endpoint:
                    gpus = select_gpus(args.gpus)
                    spec.setdefault("dispatches", []).append(
                        dict(
                            utc=datetime.now(timezone.utc).isoformat(),
                            gpus=gpus,
                            launcher={p: versions[p] for p in HOST_LAUNCHERS},
                        )
                    )
                    save(root / "run.json", spec)
                    schedule(root, spec, endpoint, gpus, versions)
        except (KeyboardInterrupt, Exception) as exc:
            save(root / "run_error.json", dict(error=str(exc) or type(exc).__name__))
            raise
        finally:
            attach_references(root, args.reference_index)
            result = publish(root)
            print(f"Report {root/'index.html'}\nScores {root/'summary.json'}", flush=True)
        return 1 if result["coverage"]["errors"] or result["coverage"]["pending"] else 0


if __name__ == "__main__":
    # Detached shells can inherit SIGINT ignored. The dispatcher owns its workers
    # and must give them a chance to close and publish the partial report.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        sys.exit(f"kitchen benchmark: {exc}")
