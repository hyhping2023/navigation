"""Run a six-action Isaac collection persistently and resume committed work after crashes."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import socket
import subprocess
import sys
import time
import traceback
from collections import Counter, deque
from pathlib import Path


def read(path: Path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def write(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def alive(pid: int | None) -> bool:
    if pid is None:
        return False
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


def stop_instance(pid: int | None, port: int) -> None:
    """Only terminate this supervisor's exact dedicated Kit instance."""
    if not alive(pid):
        return
    command = Path(f"/proc/{pid}/cmdline").read_bytes().decode().split("\0")
    if not any("/kit/kit" in arg for arg in command) or f"--/exts/isaacsim.code_editor.python_server/port={port}" not in command:
        raise RuntimeError("Dedicated Isaac PID identity changed; refusing to terminate it")
    os.kill(pid, signal.SIGTERM)
    deadline = time.monotonic() + 15
    while alive(pid) and time.monotonic() < deadline:
        time.sleep(.5)
    if alive(pid):
        os.kill(pid, signal.SIGKILL)


def counts(batch: Path) -> dict:
    accepted = []
    outcomes = Counter()
    action_counts = Counter()
    for path in (batch / "physics").glob("n*/task_*/complete.json"):
        marker = read(path)
        outcomes[marker["outcome"]] += 1
        if marker["accepted"]:
            accepted.append(read(path.parent / "episode.json"))
            action_counts.update(read(path.parent / "qa.json").get("action_counts", {}))
    renders = {p.parent.name: read(p) for p in (batch / "renders").glob("*/complete.json")}
    worker = read(batch / "worker_progress.json", {})
    active_frames = int(worker.get("frame", 0)) if worker.get("phase") == "rgb_replay" and worker.get("episode") not in renders else 0
    return {"physical_accepted": len(accepted), "rendered": len(renders),
        "accepted_by_category": dict(Counter(r["task"]["target"]["name"] for r in accepted)),
        "outcomes": dict(outcomes), "rendered_frames": sum(r["frames"] for r in renders.values()),
        "physical_action_counts_30hz": dict(action_counts),
        "active_render_frames": active_frames,
        "physical_rgb_frames": sum((r["physics_states"] - 1) // 12 + 1 for r in accepted),
        "worker": worker, "worker_status": read(batch / "status.json", {})}


def run(args) -> None:
    batch = args.batch.resolve()
    manifest = read(batch / "manifest.json")
    if manifest.get("action_contract") != "differential_six_v1" or manifest.get("readiness") != "ready":
        raise ValueError("Supervisor requires a ready differential_six_v1 batch")
    runtime = batch / "runtime_snapshot"
    target = manifest["accepted_episode_target"]
    quotas = manifest["accepted_category_quotas"]
    pid = None
    restarts = 0
    started = time.time()
    history = deque()
    stopping = False

    def request_stop(signum, frame):
        nonlocal stopping
        stopping = True
        (batch / "STOP").touch()

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    def publish(phase, **extra):
        info = {"phase": phase, "supervisor_pid": os.getpid(), "isaac_pid": pid,
            "port": args.port, "started_unix_s": started, "updated_unix_s": time.time(),
            "restarts": restarts, "accepted_target": target, **extra}
        write(batch / "supervisor.json", info)
        print(json.dumps(info, ensure_ascii=False), flush=True)

    def completed(info):
        return info["physical_accepted"] == target and info["rendered"] == target and all(
            info["accepted_by_category"].get(name, 0) == quota for name, quota in quotas.items())

    with (batch / "supervisor.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            info = counts(batch)
            while not completed(info):
                if (batch / "STOP").exists():
                    publish("stopped", **info)
                    return
                log = batch / f"isaac_supervised_{restarts:02d}_{time.time_ns()}.log"
                record = subprocess.run([sys.executable, str(runtime / "launch_navigation_sim.py"),
                    "--isaac-root", str(args.isaac_root), "--port", str(args.port), "--log", str(log)],
                    capture_output=True, text=True, check=True, timeout=30)
                pid = json.loads(record.stdout)["pid"]
                publish("starting_isaac", isaac_log=str(log), **info)
                deadline = time.monotonic() + args.startup_timeout
                while True:
                    if not alive(pid):
                        break
                    if time.monotonic() > deadline:
                        raise TimeoutError("Dedicated Isaac did not become ready within the startup budget")
                    if (batch / "STOP").exists():
                        publish("stopped", **counts(batch))
                        return
                    with log.open("rb") as stream:
                        stream.seek(max(0, log.stat().st_size - 65536))
                        ready = b"app ready" in stream.read()
                    with socket.socket() as probe:
                        probe.settimeout(.5)
                        listening = probe.connect_ex(("127.0.0.1", args.port)) == 0
                    if ready and listening:
                        break
                    time.sleep(2)
                if alive(pid):
                    launched_at = time.time()
                    command = [sys.executable, str(runtime / "discrete_navigation_collection.py"), "launch",
                        "--batch", str(batch), "--isaac-root", str(args.isaac_root), "--port", str(args.port), "--phase", "all"]
                    launch = subprocess.run(command, capture_output=True, text=True, timeout=60)
                    # A timed-out acknowledgement can still have submitted a job.
                    # Never submit twice if the worker has already published progress.
                    fresh_status = (batch / "status.json").stat().st_mtime >= launched_at
                    if launch.returncode and not fresh_status:
                        raise RuntimeError(launch.stderr[-6000:])
                    publish("running", isaac_log=str(log), submission_stdout=launch.stdout.strip(), **counts(batch))
                    stopping_at = None
                    while alive(pid):
                        info = counts(batch)
                        now = time.time()
                        progress = info["rendered_frames"] + info["active_render_frames"]
                        history.append((now, progress))
                        while len(history) > 2 and history[1][0] < now - 300:
                            history.popleft()
                        eta = None
                        if info["physical_accepted"] == target and len(history) > 1:
                            elapsed, delta = now - history[0][0], progress - history[0][1]
                            if elapsed >= 60 and delta > 0:
                                eta = max(0, info["physical_rgb_frames"] - progress) / (delta / elapsed)
                        publish("stopping" if stopping or (batch / "STOP").exists() else "running",
                                isaac_log=str(log), eta_render_seconds=eta, **info)
                        phase = info["worker_status"].get("phase")
                        if phase in {"error", "restore_error"}:
                            raise RuntimeError(json.dumps(info["worker_status"], ensure_ascii=False))
                        if phase == "stopped":
                            publish("stopped", **info)
                            return
                        if completed(info) and phase == "phase_complete":
                            break
                        if (batch / "STOP").exists():
                            stopping_at = stopping_at or time.monotonic()
                            if time.monotonic() - stopping_at > 60:
                                publish("stopped_after_flush_timeout", **info)
                                return
                        time.sleep(args.poll_seconds)
                info = counts(batch)
                if completed(info):
                    break
                stop_instance(pid, args.port)
                pid = None
                restarts += 1
                history.clear()
                if restarts > args.max_restarts:
                    raise RuntimeError("Dedicated Isaac repeatedly exited; automatic restart budget exhausted")
                publish("restarting_after_exit", **info)
            publish("verifying", **info)
            result = subprocess.run([sys.executable, str(runtime / "discrete_navigation_collection.py"),
                "verify", "--batch", str(batch)], capture_output=True, text=True, check=True)
            verification = json.loads(result.stdout)
            write(batch / "final_validation.json", verification)
            publish("complete", verification=verification, **counts(batch))
        except BaseException:
            publish("error", traceback=traceback.format_exc(), **counts(batch))
            raise
        finally:
            stop_instance(pid, args.port)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--isaac-root", type=Path, default=Path("/home/ubuntu/isaacsim"))
    parser.add_argument("--port", type=int, default=8229)
    parser.add_argument("--max-restarts", type=int, default=5)
    parser.add_argument("--poll-seconds", type=float, default=15)
    parser.add_argument("--startup-timeout", type=float, default=180)
    parser.add_argument("--detach", action="store_true")
    args = parser.parse_args()
    if args.detach:
        command = [sys.executable, str(Path(__file__).resolve()), *[a for a in sys.argv[1:] if a != "--detach"]]
        with (args.batch / "supervisor.log").open("a") as stream:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream,
                stderr=subprocess.STDOUT, start_new_session=True)
        print(json.dumps({"supervisor_pid": process.pid, "batch": str(args.batch),
                          "log": str(args.batch / "supervisor.log")}))
    else:
        run(args)


if __name__ == "__main__":
    main()
