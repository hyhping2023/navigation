"""Durable frozen evaluation: full test by default, explicit validation diagnostics."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone, timedelta
import fcntl
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time
import traceback

from .evaluation import read_json, write_json, summarize, sha256
from .manage import ROOT, start_planner, start_policy, stop_policy
from .server import PolicyClient


def remote(host, arguments):
    command = "cd " + shlex.quote(str(ROOT)) + " && " + shlex.join([str(x) for x in arguments])
    result = subprocess.run(["ssh", "-o", "BatchMode=yes", host, command],
                            text=True, capture_output=True, timeout=90)
    if result.returncode:
        raise RuntimeError(result.stdout + result.stderr)
    return result.stdout


def policy_ready():
    try:
        client = PolicyClient(timeout=3)
        try:
            return bool(client.health().get("ready"))
        finally:
            client.close()
    except (OSError, EOFError, RuntimeError):
        return False


def stop_stack():
    launch = ROOT / "kitchen_adapter/run/policy_launch.json"
    if launch.exists():
        record = read_json(launch)
        cmd = Path(f"/proc/{record['pid']}/cmdline")
        if cmd.exists() and b"kitchen_adapter.server" in cmd.read_bytes().split(b"\0"):
            stop_policy()
    planner = ROOT / "kitchen_adapter/run/planner.json"
    if planner.exists():
        record = read_json(planner)
        subprocess.run(["docker", "stop", "--time", "5", record["container"]],
                       stdout=subprocess.DEVNULL, check=False, timeout=30)


def ensure_policy(config):
    # Only this integration's recorded processes/containers are managed here.
    if not policy_ready():
        launch = ROOT / "kitchen_adapter/run/policy_launch.json"
        if launch.exists():
            record = read_json(launch)
            ready = Path(record["ready"])
            for _ in range(180):
                command = Path(f"/proc/{record['pid']}/cmdline")
                if not command.exists() or b"kitchen_adapter.server" not in command.read_bytes().split(b"\0"):
                    break
                if ready.exists() and read_json(ready).get("pid") == record["pid"] and policy_ready():
                    return
                time.sleep(1)
        stop_stack()
        start_planner(config)
        start_policy(config, gpu="0")
        for _ in range(240):
            if policy_ready():
                return
            time.sleep(1)
        raise TimeoutError("Model service did not become ready")


def stop_actor(host, python, pid, port):
    # Never match or terminate unrelated Kit processes.
    script = ("from pathlib import Path; import os,signal; "
              f"p=Path('/proc/{int(pid)}/cmdline'); "
              "a=p.read_bytes().split(b'\\0') if p.exists() else []; "
              f"expected=b'--/exts/isaacsim.code_editor.python_server/port={int(port)}'; "
              f"os.kill({int(pid)},signal.SIGTERM) if expected in a else None")
    remote(host, [python, "-c", script])


def port_available(host, python, port):
    script = ("import socket; s=socket.socket(); s.settimeout(2); "
              f"print(int(s.connect_ex(('127.0.0.1',{int(port)}))!=0)); s.close()")
    return remote(host, [python, "-c", script]).strip() == "1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--remote", default="fyp")
    parser.add_argument("--remote-python", default="/tmp/kitchen-nav-tools/bin/python")
    parser.add_argument("--port", type=int, default=8231)
    parser.add_argument("--validation", action="store_true", help="Run a frozen validation manifest, including explicitly marked short subsets")
    args = parser.parse_args()
    evaluation = args.evaluation.resolve()
    manifest = read_json(evaluation / "manifest.json")
    if args.validation:
        if manifest["split"] != "validation_same_layout":
            raise ValueError("--validation requires the original validation split")
    elif manifest["subset"] or manifest["purpose"] != "full_split" or manifest["split"] != "test_same_layout":
        raise ValueError("A complete unchanged test split manifest is required")
    lock = (evaluation / ".supervisor.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    config = evaluation / "config.json"
    logs = evaluation / "logs"
    logs.mkdir(exist_ok=True)
    write_json(evaluation / "supervisor_launch.json", {"pid":os.getpid(), "host":os.uname().nodename,
        "command":sys.argv, "started_at_utc":datetime.now(timezone.utc).isoformat()})
    tunnel = None
    actor = None
    started = time.time()

    def progress(phase, current=None, error=None):
        completed = [read_json(evaluation / "episodes" / c["id"] / "result.json") for c in manifest["cases"]
                     if (evaluation / "episodes" / c["id"] / "complete.json").exists()]
        state = read_json(evaluation / "status.json")
        factor = 13.6
        if state.get("simulation_time_s", 0) > 3:
            factor = state["wall_seconds"] / state["simulation_time_s"]
        remaining_sim = (len(manifest["cases"]) - len(completed)) * manifest["protocol"]["max_episode_seconds"]
        if current and state.get("case") == current:
            remaining_sim -= state.get("simulation_time_s", 0.)
        remaining_wall = max(0., remaining_sim * factor) + (len(manifest["cases"]) - len(completed)) * 70.
        value = {"phase":phase, "updated_at_utc":datetime.now(timezone.utc).isoformat(),
                 "completed_episodes":len(completed), "expected_episodes":len(manifest["cases"]),
                 "current_case":current, "runtime":state, "elapsed_wall_seconds":time.time()-started,
                 "outcomes":dict(Counter(r["outcome"] for r in completed)),
                 "remaining_wall_seconds_if_all_remaining_timeout":remaining_wall,
                 "eta_utc_if_all_remaining_timeout":(datetime.now(timezone.utc)+timedelta(seconds=remaining_wall)).isoformat(),
                 "parameters_changed_during_test":False, "policy_failures_are_counted":True,
                 "automatic_trial_retries":0}
        if error:
            value["error"] = error
        write_json(evaluation / "supervisor.json", value)

    try:
        for relative, expected in manifest["evaluation_source_sha256"].items():
            if sha256(ROOT / relative) != expected:
                raise RuntimeError("Frozen source changed: " + relative)
        ensure_policy(config)
        with (logs / "ssh_tunnel.log").open("a") as stream:
            tunnel = subprocess.Popen(["ssh", "-N", "-o", "BatchMode=yes", "-o", "ExitOnForwardFailure=yes",
                "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=3",
                "-R", "127.0.0.1:19543:127.0.0.1:19543", args.remote],
                stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        write_json(evaluation / "ssh_tunnel_launch.json", {"pid":tunnel.pid, "remote":args.remote})
        time.sleep(2)
        if tunnel.poll() is not None:
            raise RuntimeError("SSH tunnel failed; inspect logs/ssh_tunnel.log")
        for case in manifest["cases"]:
            marker = evaluation / "episodes" / case["id"] / "complete.json"
            if marker.exists():
                continue
            if (evaluation / "STOP").exists():
                progress("stopped")
                return
            ensure_policy(config)
            progress("launching_isaac", case["id"])
            write_json(evaluation / "status.json", {"phase":"starting_case", "case":case["id"]})
            kit_log = logs / (case["id"] + ".isaac.log")
            output = remote(args.remote, [args.remote_python, "-m", "kitchen_adapter.launch_isaac",
                "--port", args.port, "--log", kit_log, "--config", config])
            actor = json.loads(output)
            for _ in range(180):
                if kit_log.exists() and "app ready" in kit_log.read_text(errors="replace"):
                    break
                time.sleep(2)
            else:
                raise TimeoutError("Isaac startup timed out")
            submitted = remote(args.remote, [args.remote_python, "-m", "kitchen_adapter.manage", "submit-isaac",
                "--evaluation", evaluation, "--port", args.port, "--policy-port", "19543", "--episode-limit", "1"])
            (logs / (case["id"] + ".submission.log")).write_text(submitted)
            last_update = time.time()
            last_status = None
            while True:
                state = read_json(evaluation / "status.json")
                if marker.exists() and state["phase"] in ("incomplete", "completed"):
                    break
                if state["phase"] == "error":
                    raise RuntimeError(state.get("traceback", "Isaac runtime error"))
                encoded = json.dumps(state, sort_keys=True)
                if encoded != last_status:
                    last_update, last_status = time.time(), encoded
                if time.time() - last_update > 600:
                    raise TimeoutError("No physical evaluation progress for 10 minutes")
                if tunnel.poll() is not None:
                    raise RuntimeError("SSH tunnel exited during evaluation")
                progress("running", case["id"])
                time.sleep(10)
            for _ in range(30):
                if port_available(args.remote, args.remote_python, args.port):
                    break
                time.sleep(2)
            else:
                stop_actor(args.remote, args.remote_python, actor["pid"], args.port)
                time.sleep(5)
            actor = None
            progress("exporting", case["id"])
            environment = os.environ.copy()
            environment["MPLCONFIGDIR"] = str(evaluation / ".mplconfig")
            subprocess.run([sys.executable, "-m", "kitchen_adapter.report", "--evaluation", str(evaluation), "--videos"],
                           cwd=ROOT, env=environment, check=True, timeout=600)
            result = read_json(marker.parent / "result.json")
            print(json.dumps({"completed":case["id"], "outcome":result["outcome"],
                              "duration_sim_s":result["duration_sim_s"]}), flush=True)
            if result["outcome"] in ("policy_error", "policy_unavailable"):
                stop_stack()
        summarize(evaluation)
        progress("completed")
    except BaseException:
        progress("error", error=traceback.format_exc())
        raise
    finally:
        if actor is not None:
            try:
                stop_actor(args.remote, args.remote_python, actor["pid"], args.port)
            except Exception:
                pass
        if tunnel is not None and tunnel.poll() is None:
            tunnel.terminate()
        stop_stack()
        lock.close()


if __name__ == "__main__":
    main()
