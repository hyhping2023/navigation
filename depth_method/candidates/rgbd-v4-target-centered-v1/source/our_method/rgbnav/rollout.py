"""Durable frozen evaluation: full test by default, explicit validation diagnostics."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone, timedelta
import fcntl
import hashlib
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
from .manage import ROOT, start_policy, stop_policy
from .server import PolicyClient


def remote(host, arguments):
    command = "cd " + shlex.quote(str(ROOT)) + " && " + shlex.join([str(x) for x in arguments])
    result = subprocess.run(["ssh", "-o", "BatchMode=yes", host, command],
                            text=True, capture_output=True, timeout=90)
    if result.returncode:
        raise RuntimeError(result.stdout + result.stderr)
    return result.stdout


def policy_ready(config=None):
    try:
        client = PolicyClient(timeout=3)
        try:
            health=client.health()
            expected=hashlib.sha256(json.dumps(read_json(config),sort_keys=True).encode()).hexdigest() if config else None
            return bool(health.get('ready') and (expected is None or health.get('config_sha256')==expected))
        finally:
            client.close()
    except (OSError, EOFError, RuntimeError):
        return False


def stop_stack():
    launch = ROOT / "run/policy_launch.json"
    if launch.exists():
        record = read_json(launch)
        cmd = Path(f"/proc/{record['pid']}/cmdline")
        if cmd.exists() and b"rgbnav.server" in cmd.read_bytes().split(b"\0"):
            stop_policy()


def ensure_policy(config):
    # Only this integration's recorded processes/containers are managed here.
    if not policy_ready(config):
        launch = ROOT / "run/policy_launch.json"
        if launch.exists():
            record = read_json(launch)
            ready = Path(record["ready"])
            for _ in range(180):
                command = Path(f"/proc/{record['pid']}/cmdline")
                if not command.exists() or b"rgbnav.server" not in command.read_bytes().split(b"\0"):
                    break
                if ready.exists() and read_json(ready).get("pid") == record["pid"] and policy_ready(config):
                    return
                time.sleep(1)
        stop_stack()
        start_policy(config, gpu="0", diagnostics=config.parent/"policy_outputs")
        for _ in range(240):
            if policy_ready(config):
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


def validate_manifest(manifest, *, validation=False, test_subset=False, development=False):
    if sum((validation, test_subset, development)) > 1:
        raise ValueError("Choose validation or test subset, not both")
    if development:
        ids = [case['id'] for case in manifest['cases']]
        if (manifest['purpose'] != 'development_replay'
                or manifest['split'] not in ('test_same_layout', 'validation_same_layout')
                or not ids or len(set(ids)) != len(ids)
                or manifest['case_selection'].get('explicit_ids') != ids
                or not 0. < manifest['protocol']['max_episode_seconds'] <= 120.):
            raise ValueError('--development requires frozen explicit development cases')
    elif validation:
        if manifest["split"] != "validation_same_layout":
            raise ValueError("--validation requires the original validation split")
    elif test_subset:
        ids = [case["id"] for case in manifest["cases"]]
        if (manifest["split"] != "test_same_layout" or not manifest["subset"]
                or manifest["purpose"] != "test_subset"
                or not 0 < len(ids) < manifest["source_split_cases"]
                or len(set(ids)) != len(ids)
                or manifest["case_selection"].get("selected_ids") != ids
                or manifest["protocol"]["max_episode_seconds"] != 120.):
            raise ValueError("--test-subset requires frozen original test IDs and unchanged 120s protocol")
    elif manifest["subset"] or manifest["purpose"] != "full_split" or manifest["split"] != "test_same_layout":
        raise ValueError("A complete unchanged test split manifest is required; use --test-subset explicitly for a frozen subset")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--remote", default="fyp")
    parser.add_argument("--remote-python", default="/tmp/kitchen-nav-tools/bin/python")
    parser.add_argument("--port", type=int, default=8233)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--validation", action="store_true", help="Run frozen short validation subsets")
    mode.add_argument("--test-subset", action="store_true", help="Run an explicitly requested frozen test subset")
    mode.add_argument("--development", action="store_true", help="Run explicitly labeled diagnostic cases")
    args = parser.parse_args()
    evaluation = args.evaluation.resolve()
    manifest = read_json(evaluation / "manifest.json")
    validate_manifest(manifest, validation=args.validation, test_subset=args.test_subset, development=args.development)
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
                "-R", "127.0.0.1:19553:127.0.0.1:19553", args.remote],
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
            output = remote(args.remote, [args.remote_python, "-m", "rgbnav.launch_isaac",
                "--port", args.port, "--log", kit_log, "--config", config])
            actor = json.loads(output)
            for _ in range(180):
                if kit_log.exists() and "app ready" in kit_log.read_text(errors="replace"):
                    break
                time.sleep(2)
            else:
                raise TimeoutError("Isaac startup timed out")
            submitted = remote(args.remote, [args.remote_python, "-m", "rgbnav.manage", "submit-isaac",
                "--evaluation", evaluation, "--port", args.port, "--policy-port", "19553", "--episode-limit", "1"])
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
            subprocess.run([sys.executable, "-m", "rgbnav.report", "--evaluation", str(evaluation), "--videos"],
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
