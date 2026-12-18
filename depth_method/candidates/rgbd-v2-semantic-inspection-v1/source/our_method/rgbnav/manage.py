"""Independent policy and dedicated Isaac process lifecycle."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from .evaluation import prepare, read_json, write_json

ROOT = Path(__file__).resolve().parents[1]


def start_policy(config, gpu="0", port=19553, diagnostics=None):
    run = ROOT/"run"
    run.mkdir(exist_ok=True)
    ready = run/"policy_ready.json"
    ready.unlink(missing_ok=True)
    command = [str(ROOT/".venv/bin/python"), "-m", "rgbnav.server", "--config", str(config),
               "--device", "cuda:0", "--port", str(port), "--ready", str(ready)]
    if diagnostics:
        command += ["--diagnostics", str(diagnostics)]
    environment = os.environ.copy()
    environment.update(CUDA_VISIBLE_DEVICES=gpu, PYTHONUNBUFFERED="1", OMP_NUM_THREADS="8")
    with (run/"policy.log").open("w") as stream:
        process = subprocess.Popen(command, cwd=ROOT, env=environment, stdin=subprocess.DEVNULL,
                                   stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    record = {"pid": process.pid, "ready": str(ready), "command": command}
    write_json(run/"policy_launch.json", record)
    return record


def stop_policy():
    path = ROOT/"run/policy_launch.json"
    if not path.exists():
        return
    record = read_json(path)
    cmd = Path(f"/proc/{record['pid']}/cmdline")
    if cmd.exists() and b"rgbnav.server" in cmd.read_bytes().split(b"\0"):
        os.kill(record["pid"], signal.SIGTERM)


def submit(evaluation, isaac_root, port, policy_port, episode_limit=None):
    from .server import PolicyClient
    client = PolicyClient(port=policy_port, timeout=10)
    try:
        if not client.health().get("ready"):
            raise RuntimeError("RGB policy is not ready")
    finally:
        client.close()
    payload = ("import asyncio,sys\n"+f"sys.path.insert(0,{str(ROOT)!r})\n"
               "from rgbnav.isaac_runtime import run_evaluation\n"
               f"our_rgbnav_task=asyncio.ensure_future(run_evaluation({str(evaluation)!r},policy_port={policy_port},limit={episode_limit!r},quit_app=True))\n")
    subprocess.run([sys.executable, str(isaac_root/"skills/isaac-sim-remote/scripts/isaacsim_send.py"),
                    "--host", "127.0.0.1", "--port", str(port), "--context", "our_method_validation",
                    "--fire-and-forget", "--execution-timeout", "0", "--timeout", "30", payload], check=True)
    return {"scheduled": True, "evaluation": str(evaluation)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="operation", required=True)
    a = sub.add_parser("prepare")
    a.add_argument("--output", type=Path, required=True)
    a.add_argument("--config", type=Path, default=ROOT/"config/method.json")
    a.add_argument("--split", default="val")
    a.add_argument("--limit", type=int, default=2)
    a.add_argument("--seconds", type=float, default=20.)
    a.add_argument("--case-ids", nargs="+")
    a.add_argument("--development", action="store_true", help="Label explicit-ID diagnostic replays; not a fresh test result")
    a = sub.add_parser("submit-isaac")
    a.add_argument("--evaluation", type=Path, required=True)
    a.add_argument("--isaac-root", type=Path, default=Path.home()/"isaacsim")
    a.add_argument("--port", type=int, default=8233)
    a.add_argument("--policy-port", type=int, default=19553)
    a.add_argument("--episode-limit", type=int)
    args = p.parse_args()
    if args.operation == "prepare":
        result = prepare(args.output, args.split, args.config, args.limit, args.seconds, args.case_ids, args.development)
        print(json.dumps({"prepared": len(result["cases"]), "output": str(args.output)}))
    else:
        print(json.dumps(submit(args.evaluation, args.isaac_root, args.port, args.policy_port, args.episode_limit)))


if __name__ == "__main__":
    main()
