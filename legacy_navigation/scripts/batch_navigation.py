"""Prepare, launch, stop and inspect resumable Isaac Sim navigation recordings."""

from __future__ import annotations

import argparse
import json
import runpy
import subprocess
import sys
from pathlib import Path


def load_store() -> dict:
    """Load the adjacent offline batch utilities."""
    return runpy.run_path(str(Path(__file__).with_name("navigation_batch_store.py")))


def launch_job(
    batch: Path,
    isaac_root: Path,
    *,
    phase: str,
    limit: int | None,
    resume: bool,
    host: str = "127.0.0.1",
    port: int = 8226,
) -> None:
    """Schedule an exclusive asynchronous batch operation through the local Isaac server."""
    if host not in ["127.0.0.1", "localhost", "::1"]:
        raise ValueError("The live Python control interface must remain on loopback")
    store = load_store()
    store["validate_sources"](batch)
    spool = store["lookup_local_spool"](batch)
    if resume:
        (batch / "STOP").unlink(missing_ok=True)
        if spool is not None:
            (spool / "STOP").unlink(missing_ok=True)
    elif (batch / "STOP").exists() or (spool is not None and (spool / "STOP").exists()):
        raise RuntimeError("Stop flag is present; use resume to explicitly clear it")
    runtime = batch / "runtime_snapshot/bulk_navigation_runtime.py"
    payload = (
        "import asyncio,runpy\n"
        f"bulk_namespace=runpy.run_path({str(runtime)!r})\n"
        f"bulk_job_task=asyncio.ensure_future(bulk_namespace['run_batch']({str(batch)!r},"
        f"phase={phase!r},limit={limit!r}))\n"
    )
    client = isaac_root / "skills/isaac-sim-remote/scripts/isaacsim_send.py"
    subprocess.run(
        [
            sys.executable,
            str(client),
            "--host",
            host,
            "--port",
            str(port),
            "--context",
            "bulk_" + batch.name.replace("-", "_"),
            "--fire-and-forget",
            "--execution-timeout",
            "0",
            "--timeout",
            "30",
            payload,
        ],
        check=True,
    )
    print(
        json.dumps(
            {
                "batch": str(batch),
                "phase": phase,
                "limit": limit,
                "status_command": f"{sys.executable} {Path(__file__)} status --batch {batch}",
            }
        )
    )


def main() -> None:
    """Parse offline preparation and local simulator control commands."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Create a new batch without starting recording")
    prepare.add_argument("--workspace", type=Path, required=True)
    prepare.add_argument("--config", type=Path)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--episodes", type=int)
    prepare.add_argument("--seed", type=int)
    prepare.add_argument("--purpose", choices=["production", "smoke"], default="production")
    for command in ["launch", "resume"]:
        item = commands.add_parser(command, help="Start or resume a phase in the running Isaac process")
        item.add_argument("--batch", type=Path, required=True)
        item.add_argument("--isaac-root", type=Path, required=True)
        item.add_argument("--phase", choices=["record", "render", "all"], default="all")
        item.add_argument("--limit", type=int)
        item.add_argument("--host", default="127.0.0.1")
        item.add_argument("--port", type=int, default=8226)
    for command in ["status", "stop", "verify", "archive"]:
        item = commands.add_parser(command)
        item.add_argument("--batch", type=Path, required=True)
    arguments = parser.parse_args()
    store = load_store()
    if arguments.command == "prepare":
        config = arguments.config or arguments.workspace / "config/bulk_collection.json"
        result = store["prepare_batch"](
            arguments.workspace,
            config,
            arguments.output,
            count=arguments.episodes,
            seed=arguments.seed,
            purpose=arguments.purpose,
        )
        print(
            json.dumps(
                {
                    "output": str(arguments.output),
                    "task_count": result["task_count"],
                    "targets": result["target_counts"],
                    "splits": result["split_counts"],
                    "purpose": result["purpose"],
                    "started": False,
                },
                ensure_ascii=False,
            )
        )
    elif arguments.command in ["launch", "resume"]:
        launch_job(
            arguments.batch,
            arguments.isaac_root,
            phase=arguments.phase,
            limit=arguments.limit,
            resume=arguments.command == "resume",
            host=arguments.host,
            port=arguments.port,
        )
    elif arguments.command == "stop":
        spool = store["lookup_local_spool"](arguments.batch)
        ((spool or arguments.batch) / "STOP").touch()
        print("Stop requested; the active job will flush and restore its scene at a bounded checkpoint.")
    elif arguments.command == "archive":
        spool = store["lookup_local_spool"](arguments.batch)
        if spool is None:
            raise RuntimeError("No local SSD spool is registered for this batch")
        subprocess.run(
            [
                "/usr/bin/python3",
                str(spool / "inputs/runtime_snapshot/archive_navigation_spool.py"),
                "--spool",
                str(spool),
                "--batch",
                str(arguments.batch),
            ],
            check=True,
        )
    elif arguments.command == "verify":
        store["validate_sources"](arguments.batch)
        attempts = store["collect_attempts"](arguments.batch)
        for complete in (arguments.batch / "renders").glob("*/complete.json"):
            item = store["read_json"](complete)
            if any(
                store["hash_file"](complete.parent / name) != digest for name, digest in item["source_hashes"].items()
            ):
                raise RuntimeError(f"Render checksum failed: {complete.parent}")
        print(
            json.dumps(
                {
                    "sources_valid": True,
                    "physical_tasks": len(attempts),
                    "status": store["summarize_status"](arguments.batch),
                },
                ensure_ascii=False,
            )
        )
    else:
        print(json.dumps(store["summarize_status"](arguments.batch), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
