"""Read-only snapshots of an active evaluation's measured states; never alter control."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def active_rollout_frame(task):
    coroutine = task.get_coro()
    for _ in range(30):
        frame = getattr(coroutine, "cr_frame", None) or getattr(coroutine, "gi_frame", None)
        if frame is not None and frame.f_code.co_name == "run_case":
            return frame
        coroutine = getattr(coroutine, "cr_await", None) or getattr(coroutine, "gi_yieldfrom", None)
        if coroutine is None:
            return None
    return None


def persist(folder: Path, states: np.ndarray, commands: np.ndarray):
    folder.mkdir(parents=True, exist_ok=True)
    temporary = folder / "trajectory.npz.tmp"
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, states=states, commands=commands)
    temporary.replace(folder / "trajectory.npz")
    import json
    status = {"committed_test_result": False, "purpose": "read-only progress snapshot",
              "physics_states": len(states), "simulation_time_s": float(states[-1, 1]),
              "observed_at_utc": datetime.now(timezone.utc).isoformat()}
    path = folder / "snapshot.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(status, indent=2) + "\n")
    temporary.replace(path)


async def monitor(task, evaluation_path: str, interval_seconds: float = 30):
    root = Path(evaluation_path) / "live"
    while not task.done():
        frame = active_rollout_frame(task)
        if frame is not None:
            local = frame.f_locals
            rows = local.get("rows", [])
            if rows:
                states = np.asarray(rows).copy()
                commands = np.asarray(local["commands"]).copy()
                folder = root / local["case"]["id"]
                await asyncio.to_thread(persist, folder, states, commands)
        frame = None
        await asyncio.sleep(interval_seconds)
