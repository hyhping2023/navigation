"""Publish live counts for one running navigation batch without controlling simulation."""

from __future__ import annotations

import argparse
import datetime
import json
import runpy
import time
from pathlib import Path


def monitor(batch: Path, interval: float) -> None:
    """Refresh one atomic progress artifact until the launched operation finishes."""
    store = runpy.run_path(str(batch / "runtime_snapshot/navigation_batch_store.py"))
    started = time.time()
    while True:
        try:
            spool = store["lookup_local_spool"](batch) if "lookup_local_spool" in store else None
            controls = spool or batch
            current = store["read_json"](controls / "status.json")
            summary = store["summarize_status"](batch)
            summary.update(
                updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                elapsed_wall_s=time.time() - started,
                current=current,
            )
            if (batch / "worker_progress.json").exists() and current.get("phase") in ["recording", "goal_preflight"]:
                summary["worker"] = store["read_json"](batch / "worker_progress.json")
            store["write_json"](controls / "live_status.json", summary)
            if current.get("phase") in ["error", "restore_error"]:
                return
            if (
                current.get("phase") in ["phase_complete", "stopped", "archive_pending"]
                and (controls / "last_run.json").exists()
            ):
                last = store["read_json"](controls / "last_run.json")
                if last.get("finished_unix_s", 0) >= started:
                    return
        except (OSError, ValueError, RuntimeError) as error:
            store["write_json"](batch / "monitor_error.json", {"error": repr(error), "unix_s": time.time()})
        time.sleep(interval)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", required=True, type=Path)
    parser.add_argument("--interval", type=float, default=10)
    args = parser.parse_args()
    monitor(args.batch, args.interval)
