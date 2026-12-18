"""Archive verified SSD episodes to NFS without importing or blocking Isaac Sim."""

from __future__ import annotations

import argparse
import fcntl
import os
import runpy
import shutil
import time
from pathlib import Path

IO = runpy.run_path(str(Path(__file__).with_name("navigation_io_utils.py")))


class ArchiveIntegrityError(RuntimeError):
    """Reject changed source data and conflicting or corrupt archive commits."""


def verify_commit(output: Path, expected: dict | None = None) -> dict:
    """Verify every committed artifact before acknowledging or reusing an archive."""
    commit = IO["read_json"](output / "complete.json")
    if not commit.get("committed") or (expected is not None and commit != expected):
        raise ArchiveIntegrityError(f"Conflicting archive commit: {output}")
    for name, digest in commit["source_hashes"].items():
        path = IO["safe_child"](output, name)
        if path.is_symlink() or IO["hash_file"](path) != digest:
            raise ArchiveIntegrityError(f"Archive checksum failed: {path}")
    return commit


def archive_episode(
    spool: Path, batch: Path, episode: str, *, cleanup: bool = True, budget: dict | None = None
) -> dict:
    """Copy one locally verified trajectory and atomically publish the final directory."""
    IO["check_name"](episode)
    source = spool / "episodes" / episode
    ready = IO["read_json"](source / "local_complete.json")
    final = batch / "renders" / episode
    receipt_path = spool / "receipts" / f"{episode}.json"
    started = time.perf_counter()
    with (spool / f".{episode}.archive.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if final.exists():
            verify_commit(final, ready)
        else:
            job = IO["read_json"](spool / "job.json")
            storage = job.get("storage", {})
            if shutil.disk_usage(batch).free < storage.get("min_free_gib", 20) * 1024**3:
                raise RuntimeError("Archive volume free-space reserve reached")
            generation = IO["hash_file"](source / "local_complete.json")[:20]
            incoming = batch / ".incoming" / f"{episode}.{generation}"
            incoming.mkdir(parents=True, exist_ok=True)
            additional = sum(
                (
                    max(0, IO["safe_child"](source, name).stat().st_size - (incoming / name).stat().st_size)
                    if (incoming / name).exists()
                    else IO["safe_child"](source, name).stat().st_size
                )
                for name in ready["source_hashes"]
            )
            used = budget["used"] if budget is not None else IO["folder_bytes"](batch)
            if used + additional + 8 * 1024**2 > storage.get("max_batch_gib", 200) * 1024**3:
                raise RuntimeError("Archive batch byte budget reached")
            for name, digest in ready["source_hashes"].items():
                original = IO["safe_child"](source, name)
                if original.is_symlink() or IO["hash_file"](original) != digest:
                    raise ArchiveIntegrityError(f"SSD checksum failed: {original}")
                target = IO["safe_child"](incoming, name)
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists() and IO["hash_file"](target) == digest:
                    continue
                temporary = target.with_name(target.name + ".copy.tmp")
                with original.open("rb") as reader, temporary.open("wb") as writer:
                    shutil.copyfileobj(reader, writer, length=1024 * 1024)
                    writer.flush()
                    os.fsync(writer.fileno())
                if IO["hash_file"](temporary) != digest:
                    raise ArchiveIntegrityError(f"Copied archive checksum failed: {temporary}")
                temporary.replace(target)
            for parent, _, _ in os.walk(incoming, topdown=False):
                IO["sync_directory"](Path(parent))
            IO["write_json"](incoming / "complete.json", ready)
            final.parent.mkdir(parents=True, exist_ok=True)
            # Both directories are on NFS; the SSD source is never renamed across volumes.
            incoming.rename(final)
            IO["sync_directory"](final.parent)
            IO["sync_directory"](incoming.parent)
            verify_commit(final, ready)
            if budget is not None:
                budget["used"] += additional + (final / "complete.json").stat().st_size
        receipt = {
            "episode": episode,
            "frames": ready["frames"],
            "archive": str(final),
            "complete_sha256": IO["hash_file"](final / "complete.json"),
            "wall_s": time.perf_counter() - started,
            "archived_unix_s": time.time(),
        }
        IO["write_json"](receipt_path, receipt)
        if cleanup:
            shutil.rmtree(source)
            IO["sync_directory"](source.parent)
        return receipt


def archive_ready(spool: Path, batch: Path, *, cleanup: bool = True, budget: dict | None = None) -> list[dict]:
    """Archive all local readiness markers, leaving partial episodes untouched."""
    results = []
    for ready in sorted((spool / "episodes").glob("*/local_complete.json")):
        results.append(archive_episode(spool, batch, ready.parent.name, cleanup=cleanup, budget=budget))
    return results


def write_archive_status(spool: Path, **fields: object) -> None:
    """Publish archive progress locally so network failures cannot hide the backlog."""
    receipts = [IO["read_json"](path) for path in (spool / "receipts").glob("*.json")]
    IO["write_json"](
        spool / "archive_status.json",
        {
            "archived_episodes": len(receipts),
            "archived_frames": sum(row["frames"] for row in receipts),
            "pending_local_episodes": len(list((spool / "episodes").glob("*/local_complete.json"))),
            "ssd_bytes": IO["folder_bytes"](spool),
            "updated_unix_s": time.time(),
            **fields,
        },
    )


def mirror_controls(spool: Path, batch: Path) -> None:
    """Mirror completed local control documents from the network-isolated process."""
    if (spool / "base_summary.json").exists() and (spool / "status.json").exists():
        summary = IO["read_json"](spool / "base_summary.json")
        base_ids = set(summary.pop("base_rendered_ids", []))
        receipts = [IO["read_json"](p) for p in (spool / "receipts").glob("*.json") if p.stem not in base_ids]
        summary["rendered_episodes"] += len(receipts)
        summary["rendered_frames"] += sum(row["frames"] for row in receipts)
        summary.update(current=IO["read_json"](spool / "status.json"), updated_unix_s=time.time())
        summary["phase"] = summary["current"]["phase"]
        for name, key in (("io_status.json", "io"), ("archive_status.json", "archive")):
            if (spool / name).exists():
                summary[key] = IO["read_json"](spool / name)
        IO["write_json"](spool / "live_status.json", summary)
    for name in (
        "status.json",
        "last_run.json",
        "scene_restore.json",
        "io_status.json",
        "live_status.json",
        "io_result.json",
    ):
        source = spool / name
        if source.exists():
            IO["write_json"](batch / name, IO["read_json"](source))
    if (batch / "STOP").exists():
        (spool / "STOP").touch()


def reconcile_archive_completion(spool: Path) -> None:
    """Complete a previously pending archive only after producer shutdown and all receipts."""
    if not (spool / "run_finished.json").exists() or not (spool / "producer_done.json").exists():
        return
    producer = IO["read_json"](spool / "producer_done.json")
    if producer.get("stopped") or not all(
        (spool / "receipts" / f"{name}.json").exists() for name in producer["episodes"]
    ):
        return
    status_path = spool / "status.json"
    if status_path.exists():
        status = IO["read_json"](status_path)
        if status.get("phase") == "archive_pending":
            status["phase"] = "phase_complete"
            status["archive_completed_unix_s"] = time.time()
            IO["write_json"](status_path, status)


def run_archive(spool: Path, batch: Path, *, watch: bool, cleanup: bool) -> None:
    """Run an exclusive archive daemon with local error reporting and retry."""
    spool.mkdir(parents=True, exist_ok=True)
    with (spool / ".archive_daemon.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        budget = {"used": None}
        while True:
            try:
                write_archive_status(spool, state="archiving", error=None)
                if budget["used"] is None:
                    budget["used"] = IO["folder_bytes"](batch)
                archive_ready(spool, batch, cleanup=cleanup, budget=budget)
                write_archive_status(spool, state="idle", error=None)
                reconcile_archive_completion(spool)
                mirror_controls(spool, batch)
                if not watch or (spool / "run_finished.json").exists() or (spool / "ARCHIVE_STOP").exists():
                    return
                pid = IO["read_json"](spool / "job.json").get("producer_pid")
                if pid is not None and not Path(f"/proc/{pid}").exists():
                    write_archive_status(spool, state="producer_exited", error=None)
                    return
            except ArchiveIntegrityError as error:
                write_archive_status(spool, state="failed", error=repr(error))
                raise
            except (OSError, RuntimeError, ValueError) as error:
                write_archive_status(spool, state="retrying", error=repr(error))
                if not watch:
                    raise
                if (spool / "ARCHIVE_STOP").exists():
                    return
            time.sleep(1)


def main() -> None:
    """Parse a standalone archive invocation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spool", required=True, type=Path)
    parser.add_argument("--batch", required=True, type=Path)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--keep-local", action="store_true")
    args = parser.parse_args()
    run_archive(args.spool, args.batch, watch=args.watch, cleanup=not args.keep_local)


if __name__ == "__main__":
    main()
