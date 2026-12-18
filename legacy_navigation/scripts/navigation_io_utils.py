"""Provide durable local files and safe paths for the navigation I/O pipeline."""

from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import uuid
from pathlib import Path


def sync_directory(path: Path) -> None:
    """Flush directory entries before acknowledging a durable checkpoint."""
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def write_json(path: Path, value: dict | list) -> None:
    """Atomically replace and sync a JSON document and its directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("w") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
        sync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def hash_file(path: Path) -> str:
    """Compute a file checksum using bounded memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    """Read one complete published JSON document."""
    return json.loads(path.read_text())


def check_name(name: str) -> str:
    """Accept one relative identifier without parent traversal."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) or name in {".", ".."}:
        raise ValueError(f"Invalid episode identifier: {name!r}")
    return name


def safe_child(root: Path, name: str) -> Path:
    """Resolve an artifact path confined to its supplied root."""
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ValueError(f"Invalid artifact path: {name!r}")
    path = root / relative
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Artifact escapes output root: {name!r}")
    return path


def folder_bytes(root: Path) -> int:
    """Count local regular files while permitting concurrent archive cleanup."""
    total = 0
    for parent, _, files in os.walk(root):
        for name in files:
            path = Path(parent) / name
            try:
                if not path.is_symlink():
                    total += path.stat().st_size
            except FileNotFoundError:
                continue
    return total


def default_spool_root() -> Path:
    """Return the configurable host-local spool registry location."""
    return Path(os.environ.get("NAV_CAPTURE_SPOOL_ROOT", str(Path.home() / "navigation_spool")))


def registry_path(batch: Path) -> Path:
    """Derive a local registry key without accessing the shared filesystem."""
    key = hashlib.sha256(os.path.abspath(batch).encode()).hexdigest()[:24]
    return default_spool_root() / "registry" / f"{key}.json"


def register_spool(batch: Path, spool: Path) -> None:
    """Publish the local control directory for command-line status and STOP."""
    write_json(
        registry_path(batch), {"batch": os.path.abspath(batch), "spool": str(spool), "host": socket.gethostname()}
    )


def lookup_spool(batch: Path) -> Path | None:
    """Find host-local controls without statting the NFS batch directory."""
    path = registry_path(batch)
    if not path.exists():
        return None
    value = read_json(path)
    if value.get("host") != socket.gethostname() or value.get("batch") != os.path.abspath(batch):
        return None
    spool = Path(value["spool"])
    return spool if spool.exists() else None
