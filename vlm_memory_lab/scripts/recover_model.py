"""Recover a truncated candidate into this project, preserving all old files."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
REPO = "OpenGVLab/InternVL3_5-4B"
REVISION = "481f6e32467eab4e922ccd7fd6cf420441a62331"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    dest = args.output_dir.resolve()
    if dest.exists():
        raise RuntimeError("Use a new recovery directory")
    dest.mkdir(parents=True)
    old = ROOT / "memory-bench/weights/InternVL3_5-4B"
    report = {"started_utc": datetime.now(timezone.utc).isoformat(), "repository": REPO,
              "revision": REVISION, "status": "metadata", "source": str(old), "output": str(dest),
              "files": [], "original_files_modified": False}
    start = time.perf_counter()

    def save():
        report["elapsed_seconds"] = time.perf_counter() - start
        (dest / "recovery_receipt.json").write_text(json.dumps(report, indent=2) + "\n")

    save()
    try:
        with urllib.request.urlopen(f"https://huggingface.co/api/models/{REPO}/revision/{REVISION}?blobs=true", timeout=30) as r:
            upstream = json.load(r)
        (dest / "upstream_metadata.json").write_text(json.dumps(upstream, indent=2) + "\n")
        for spec in upstream["siblings"]:
            name = spec["rfilename"]
            if "/" in name or name.endswith(".safetensors"):
                continue
            source = old / name
            if not source.is_file():
                continue
            data = source.read_bytes()
            def small_digest(payload):
                if spec.get("lfs"):
                    return hashlib.sha256(payload).hexdigest()
                return hashlib.sha1(b"blob " + str(len(payload)).encode() + b"\0" + payload).hexdigest()
            expected_small = spec.get("lfs", {}).get("sha256", spec["blobId"])
            got = small_digest(data)
            if got == expected_small:
                shutil.copy2(source, dest / name)
                report["files"].append({"name": name, "method": "verified_copy", "upstream_digest": got})
            elif name.endswith((".py", ".json", ".txt", ".jinja")):
                with urllib.request.urlopen(f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}", timeout=30) as r:
                    data = r.read()
                got = small_digest(data)
                if got != expected_small:
                    raise RuntimeError(f"Upstream small file hash mismatch: {name}")
                (dest / name).write_bytes(data)
                report["files"].append({"name": name, "method": "downloaded_verified", "upstream_digest": got})
        for spec in upstream["siblings"]:
            name = spec["rfilename"]
            if not name.endswith(".safetensors"):
                continue
            source, target = old / name, dest / name
            expected = spec["lfs"]["sha256"]
            if source.stat().st_size == spec["size"] and digest(source) == expected:
                target.symlink_to(source)
                report["files"].append({"name": name, "method": "read_only_source_reference", "sha256": expected})
                save()
                continue
            part = dest / (name + ".downloading")
            url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}?download=true&validation=full"
            report.update(status="downloading", current_file=name, downloaded_bytes=0, expected_bytes=spec["size"])
            save()
            if args.workers > 1:
                # The truncated file can contribute a prefix; the complete upstream
                # SHA-256 is still mandatory before this candidate becomes usable.
                shutil.copyfile(source, part)
                prefix = source.stat().st_size
                fd = os.open(part, os.O_RDWR)
                os.ftruncate(fd, spec["size"])
                report["downloaded_bytes"] = prefix
                chunk_size = 32 * 1024 * 1024
                ranges = [(a, min(a + chunk_size, spec["size"]) - 1)
                          for a in range(prefix, spec["size"], chunk_size)]

                def fetch(bounds):
                    a, b = bounds
                    request = urllib.request.Request(url + f"&range_start={a}", headers={"Range": f"bytes={a}-{b}"})
                    with urllib.request.urlopen(request, timeout=60) as response:
                        if response.status != 206 or response.headers.get("Content-Range") != f"bytes {a}-{b}/{spec['size']}":
                            raise RuntimeError("Server did not honor exact byte range")
                        position = a
                        while position <= b:
                            block = response.read(min(4 * 1024 * 1024, b - position + 1))
                            if not block:
                                raise RuntimeError("Truncated range response")
                            n = os.pwrite(fd, block, position)
                            if n != len(block):
                                raise RuntimeError("Short disk write")
                            position += n
                    return b - a + 1

                try:
                    with ThreadPoolExecutor(max_workers=args.workers) as pool:
                        for future in as_completed([pool.submit(fetch, pair) for pair in ranges]):
                            report["downloaded_bytes"] += future.result()
                            save()
                finally:
                    os.close(fd)
            else:
                with urllib.request.urlopen(url, timeout=60) as response, part.open("xb") as stream:
                    total = 0
                    while True:
                        block = response.read(8 * 1024 * 1024)
                        if not block:
                            break
                        stream.write(block)
                        total += len(block)
                        report["downloaded_bytes"] = total
                        save()
                        if time.perf_counter() - start > 420:
                            raise TimeoutError("Recovery time budget exceeded; partial file preserved")
            if part.stat().st_size != spec["size"] or digest(part) != expected:
                raise RuntimeError(f"Downloaded shard failed length/SHA-256: {name}")
            part.rename(target)
            report["files"].append({"name": name, "method": "downloaded_verified", "sha256": expected})
        report["status"] = "recovered"
        save()
        print(json.dumps({"status": "recovered", "output": str(dest)}), flush=True)
        return 0
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        save()
        print(json.dumps({"status": "failed", "error": report["error"]}), flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
