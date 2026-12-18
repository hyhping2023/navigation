"""Resume sparse holes in a project-owned download; require upstream full SHA."""
import argparse
import errno
import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from recover_model import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    args = parser.parse_args()
    directory = args.model_dir.resolve()
    receipt_path = directory / "recovery_receipt.json"
    report = json.loads(receipt_path.read_text())
    upstream = json.loads((directory / "upstream_metadata.json").read_text())
    name = report["current_file"]
    spec = next(s for s in upstream["siblings"] if s["rfilename"] == name)
    partial = directory / (name + ".downloading")
    fd = os.open(partial, os.O_RDWR)
    holes = []
    position = 0
    while position < spec["size"]:
        try:
            data = os.lseek(fd, position, os.SEEK_DATA)
        except OSError as exc:
            if exc.errno != errno.ENXIO:
                raise
            holes.append((position, spec["size"]))
            break
        if data > position:
            holes.append((position, data))
        position = os.lseek(fd, data, os.SEEK_HOLE)
    report.update(status="resuming_sparse_ranges", pending_holes=holes)
    receipt_path.write_text(json.dumps(report, indent=2) + "\n")

    def fetch(bounds):
        a, b = bounds
        url = (f"https://huggingface.co/{report['repository']}/resolve/{report['revision']}/{name}"
               f"?download=true&resume_start={a}&nonce={time.time_ns()}")
        request = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b-1}"})
        with urllib.request.urlopen(request, timeout=30) as response:
            expected = f"bytes {a}-{b-1}/{spec['size']}"
            if response.status != 206 or response.headers.get("Content-Range") != expected:
                raise RuntimeError("Invalid exact range response")
            position = a
            while position < b:
                chunk = response.read(min(1024 * 1024, b - position))
                if not chunk or os.pwrite(fd, chunk, position) != len(chunk):
                    raise RuntimeError("Incomplete range")
                position += len(chunk)
        return list(bounds)

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            completed = list(pool.map(fetch, holes))
        os.fsync(fd)
        os.close(fd)
        actual = digest(partial)
        if partial.stat().st_size != spec["size"] or actual != spec["lfs"]["sha256"]:
            raise RuntimeError(f"Whole-file hash mismatch after range recovery: {actual}")
        partial.rename(directory / name)
        report["files"].append({"name": name, "method": "downloaded_and_range_resumed_verified",
                                "sha256": actual})
        report.update(status="recovered", downloaded_bytes=spec["size"], resumed_holes=completed)
        receipt_path.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({"status": "recovered", "sha256": actual, "resumed_holes": completed}), flush=True)
        return 0
    except Exception as exc:
        report.update(status="range_resume_failed", error=f"{type(exc).__name__}: {exc}")
        receipt_path.write_text(json.dumps(report, indent=2) + "\n")
        print(report["error"], flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
