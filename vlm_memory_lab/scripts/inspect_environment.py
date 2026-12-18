"""Read-only M0 inventory and safetensors structural validation (no model import)."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as metadata
import json
import math
import struct
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def command(args: list[str]) -> dict:
    p = subprocess.run(args, text=True, capture_output=True)
    return {"exit_code": p.returncode, "stdout": p.stdout.strip(), "stderr": p.stderr.strip()}


def check_weights(directory: Path) -> dict:
    index = json.loads((directory / "model.safetensors.index.json").read_text())
    weight_map = index["weight_map"]
    sizes = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8,
             "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1,
             "F8_E4M3": 1, "F8_E5M2": 1}
    shards = []
    for name in sorted(set(weight_map.values())):
        path = directory / name
        item = {"name": name, "exists": path.is_file(), "errors": []}
        try:
            with path.open("rb") as stream:
                header_length = struct.unpack("<Q", stream.read(8))[0]
                if not 0 < header_length < 128 * 1024 * 1024:
                    raise ValueError(f"Invalid safetensors header length {header_length}")
                header = json.loads(stream.read(header_length))
            tensors = {k: v for k, v in header.items() if k != "__metadata__"}
            intervals = sorted((v["data_offsets"][0], v["data_offsets"][1], k)
                               for k, v in tensors.items())
            expected_payload = max((b for _, b, _ in intervals), default=0)
            actual_payload = path.stat().st_size - 8 - header_length
            if actual_payload != expected_payload:
                item["errors"].append(f"payload_length: actual={actual_payload}, expected={expected_payload}")
            previous_end = 0
            for start, end, key in intervals:
                info = tensors[key]
                if start != previous_end or end < start:
                    item["errors"].append(f"invalid_or_noncontiguous_offsets: {key}")
                previous_end = end
                if info["dtype"] not in sizes:
                    item["errors"].append(f"unsupported_dtype: {key}:{info['dtype']}")
                elif math.prod(info["shape"]) * sizes[info["dtype"]] != end - start:
                    item["errors"].append(f"shape_byte_mismatch: {key}")
                if weight_map.get(key) != name:
                    item["errors"].append(f"index_shard_mismatch: {key}")
            missing = [k for k, v in weight_map.items() if v == name and k not in tensors]
            item.update(bytes=path.stat().st_size, header_bytes=header_length,
                        expected_file_bytes=8 + header_length + expected_payload,
                        tensor_count=len(tensors), missing_index_keys=missing,
                        sha256=digest(path))
            if missing:
                item["errors"].append("missing_index_keys")
        except Exception as exc:
            item["errors"].append(f"{type(exc).__name__}: {exc}")
        item["passed"] = not item["errors"]
        shards.append(item)
    return {"path": str(directory), "index_sha256": digest(directory / "model.safetensors.index.json"),
            "indexed_tensors": len(weight_map), "shards": shards,
            "structural_integrity_passed": all(x["passed"] for x in shards),
            "partial_files": [p.name for p in directory.glob("*.part")],
            "model_loaded": False, "inference_calls": 0}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "memory-bench/weights/InternVL3_5-4B")
    args = parser.parse_args()
    baseline = json.loads((ROOT / "vlm_memory_lab/environment_audit_20261114.json").read_text())
    protected = {name: {"sha256": digest(ROOT / name), "expected": expected}
                 for name, expected in baseline["protected_before_sha256"].items()}
    for item in protected.values():
        item["unchanged"] = item["sha256"] == item["expected"]
    packages = {d.metadata["Name"]: d.version for d in metadata.distributions()
                if d.metadata.get("Name", "").lower().startswith(
                    ("isaaclab", "isaacsim", "torch", "newton", "warp", "transformers", "safetensors", "pillow"))}
    lab_commit = command(["git", "-C", "/home/ubuntu/IsaacLab", "rev-parse", "HEAD"])
    weights = check_weights(args.model_dir.resolve())
    report = {"created_utc": datetime.now(timezone.utc).isoformat(), "scope": "M0_read_only",
              "workspace": str(ROOT), "python": sys.version, "executable": sys.executable,
              "packages": packages, "isaaclab_commit": lab_commit,
              "gpu_snapshot": command(["nvidia-smi", "--query-gpu=index,uuid,name,driver_version,memory.total,memory.used,utilization.gpu", "--format=csv,noheader"]),
              "protected_files": protected, "model": weights,
              "checks": {"python_312": sys.version_info[:2] == (3, 12),
                         "isaacsim_6200": packages.get("isaacsim") == "6.2.0.0",
                         "pinned_lab_commit": lab_commit["stdout"] == baseline["environment"]["installation_commit"],
                         "protected_unchanged": all(x["unchanged"] for x in protected.values()),
                         "model_structure": weights["structural_integrity_passed"]},
              "simulation_starts": 0, "navigation_runs": 0, "training_runs": 0}
    report["all_checks_passed"] = all(report["checks"].values())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "checks": report["checks"],
                      "model_errors": {s["name"]: s["errors"] for s in weights["shards"]}}, ensure_ascii=False))
    return 0 if report["all_checks_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
