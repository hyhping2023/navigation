"""Prune explicitly retired render intermediates while preserving trajectories and reference videos."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path


def compute_hash(path: Path) -> str:
    """Hash a file before its authorized removal."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def clean_data(root: Path, *, apply: bool = False) -> dict:
    """Prune a fixed allowlist and record every removed file and its checksum."""
    if root.name != "l1_navigation_rgbd_v1" or not (root / "manifests/environment_current.json").exists():
        raise ValueError("This maintenance action is scoped to the established L1 navigation dataset")
    pilot = root / "batches/random_pilot_20261017"
    references = json.loads((pilot / "videos.json").read_text())
    protected = [Path(item["video"]) for item in references]
    protected.extend([pilot / "reference_all.mp4", root / "calibration/front_rgbd.json"])
    if len(references) != 6 or any(not path.exists() for path in protected):
        raise RuntimeError("Current reference artifacts are incomplete; refuse cleanup")
    groups = []
    for modality in ["rgb", "depth_mm", "third_person"]:
        groups.append(
            (
                root / "episodes/demo_20261017T084332Z" / modality,
                "Retired pre-wall-repair baseline images; physics trace and full reference video retained",
            )
        )
    groups.append(
        (
            root / "episodes/demo_20261017T102323Z/third_person",
            "Historical full-resolution overview frames; RGB-D, physics and combined video retained",
        )
    )
    for trial in ["render_r0_n1", "render_r1_n2", "render_r2_n2", "render_r3_n1"]:
        for episode in sorted((pilot / "benchmarks" / trial).glob("pilot_*")):
            for modality in ["rgb", "depth_mm", "third_person"]:
                groups.append(
                    (
                        episode / modality,
                        "Completed timing experiment intermediates; reports and sampled pose metadata retained",
                    )
                )
    groups.append(
        (
            root / "replay/demo_20261017T084332Z_quality_v2",
            "Superseded DLAA visual replay; physical source, optimized reference and metrics retained",
        )
    )
    window = root / "validation/window_flicker"
    for parent in [window / "sampling_ab", window / "far_ab"]:
        if parent.exists():
            for child in parent.iterdir():
                if child.is_dir() and child.name not in ["videos", "reference6"]:
                    groups.append(
                        (child, "Completed window-quality sweep; metrics, comparison videos and plots retained")
                    )
    selected = {}
    for folder, reason in groups:
        if not folder.exists():
            continue
        for path in folder.rglob("*"):
            if path.is_file() and not path.is_symlink() and path.suffix in [".png", ".npy"]:
                path.resolve().relative_to(root.resolve())
                stat = path.stat()
                selected[str(path)] = {
                    "path": str(path),
                    "bytes": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns,
                    "reason": reason,
                }
    report = {
        "root": str(root),
        "applied": apply,
        "files": len(selected),
        "logical_bytes": sum(item["bytes"] for item in selected.values()),
        "preserved_reference_videos": [str(path) for path in protected],
        "items": list(selected.values()),
    }
    if apply:
        for item in report["items"]:
            path = Path(item["path"])
            if path.stat().st_size != item["bytes"] or path.stat().st_mtime_ns != item["mtime_ns"]:
                raise RuntimeError(f"Candidate changed during inspection: {path}")
            item["sha256"] = compute_hash(path)
        manifest = root / "maintenance" / f"obsolete_render_cleanup_{time.time_ns()}.json"
        manifest.parent.mkdir(exist_ok=True)
        manifest.write_text(json.dumps(report, indent=2) + "\n")
        for item in report["items"]:
            Path(item["path"]).unlink()
        if any(not path.exists() for path in protected):
            raise RuntimeError("Protected reference verification failed")
        report["verified_removed"] = all(not Path(item["path"]).exists() for item in report["items"])
        report["manifest"] = str(manifest)
        manifest.write_text(json.dumps(report, indent=2) + "\n")
        for folder, reason in groups:
            if folder.exists():
                (folder / "retention.json").write_text(
                    json.dumps(
                        {"raw_images_pruned": True, "reason": reason, "cleanup_manifest": str(manifest)}, indent=2
                    )
                    + "\n"
                )
        (root / "manifests/latest_data_cleanup.json").write_text(
            json.dumps(
                {
                    "manifest": str(manifest),
                    "files": report["files"],
                    "logical_bytes": report["logical_bytes"],
                    "current_six_reference_episodes_preserved": True,
                },
                indent=2,
            )
            + "\n"
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    result = clean_data(args.root, apply=args.apply)
    print(json.dumps({key: value for key, value in result.items() if key != "items"}, indent=2))
