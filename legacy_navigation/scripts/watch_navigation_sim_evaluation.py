#!/usr/bin/env python3
"""Finish verification, figures, videos, and a compact archive when a simulation batch ends."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from training.sim_evaluation import read_json, sha256, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--poll-seconds", type=float, default=10)
    args = parser.parse_args()
    evaluation = args.evaluation.resolve()
    manifest = read_json(evaluation / "manifest.json")
    os.environ.setdefault("MPLCONFIGDIR", str(evaluation / ".matplotlib"))
    write_json(evaluation / "report_status.json", {"phase": "waiting_for_simulation", "pid": os.getpid()})
    while True:
        complete = [c for c in manifest["cases"] if (evaluation / "episodes" / c["id"] / "complete.json").is_file()]
        if len(complete) == len(manifest["cases"]):
            break
        status = read_json(evaluation / "status.json") if (evaluation / "status.json").exists() else {}
        if status.get("phase") == "error":
            write_json(evaluation / "report_status.json", {"phase": "simulation_error", "details": status})
            raise RuntimeError("Simulator reported an error; raw artifacts and frozen cases remain available for resume")
        print(json.dumps({"completed": len(complete), "total": len(manifest["cases"]), "progress": status}), flush=True)
        time.sleep(args.poll_seconds)
    write_json(evaluation / "report_status.json", {"phase": "exporting", "pid": os.getpid()})
    entry = str(PROJECT / "scripts/evaluate_navigation_sim.py")
    subprocess.run([sys.executable, entry, "verify", "--evaluation", str(evaluation)], check=True)
    subprocess.run([sys.executable, entry, "report", "--evaluation", str(evaluation), "--plots", "--videos"], check=True)
    archive = evaluation / "evaluation_results.tar.gz"
    with tarfile.open(archive, "w:gz") as bundle:
        for path in evaluation.iterdir():
            if path.is_file() and path.suffix in (".json", ".csv"):
                bundle.add(path, arcname=path.name)
        for directory in ("plots", "source_snapshot", "expert"):
            bundle.add(evaluation / directory, arcname=directory)
        for case in manifest["cases"]:
            folder = evaluation / "episodes" / case["id"]
            for path in folder.iterdir():
                if path.is_file() and path.suffix in (".json", ".jsonl", ".csv", ".npz", ".mp4"):
                    bundle.add(path, arcname=str(path.relative_to(evaluation)))
    index = {
        "completed_episodes": len(manifest["cases"]), "archive": archive.name,
        "archive_bytes": archive.stat().st_size, "archive_sha256": sha256(archive),
        "summary": "summary.json", "per_episode_metrics": "per_episode_metrics.csv",
        "trajectory_overview": "plots/all_test_trajectories.png",
        "policy_physical_trajectories": "episodes/<episode>/trajectory.npz and trajectory.csv (120 Hz)",
        "expert_physical_trajectories": "expert/<episode>/trajectory.npz and trajectory.csv (120 Hz)",
        "aligned_comparisons": "episodes/<episode>/aligned_comparison.csv (10 Hz common-time samples)",
        "live_camera_videos": "episodes/<episode>/front_rgb.mp4 (10 Hz simulation time)",
        "raw_model_observations": "episodes/<episode>/{rgb,depth_mm}/frame_*.png",
        "archive_scope": "Includes trajectories, metrics, plots, videos and source snapshot; raw PNG observations and policy weights remain separately in the evaluation directory.",
    }
    write_json(evaluation / "artifact_index.json", index)
    write_json(evaluation / "report_status.json", {"phase": "completed", "archive": archive.name,
                                                  "archive_sha256": index["archive_sha256"]})
    print(json.dumps(index, indent=2), flush=True)


if __name__ == "__main__":
    main()
