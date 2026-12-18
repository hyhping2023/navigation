#!/usr/bin/env python3
"""Prepare, launch, inspect, and export identical-initialization Isaac test evaluations."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from training.sim_evaluation import prepare_evaluation, read_json, summarize, write_json

DEFAULT_DATA = Path("/data2/share/huangyehua/Kitchen-FYP-Data/l1_navigation_rgbd_v1")


def export_figures(evaluation: Path, summary: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    manifest = read_json(evaluation / "manifest.json")
    grid = np.asarray(Image.open(Path(manifest["source_batch"]) / "assets/maps/kitchen.pgm"))[::-1]
    extent = [-2.65, -2.65 + 0.05 * grid.shape[1], -1.85, -1.85 + 0.05 * grid.shape[0]]
    output = evaluation / "plots"
    output.mkdir(exist_ok=True)
    count = len(summary["results"])
    if not count:
        return
    columns = 4
    overview, axes = plt.subplots(math.ceil(count / columns), columns, figsize=(18, math.ceil(count / columns) * 4.2), squeeze=False)
    for axis in axes.flat:
        axis.set_visible(False)
    for index, result in enumerate(summary["results"]):
        case = next(c for c in manifest["cases"] if c["id"] == result["id"])
        expert = np.load(evaluation / case["reference"] / "trajectory.npz", allow_pickle=False)["states"]
        policy = np.load(evaluation / "episodes" / case["id"] / "trajectory.npz", allow_pickle=False)["states"]
        figure, axis = plt.subplots(figsize=(7, 6))
        for target_axis in (axis, axes.flat[index]):
            target_axis.set_visible(True)
            target_axis.imshow(grid, origin="lower", extent=extent, cmap="gray", vmin=0, vmax=255)
            target_axis.plot(expert[:, 2], expert[:, 3], color="#2374AB", label="Expert reference", linewidth=1.7)
            target_axis.plot(policy[:, 2], policy[:, 3], color="#E66B2E", label="Policy physical trajectory", linewidth=1.5)
            target_axis.scatter(*expert[0, 2:4], color="#248A3D", marker="o", s=35, label="Same initial state", zorder=5)
            target_axis.scatter(*case["task"]["target"]["goal_xy"], color="#A51B42", marker="*", s=90, label="Goal", zorder=5)
            target_axis.scatter(*policy[-1, 2:4], color="#E66B2E", marker="x", s=35, zorder=5)
            target_axis.set_aspect("equal")
            target_axis.set_xlabel("World x (m)")
            target_axis.set_ylabel("World y (m)")
            target_axis.set_title(f"{case['id']} / {result['target_category']}\n{result['outcome']}; goal error {result['position_error_m']:.3f} m", fontsize=10)
        axis.legend(fontsize=8, loc="best")
        figure.tight_layout()
        figure.savefig(output / f"{case['id']}.png", dpi=150)
        figure.savefig(output / f"{case['id']}.svg")
        plt.close(figure)
    overview.tight_layout()
    overview.savefig(output / "all_test_trajectories.png", dpi=150)
    overview.savefig(output / "all_test_trajectories.pdf")
    plt.close(overview)


def export_videos(evaluation: Path, summary: dict, ffmpeg: str | None) -> None:
    if ffmpeg is None:
        import shutil
        ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    for result in summary["results"]:
        folder = evaluation / "episodes" / result["id"]
        video = folder / "front_rgb.mp4"
        subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-framerate", "10", "-i",
                        str(folder / "rgb/frame_%06d.png"), "-frames:v", str(result["frames"]), "-an",
                        "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", str(video)], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--data-root", type=Path, default=DEFAULT_DATA / "training_exports/hybrid_random200_20261017_mp4_depth_v1")
    prepare.add_argument("--source-batch", type=Path, default=DEFAULT_DATA / "batches/hybrid_random200_20261017")
    prepare.add_argument("--policy", type=Path, default=PROJECT / "outputs/training/rgbd_gru_zero2_run1/policy_best.pt")
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--max-seconds", type=float, default=120)
    run = commands.add_parser("run", help="Schedule evaluation on an Isaac python_server on this same machine")
    run.add_argument("--evaluation", type=Path, required=True)
    run.add_argument("--isaac-root", type=Path, default=Path("/home/ubuntu/isaacsim"))
    run.add_argument("--port", type=int, default=8226)
    run.add_argument("--policy-python", default="/tmp/navigation-train-tools/bin/python")
    run.add_argument("--limit", type=int)
    run.add_argument("--quit-app", action="store_true", help="Close a dedicated simulator after this run")
    for name in ("status", "report", "verify"):
        item = commands.add_parser(name)
        item.add_argument("--evaluation", type=Path, required=True)
        if name == "report":
            item.add_argument("--plots", action="store_true")
            item.add_argument("--videos", action="store_true")
            item.add_argument("--ffmpeg")
    args = parser.parse_args()
    if args.command == "prepare":
        manifest = prepare_evaluation(workspace=PROJECT, data_root=args.data_root, source_batch=args.source_batch,
                                      policy=args.policy, output=args.output, max_seconds=args.max_seconds)
        print(json.dumps({"evaluation": str(args.output.resolve()), "cases": len(manifest["cases"]),
                          "policy_step": manifest["policy_global_step"], "protocol": manifest["protocol"]}, indent=2))
        return
    evaluation = args.evaluation.resolve()
    if args.command == "run":
        if (evaluation / "STOP").exists():
            raise RuntimeError("Remove this evaluation's STOP file explicitly before resuming")
        if args.limit is not None and args.limit < 1:
            raise ValueError("--limit must be positive")
        runtime = PROJECT / "scripts/navigation_sim_runtime.py"
        payload = ("import asyncio,runpy\n"
                   f"navigation_eval_namespace=runpy.run_path({str(runtime)!r})\n"
                   f"navigation_eval_task=asyncio.ensure_future(navigation_eval_namespace['run_evaluation']("
                   f"{str(evaluation)!r},policy_python={args.policy_python!r},limit={args.limit!r},quit_app={args.quit_app!r}))\n")
        subprocess.run([sys.executable, str(args.isaac_root / "skills/isaac-sim-remote/scripts/isaacsim_send.py"),
                        "--host", "127.0.0.1", "--port", str(args.port), "--context", "navigation_closed_loop",
                        "--fire-and-forget", "--execution-timeout", "0", "--timeout", "30", payload], check=True)
        print(json.dumps({"scheduled": True, "evaluation": str(evaluation)}))
        return
    summary = summarize(evaluation)
    if args.command == "status":
        progress = read_json(evaluation / "status.json") if (evaluation / "status.json").exists() else {"phase": "prepared"}
        print(json.dumps({"progress": progress, **{key: summary[key] for key in ("status", "completed_episodes", "expected_episodes", "outcomes", "success_rate")}}, indent=2))
    elif args.command == "verify":
        from training.sim_evaluation import sha256
        manifest = read_json(evaluation / "manifest.json")
        if sha256(evaluation / manifest["policy"]) != manifest["policy_sha256"]:
            raise ValueError("Policy checksum mismatch")
        for result in summary["results"]:
            folder = evaluation / "episodes" / result["id"]
            marker = read_json(folder / "complete.json")
            for name, expected in marker["sha256"].items():
                if sha256(folder / name) != expected:
                    raise ValueError(f"Artifact checksum mismatch: {folder / name}")
            if not result["initial_state_agreement"]["passed"] or result["robot_pose_written_during_execution"]:
                raise ValueError(f"Invalid physical rollout: {result['id']}")
            for modality in ("rgb", "depth_mm"):
                if len(list((folder / modality).glob("frame_*.png"))) != result["frames"]:
                    raise ValueError(f"Observation count mismatch: {folder / modality}")
        print(json.dumps({"verified_episodes": summary["completed_episodes"], "expected_episodes": summary["expected_episodes"], "complete": summary["status"] == "completed"}))
    else:
        if args.plots:
            export_figures(evaluation, summary)
        if args.videos:
            export_videos(evaluation, summary, args.ffmpeg)
        columns = ("id", "target_category", "outcome", "duration_sim_s", "position_error_m", "heading_error_rad", "spl", "common_time_ade_m", "reference_time_coverage")
        import csv
        with (evaluation / "per_episode_metrics.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(summary["results"])
        print(json.dumps({key: value for key, value in summary.items() if key != "results"}, indent=2))


if __name__ == "__main__":
    main()
