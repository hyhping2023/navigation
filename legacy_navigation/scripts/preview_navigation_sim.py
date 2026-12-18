#!/usr/bin/env python3
"""Export explicitly partial trajectory previews without changing the active simulation."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from training.sim_evaluation import export_csv, read_json, write_json, yaw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    evaluation = args.evaluation.resolve()
    manifest = read_json(evaluation / "manifest.json")
    status = read_json(evaluation / "status.json")
    case_id = status.get("case")
    if case_id is None:
        raise RuntimeError("No active rollout; inspect completed episodes instead")
    case = next(row for row in manifest["cases"] if row["id"] == case_id)
    snapshot = evaluation / "live" / case_id / "trajectory.npz"
    states = np.load(snapshot, allow_pickle=False)["states"]
    reference = np.load(evaluation / case["reference"] / "trajectory.npz", allow_pickle=False)["states"]
    output = evaluation / "previews" / case_id
    output.mkdir(parents=True, exist_ok=True)
    export_csv(output / "trajectory_in_progress.csv", states)
    np.savez_compressed(output / "trajectory_in_progress.npz", states=states)
    os.environ.setdefault("MPLCONFIGDIR", str(evaluation / ".matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    grid = np.asarray(Image.open(Path(manifest["source_batch"]) / "assets/maps/kitchen.pgm"))[::-1]
    figure, axis = plt.subplots(figsize=(8, 7))
    axis.imshow(grid, origin="lower", extent=(-2.65, -2.65 + .05 * grid.shape[1], -1.85, -1.85 + .05 * grid.shape[0]), cmap="gray", vmin=0, vmax=255)
    axis.plot(reference[:, 2], reference[:, 3], color="#2374AB", label=f"Expert physical reference ({reference[-1,1]:.1f}s)", linewidth=2)
    axis.plot(states[:, 2], states[:, 3], color="#E66B2E", label=f"Policy measured so far ({states[-1,1]:.1f}s)", linewidth=2)
    axis.scatter(*states[0, 2:4], c="#248A3D", s=45, label="Same initial state", zorder=5)
    axis.scatter(*case["task"]["target"]["goal_xy"], c="#A51B42", marker="*", s=120, label="Goal", zorder=5)
    heading = float(yaw(states[-1, 5:9]))
    axis.arrow(*states[-1, 2:4], .2*np.cos(heading), .2*np.sin(heading), width=.01, color="#E66B2E", zorder=6)
    axis.set(xlabel="World x (m)", ylabel="World y (m)", title=f"{case_id} / {case['task']['target']['name']}\nIN PROGRESS — not a final test result", aspect="equal")
    axis.legend(fontsize=9)
    figure.tight_layout()
    figure.savefig(output / "trajectory_in_progress.png", dpi=150)
    plt.close(figure)
    if args.video:
        import imageio_ffmpeg
        folder = evaluation / "episodes" / case_id / "rgb"
        indices = {int(path.stem.removeprefix("frame_")) for path in folder.glob("frame_*.png")}
        count = 0
        while count in indices and count / 10 <= states[-1, 1]:
            count += 1
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-framerate", "10", "-i", str(folder / "frame_%06d.png"), "-frames:v", str(count), "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", str(output / "front_rgb_in_progress.mp4")], check=True)
    write_json(output / "preview.json", {"case": case_id, "is_final_result": False,
                                        "simulation_time_s": float(states[-1,1]), "physics_states": len(states)})
    print(json.dumps({"preview": str(output), "simulation_time_s": float(states[-1,1])}))


if __name__ == "__main__":
    main()
