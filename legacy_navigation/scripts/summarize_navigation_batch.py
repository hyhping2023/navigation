"""Summarize measured navigation runs and validated reference videos."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pxr import Usd, UsdGeom


def read_json(path: Path) -> dict | list:
    """Read one recorded JSON artifact."""
    return json.loads(path.read_text())


def write_json(path: Path, value: dict | list) -> None:
    """Write a UTF-8 analysis artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def hash_file(path: Path) -> str:
    """Compute a SHA-256 digest without loading a complete asset into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def compute_calibration(workspace: Path, batch: Path) -> dict:
    """Derive intrinsics and the rigid camera transform from the frozen run asset."""
    config = read_json(workspace / "config/recording_demo.json")
    asset = batch / "assets/l1_pilot_frozen_visual.usdc"
    stage = Usd.Stage.Open(str(asset))
    camera = UsdGeom.Camera(stage.GetPrimAtPath(config["camera_path"]))
    cache = UsdGeom.XformCache()
    transform = cache.GetLocalToWorldTransform(camera.GetPrim()) * cache.GetLocalToWorldTransform(
        stage.GetPrimAtPath(config["base_path"])
    ).GetInverse()
    focal = camera.GetFocalLengthAttr().Get()
    horizontal = camera.GetHorizontalApertureAttr().Get()
    vertical = camera.GetVerticalApertureAttr().Get()
    calibration = {
        "camera_path_in_source_asset": config["camera_path"],
        "base_path_in_source_asset": config["base_path"],
        "source_asset": str(asset),
        "source_asset_sha256": hash_file(asset),
        "resolution_hw": [480, 640],
        "K": [[focal / horizontal * 640, 0, 320], [0, focal / vertical * 480, 240], [0, 0, 1]],
        "base_from_camera_usd_row_vector": [list(row) for row in transform],
        "camera_axes_usd": "+X right, +Y up, -Z forward",
        "optical_axes": "+X right, +Y down, +Z forward; optical-to-USD=diag(1,-1,-1)",
        "depth_type": "optical-axis Z, distance_to_image_plane",
        "depth_unit": "millimeter uint16 PNG; invalid=0",
        "valid_depth_range_m": [0.2, 8.0],
        "observation_hz": 2.5,
        "rgb_native_resolution_hw": [1920, 2560],
        "status": "Simulation pinhole estimate; mounting, intrinsics and dynamics are not hardware calibrated",
    }
    reference = read_json(batch / "episodes/pilot_00/episode.json")
    calibration["rgb_reconstruction"] = reference["render_profile"]
    return calibration


def summarize_gpu(batch: Path) -> list[dict]:
    """Aggregate the one-second GPU samples by phase and environment count."""
    groups = defaultdict(list)
    with (batch / "gpu_samples.csv").open() as stream:
        for row in csv.DictReader(stream):
            groups[row["phase"], row["concurrency"]].append(row)
    result = []
    for (phase, count), rows in sorted(groups.items()):
        result.append({
            "phase": phase,
            "concurrency": int(count) if count else None,
            "samples": len(rows),
            "peak_used_mib": max(float(row["gpu_used_mib"]) for row in rows),
            "mean_util_percent": statistics.mean(float(row["gpu_util_percent"]) for row in rows),
            "mean_power_w": statistics.mean(float(row["power_w"]) for row in rows),
        })
    return result


def summarize_batch(workspace: Path, batch: Path) -> dict:
    """Validate the completed batch, save provenance, and plot its measured throughput."""
    if read_json(batch / "progress.json").get("phase") != "all_reference_complete":
        raise RuntimeError("The reference recording job has not completed")
    calibration = compute_calibration(workspace, batch)
    environment = read_json(batch.parents[1] / "manifests/environment_current.json")
    if hash_file(Path(environment["base_scene"])) != environment["base_sha256"]:
        raise RuntimeError("The environment changed after its recorded revision")
    artifacts = {}
    references = []
    for episode in sorted((batch / "episodes").glob("pilot_*")):
        info = read_json(episode / "episode.json")
        validation = read_json(episode / "videos/validation.json")
        source = Path(info["source_physical_episode"])
        observations = [json.loads(line) for line in (source / "observations.jsonl").read_text().splitlines()]
        states = np.load(source / "trajectory.npz")["states"]
        detection_step = int(round(info["first_detection_s"] * 120))
        if info["outcome"] != "success" or info["obstacle_contacts"] or info["obstacle_overlap_paths"]:
            raise RuntimeError(f"Reference {info['id']} failed its physical checks")
        if not all(validation[key] for key in [
            "frame_pose_alignment_pass", "modalities_complete", "full_mp4_decode_pass"
        ]):
            raise RuntimeError(f"Reference {info['id']} failed video validation")
        if not np.allclose(np.diff(states[:, 1]), 1 / 120, atol=1e-7):
            raise RuntimeError("Invalid physical timestamps")
        events = [json.loads(line) for line in (source / "events.jsonl").read_text().splitlines()]
        frames = [json.loads(line) for line in (episode / "frames.jsonl").read_text().splitlines()]
        # Keep the reference episode self-contained for future inspection.
        for filename in ["events.jsonl", "observations.jsonl"]:
            (episode / filename).write_bytes((source / filename).read_bytes())
        write_json(episode / "calibration.json", calibration)
        write_json(episode / "provenance.json", {
            "environment": environment,
            "task_family_id": "toaster_search_pair" if info["id"] in ["pilot_04", "pilot_05"] else info["id"],
            "controller_source": "automatic_expert",
            "human_takeovers": 0,
            "source_physical_episode": str(source),
            "source_trajectory_sha256": hash_file(source / "trajectory.npz"),
            "visuals_are_pose_replay": True,
            "production_training_data": False,
        })
        references.append({
            "id": info["id"],
            "target": info["task"]["target"]["name"],
            "category": info["task"]["category"],
            "search_policy": info["task"].get("search_policy", "scan_first"),
            "outcome": info["outcome"],
            "duration_sim_s": info["duration_sim_s"],
            "first_detection_s": info["first_detection_s"],
            "position_error_m": info["position_error_m"],
            "path_length_m": info["path_length_m"],
            "displacement_before_detection_m": float(np.linalg.norm(states[detection_step, 2:4] - states[0, 2:4])),
            "path_before_detection_m": float(np.linalg.norm(np.diff(states[:detection_step + 1, 2:4], axis=0), axis=1).sum()),
            "search_move_observed": any(row["phase"] == "search_move" for row in observations),
            "physics_states": len(states),
            "frames": len(frames),
            "last_image_time_s": frames[-1]["time_s"],
            "event_count": len(events),
            "obstacle_contacts": 0,
            "obstacle_overlap_paths": [],
            "valid_depth_fraction_min": min(frame["valid_depth_fraction"] for frame in frames),
            "directory": str(episode),
            "physical_source": str(source),
            "video": validation["video"],
            "front_video": validation["front_video"],
            "preview": validation["preview"],
        })
        for name in ["episode.json", "trajectory.npz", "calibration.json", "provenance.json", "videos/trajectory_demo.mp4"]:
            artifacts[str((episode / name).relative_to(batch))] = hash_file(episode / name)
    if len(references) != 6 or not references[-1]["search_move_observed"]:
        raise RuntimeError("The six expected references are incomplete")
    if references[-1]["displacement_before_detection_m"] < 0.1:
        raise RuntimeError("The moving search reference did not move before discovery")
    physics = []
    reports = read_json(batch / "benchmarks/physics_comparison.json")
    for result in reports:
        for trial in result["results"]:
            if trial["outcome"] != "success" or trial["obstacle_contacts"] or trial["obstacle_overlap_paths"]:
                raise RuntimeError("A benchmark physical trial failed safety validation")
        row = {key: result[key] for key in [
            "concurrency", "environment_setup_wall_s", "rollout_wall_s", "total_wall_s",
            "episodes", "successes", "robot_sim_seconds", "episodes_per_minute"
        ]}
        row["end_to_end_episodes_per_minute"] = result["episodes"] / result["total_wall_s"] * 60
        row["rollout_speedup_vs_n1"] = reports[0]["rollout_wall_s"] / result["rollout_wall_s"]
        row["end_to_end_speedup_vs_n1"] = reports[0]["total_wall_s"] / result["total_wall_s"]
        physics.append(row)
    render_trials = read_json(batch / "benchmarks/render_comparison.json")
    rendering = []
    for count in [1, 2]:
        trials = [trial for trial in render_trials if trial["concurrency"] == count]
        rendering.append({
            "concurrency": count,
            "trials": len(trials),
            "samples_per_trial": 24,
            "rates": [trial["rgbd_samples_per_second"] for trial in trials],
            "median_rgbd_samples_per_second": statistics.median(trial["rgbd_samples_per_second"] for trial in trials),
            "median_total_wall_s": statistics.median(trial["total_wall_s"] for trial in trials),
        })
    gain = rendering[1]["median_rgbd_samples_per_second"] / rendering[0]["median_rgbd_samples_per_second"] - 1
    for path in [batch / "tasks.json", batch / "assets/l1_pilot_frozen_visual.usdc"]:
        artifacts[str(path.relative_to(batch))] = hash_file(path)
    for path in sorted((batch / "source_snapshot").rglob("*.py")):
        artifacts[str(path.relative_to(batch))] = hash_file(path)
    collection = read_json(batch / "collection_video.json") if (batch / "collection_video.json").exists() else None
    if collection:
        artifacts["reference_all.mp4"] = hash_file(batch / "reference_all.mp4")
    schema = {
        "states_columns": [
            "physics_step", "time_s", "x_m", "y_m", "z_m", "qw", "qx", "qy", "qz",
            "linear_vx_m_s", "linear_vy_m_s", "linear_vz_m_s",
            "angular_vx_rad_s", "angular_vy_rad_s", "angular_vz_rad_s",
            "left_wheel_rad", "right_wheel_rad", "left_wheel_rad_s", "right_wheel_rad_s",
            "command_v_m_s", "command_w_rad_s",
        ],
        "commands_columns": ["physics_step", "time_s", "desired_v_m_s", "desired_w_rad_s", "applied_v_m_s", "applied_w_rad_s"],
        "state_frame": "Environment coordinates; world axes, with the 100m environment translation removed",
        "state_sampling_hz": 120,
        "command_sampling_hz": 30,
        "command_timing": "Recorded command is applied for the following physical step",
        "observations": "5Hz simulator semantic ground-truth visibility; JSONL time_s and physics step",
        "frames": "2.5Hz RGB-D replay; image metadata includes its exact physical step and pose",
    }
    write_json(batch / "data_schema.json", schema)
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "batch": str(batch),
        "environment": environment,
        "machine": "One NVIDIA RTX 4090, Isaac Sim 6.1.0-rc.26",
        "concurrency_model": "One Isaac process; synchronous isolated environments offset by 100m; viewport updates disabled",
        "reference_episodes": references,
        "reference_totals": {
            "episodes": len(references),
            "task_families": 5,
            "successes": len(references),
            "rgbd_frames": sum(row["frames"] for row in references),
            "physics_states": sum(row["physics_states"] for row in references),
            "robot_sim_seconds": sum(row["duration_sim_s"] for row in references),
        },
        "counted_physical_trials": {
            "benchmark": 12, "extra_search_comparison": 2, "successes": 14,
            "preflight_excluded": True,
            "note": "The four main references reuse benchmark executions; video replay does not add trials",
        },
        "physics_benchmark": physics,
        "physics_scope": reports[0]["scope"],
        "render_benchmark": rendering,
        "render_scope": render_trials[0]["scope"],
        "render_quality": render_trials[0]["profile"],
        "render_dual_gain_fraction": gain,
        "recommended_concurrency": {"physical_rollout": 2, "high_quality_rgbd_replay": 1},
        "rates": {"physics_hz": 120, "control_hz": 30, "semantic_visibility_hz": 5, "reference_rgbd_hz": 2.5},
        "reference_playback_speed": 2,
        "collection_video": collection,
        "gpu_by_phase": summarize_gpu(batch),
        "limits": [
            "Four fixed seeded tasks were rerun at each physics count; 12 successes are not 12 distinct task families.",
            "One physical benchmark round per count; two interleaved rendering repeats per count; no statistical confidence claim.",
            "Physics timing includes 320x240 simulator semantic ground-truth visibility, control, QA and trace output, not HQ RGB-D.",
            "Known occupancy map and expert state feedback are used; hidden target coordinates are not accessed before detection.",
            "The toaster pair shares an identical start and goal; sparse heading probes missed a narrow view that continuous turning found.",
            "Physical trajectories use wheel drives; reference images are separate pose replay, with no extra navigation trial.",
            "2.5Hz reference observations and 2x playback are previews, not a 10Hz production dataset or real-time throughput claim.",
            "SDK physics variant auto-switching caused excluded initialization failures; frozen visual asset fixes that integration issue.",
            "Chassis dynamics, camera mounting and intrinsics are estimates; one kitchen and these pilots do not prove general navigation.",
            "The run used automatic expert commands with zero human takeovers; a working human teleoperation interface is still pending.",
            "Completed environments retain semantic products until the slowest wave finishes; timings describe the current scheduler.",
        ],
        "production_training_data": False,
        "scene_restore": read_json(batch / "scene_restore.json") if (batch / "scene_restore.json").exists() else None,
        "storage_logical_bytes": sum(path.stat().st_size for path in batch.rglob("*") if path.is_file()),
    }
    write_json(batch / "batch_report.json", report)
    write_json(batch / "artifact_sha256.json", artifacts)
    for name, rows in [("physics_benchmark.csv", physics), ("render_benchmark.csv", rendering), ("references.csv", references)]:
        with (batch / name).open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
    labels = [str(row["concurrency"]) for row in physics]
    axes[0].bar(labels, [row["environment_setup_wall_s"] for row in physics], label="Setup", color="#98b7d1")
    axes[0].bar(labels, [row["rollout_wall_s"] for row in physics],
                bottom=[row["environment_setup_wall_s"] for row in physics], label="Rollout + semantic QA", color="#246b9e")
    axes[0].set(title="Same 4 physical tasks", xlabel="Concurrent environments", ylabel="Wall time (s)")
    axes[0].legend(fontsize=8)
    values = [row["episodes_per_minute"] for row in physics]
    axes[1].bar(labels, values, color="#409580")
    for i, value in enumerate(values):
        axes[1].text(i, value + 0.04, f"{value:.2f}", ha="center")
    axes[1].set(title="Physical rollout throughput (setup excluded)", xlabel="Concurrent environments", ylabel="Successful episodes / min", ylim=(0, 3.1))
    values = [row["median_rgbd_samples_per_second"] for row in rendering]
    axes[2].bar(["1", "2"], values, color="#be8448")
    for i, value in enumerate(values):
        axes[2].text(i, value + 0.014, f"{value:.3f}", ha="center")
    axes[2].set(title=f"Same-quality RGB-D replay: +{gain:.1%}", xlabel="Concurrent environments", ylabel="RGB-D + overview groups / s", ylim=(0, 0.95))
    fig.suptitle("RTX 4090 pilot measurements | 4 tasks, 1 physics round; 2 rendering repeats | not real time", fontsize=11)
    fig.savefig(batch / "concurrency_efficiency.png", dpi=170)
    plt.close(fig)
    write_json(batch.parents[1] / "manifests/latest_random_pilot.json", {
        "batch": str(batch), "report": str(batch / "batch_report.json"),
        "videos": str(batch / "videos.json"), "production_training_data": False,
    })
    print(json.dumps({"totals": report["reference_totals"], "render_dual_gain_fraction": gain,
                      "report": str(batch / "batch_report.json")}, ensure_ascii=False))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--batch", type=Path, required=True)
    arguments = parser.parse_args()
    summarize_batch(arguments.workspace, arguments.batch)
