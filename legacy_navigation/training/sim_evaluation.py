"""Frozen held-out cases and metrics for actual, wheel-driven simulator rollouts."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

STATE_COLUMNS = (
    "physics_step", "time_s", "x_m", "y_m", "z_m", "qw", "qx", "qy", "qz",
    "vx_world_m_s", "vy_world_m_s", "vz_world_m_s", "wx_world_rad_s",
    "wy_world_rad_s", "wz_world_rad_s", "left_joint_rad", "right_joint_rad",
    "left_joint_rad_s", "right_joint_rad_s", "applied_v_m_s", "applied_w_rad_s",
)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def write_json(path: Path, value: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def yaw(quaternion: np.ndarray) -> np.ndarray:
    q = np.asarray(quaternion)
    return np.arctan2(2 * (q[..., 0] * q[..., 3] + q[..., 1] * q[..., 2]),
                      1 - 2 * (q[..., 2] ** 2 + q[..., 3] ** 2))


def wrap(angle: float | np.ndarray) -> float | np.ndarray:
    return np.arctan2(np.sin(angle), np.cos(angle))


def validate_states(states: np.ndarray) -> None:
    if states.ndim != 2 or states.shape[1] != len(STATE_COLUMNS) or not len(states):
        raise ValueError(f"Expected nonempty physical state trace [N,21], got {states.shape}")
    if not np.isfinite(states).all() or np.any(np.diff(states[:, 1]) <= 0):
        raise ValueError("Physical states must be finite with strictly increasing simulation times")


def initial_state_errors(actual: np.ndarray, expected: np.ndarray) -> dict:
    actual, expected = np.asarray(actual), np.asarray(expected)
    a, b = actual[5:9], expected[5:9]
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    result = {
        "position_m": float(np.linalg.norm(actual[2:5] - expected[2:5])),
        "orientation_rad": float(2 * np.arccos(np.clip(abs(np.dot(a, b)), 0, 1))),
        "velocity_max_abs": float(np.max(np.abs(actual[9:15] - expected[9:15]))),
        "joint_position_max_abs": float(np.max(np.abs(actual[15:17] - expected[15:17]))),
        "joint_velocity_max_abs": float(np.max(np.abs(actual[17:19] - expected[17:19]))),
        "previous_command_max_abs": float(np.max(np.abs(actual[19:21] - expected[19:21]))),
    }
    result["passed"] = result["position_m"] <= 1e-5 and result["orientation_rad"] <= 1e-4 and all(
        result[key] <= 1e-5 for key in ("velocity_max_abs", "joint_position_max_abs", "joint_velocity_max_abs", "previous_command_max_abs")
    )
    return result


def compare_trajectories(states: np.ndarray, reference: np.ndarray) -> tuple[dict, np.ndarray]:
    """Compare unchanged world coordinates at shared simulation times, without fitting."""
    validate_states(states)
    validate_states(reference)
    horizon = min(states[-1, 1], reference[-1, 1])
    selected = states[::12]
    selected = selected[selected[:, 1] <= horizon + 1e-9]
    times = selected[:, 1]
    expert_xy = np.column_stack([np.interp(times, reference[:, 1], reference[:, axis]) for axis in (2, 3)])
    error = np.linalg.norm(selected[:, 2:4] - expert_xy, axis=1)
    expert_yaw = np.interp(times, reference[:, 1], np.unwrap(yaw(reference[:, 5:9])))
    heading_error = np.abs(wrap(yaw(selected[:, 5:9]) - expert_yaw))
    metrics = {
        "common_time_ade_m": float(error.mean()),
        "common_time_position_rmse_m": float(np.sqrt(np.mean(error ** 2))),
        "common_time_heading_mae_rad": float(heading_error.mean()),
        "common_time_horizon_s": float(horizon),
        "common_time_samples": len(times),
        "reference_time_coverage": float(min(1.0, horizon / max(reference[-1, 1], 1e-9))),
        "terminal_endpoint_difference_m": float(np.linalg.norm(states[-1, 2:4] - reference[-1, 2:4])),
        "path_length_m": float(np.linalg.norm(np.diff(states[:, 2:4], axis=0), axis=1).sum()),
        "expert_path_length_m": float(np.linalg.norm(np.diff(reference[:, 2:4], axis=0), axis=1).sum()),
    }
    aligned = np.column_stack((times, selected[:, 2:4], expert_xy, error, heading_error))
    return metrics, aligned


def classify_stop(*, stopped: bool, collision: bool, unstable: bool, position_error: float,
                  heading_error: float, target_visible: bool, speed: float, angular_speed: float,
                  protocol: dict) -> str:
    if collision:
        return "collision"
    if unstable:
        return "unstable"
    if not stopped:
        return "timeout"
    if position_error > protocol["position_tolerance_m"] or heading_error > protocol["heading_tolerance_rad"]:
        return "stopped_off_goal"
    if not target_visible:
        return "stopped_target_not_visible"
    if speed >= 0.02 or angular_speed >= 0.05:
        return "stop_not_settled"
    return "success"


def export_csv(path: Path, values: np.ndarray, columns: tuple | list = STATE_COLUMNS) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(values.tolist())


def prepare_evaluation(*, workspace: Path, data_root: Path, source_batch: Path, policy: Path,
                       output: Path, max_seconds: float = 120.0) -> dict:
    """Select precisely the committed test export; never resample, retry, or tune on it."""
    import torch
    from training.data import read_manifest

    workspace, data_root, source_batch, policy, output = (
        p.resolve() for p in (workspace, data_root, source_batch, policy, output)
    )
    if (output / "manifest.json").exists():
        raise FileExistsError(f"Evaluation already prepared: {output}")
    if not 1 <= max_seconds <= 120:
        raise ValueError("The test time budget must be between 1 and the original 120 seconds")
    rows, summary = read_manifest(data_root)
    artifact = torch.load(policy, map_location="cpu", weights_only=True)
    if artifact["data_fingerprint"] != summary["fingerprint"]:
        raise ValueError("Policy and test export fingerprints differ")
    source_manifest = read_json(source_batch / "manifest.json")
    for path, expected in source_manifest["source_scene_hashes"].items():
        local = workspace / "scenes" / Path(path).name
        if sha256(local) != expected:
            raise ValueError(f"Scene differs from the test data: {local}")
    for relative in ("tasks.json", "assets/l1_pilot_frozen_visual.usdc", "runtime_snapshot/parallel_navigation_capture.py"):
        if sha256(source_batch / relative) != source_manifest["source_hashes"][relative]:
            raise ValueError(f"Frozen source mismatch: {relative}")
    output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(policy, output / "policy_best.pt")
    cases = []
    calibration = None
    for row in rows:
        if row["split"] != "test_same_layout":
            continue
        metadata = read_json(data_root / row["directory"] / "episode.json")
        matches = list((source_batch / "physics").glob(f"*/{row['episode']}/complete.json"))
        if len(matches) != 1:
            raise ValueError(f"Expected one exact physical source: {row['episode']}")
        source = matches[0].parent
        expert = read_json(source / "episode.json")
        qa = read_json(source / "qa.json")
        if expert["task"]["split"] != "test_same_layout" or expert["task"]["family_id"] != metadata["family_id"]:
            raise ValueError("Physical source does not match the exported test family")
        if not qa["accepted"] or sha256(source / "trajectory.npz") != qa["source_hashes"]["trajectory.npz"]:
            raise ValueError(f"Unverified expert reference: {source}")
        reference = output / "expert" / row["episode"]
        reference.mkdir(parents=True, exist_ok=False)
        for name in ("trajectory.npz", "episode.json", "qa.json"):
            shutil.copyfile(source / name, reference / name)
        states = np.load(reference / "trajectory.npz", allow_pickle=False)["states"]
        validate_states(states)
        export_csv(reference / "trajectory.csv", states)
        current_calibration = read_json(data_root / row["directory"] / "calibration.json")
        if calibration is not None and current_calibration != calibration:
            raise ValueError("Test camera profiles differ")
        calibration = current_calibration
        cases.append({
            "id": row["episode"], "task": expert["task"], "family_id": metadata["family_id"],
            "source_physical_episode": str(source), "export_episode": row,
            "reference": str(reference.relative_to(output)),
            "reference_trajectory_sha256": qa["source_hashes"]["trajectory.npz"],
            "initial_state": states[0].tolist(), "reference_duration_s": float(states[-1, 1]),
        })
    if not cases:
        raise ValueError("No test cases")
    protocol = {
        "physics_hz": 120, "control_hz": 30, "policy_hz": 10,
        "max_episode_seconds": max_seconds, "stop_threshold": 0.5, "stop_settle_seconds": 0.6,
        "startup_hold_seconds": 0.3, "position_tolerance_m": 0.08, "heading_tolerance_rad": 0.12,
        "target_min_pixels_320": 25, "max_command_delta_per_control": [0.02, 0.05],
        "automatic_retries": 0, "oracle_used_for_control": False,
        "success_requires_policy_stop": True,
    }
    source_files = (
        "training/__init__.py", "training/model.py", "training/inference.py", "training/sim_evaluation.py",
        "scripts/navigation_policy_ipc.py", "scripts/navigation_policy_server.py",
        "scripts/navigation_sim_runtime.py", "scripts/evaluate_navigation_sim.py", "scripts/launch_navigation_sim.py",
    )
    source_hashes = {}
    for relative in source_files:
        destination = output / "source_snapshot" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(workspace / relative, destination)
        source_hashes[relative] = sha256(destination)
    manifest = {
        "schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "test" if max_seconds == 120 else "smoke",
        "workspace": str(workspace), "source_batch": str(source_batch), "data_root": str(data_root),
        "policy": "policy_best.pt", "policy_sha256": sha256(output / "policy_best.pt"),
        "policy_global_step": artifact["global_step"], "categories": artifact["categories"],
        "dataset_fingerprint": summary["fingerprint"], "split": "test_same_layout", "cases": cases,
        "calibration": calibration, "protocol": protocol,
        "source_scene_hashes": source_manifest["source_scene_hashes"],
        "source_manifest_sha256": sha256(source_batch / "manifest.json"),
        "evaluation_source_sha256": source_hashes,
        "scope": f"The {len(cases)} committed expert-success test episodes of one fixed kitchen, not every planned task or an unseen layout.",
        "trajectory_source": "Measured PhysX articulation states; pose writes only during episode initialization.",
        "comparison": "Unaligned world-frame positions at common simulation times; coverage reported for early stops.",
        "spl_reference": "Frozen-grid geodesic distance in each original task.",
    }
    write_json(output / "manifest.json", manifest)
    return manifest


def summarize(evaluation: Path) -> dict:
    manifest = read_json(evaluation / "manifest.json")
    results = []
    for case in manifest["cases"]:
        folder = evaluation / "episodes" / case["id"]
        if not (folder / "complete.json").is_file():
            continue
        marker = read_json(folder / "complete.json")
        if sha256(folder / "result.json") != marker["sha256"]["result.json"]:
            raise ValueError(f"Committed result checksum mismatch: {folder}")
        results.append(read_json(folder / "result.json"))
    complete = len(results) == len(manifest["cases"])
    successes = sum(row["outcome"] == "success" for row in results)
    per_category = {}
    for category in manifest["categories"]:
        selected = [r for r in results if r["target_category"] == category]
        per_category[category] = {"completed": len(selected), "expected": sum(c["task"]["target"]["name"] == category for c in manifest["cases"]),
                                  "successes": sum(r["outcome"] == "success" for r in selected)}
    result = {
        "status": "completed" if complete else "running", "expected_episodes": len(manifest["cases"]),
        "completed_episodes": len(results), "successes": successes,
        "success_rate": successes / len(manifest["cases"]) if complete else None,
        "outcomes": dict(Counter(row["outcome"] for row in results)), "per_category": per_category,
        "mean_spl": float(np.mean([r["spl"] for r in results])) if results else None,
        "mean_goal_position_error_m": float(np.mean([r["position_error_m"] for r in results])) if results else None,
        "mean_common_time_ade_m": float(np.mean([r["common_time_ade_m"] for r in results])) if results else None,
        "policy_sha256": manifest["policy_sha256"], "policy_global_step": manifest["policy_global_step"],
        "protocol": manifest["protocol"], "scope": manifest["scope"],
        "results": results, "updated_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(evaluation / "summary.json", result)
    return result
