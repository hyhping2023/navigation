#!/usr/bin/env python3
"""Replay fixed expert cameras to isolate sensitivity to command-history feedback.

This is a diagnostic counterfactual: camera frames stay on the expert path even
when predicted commands differ. It does not measure physical closed-loop success
and must not be used to select a policy or change the frozen test protocol.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from scripts.navigation_training_dataset import NavigationClipReader
from training.inference import PolicyRunner
from training.sim_evaluation import read_json, sha256, write_json


MODES = ("expert_history", "predicted_history", "zero_history")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--case", action="append", required=True)
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("--frames must be positive")
    evaluation = args.evaluation.resolve()
    manifest = read_json(evaluation / "manifest.json")
    policy = evaluation / manifest["policy"]
    if sha256(policy) != manifest["policy_sha256"]:
        raise ValueError("Frozen policy checksum changed")
    cases = {case["id"]: case for case in manifest["cases"]}
    if set(args.case) - cases.keys():
        raise ValueError("Unknown evaluation case")
    torch.set_num_threads(4)
    runner = PolicyRunner(policy, device=args.device, stop_threshold=manifest["protocol"]["stop_threshold"])
    reader = NavigationClipReader(Path(manifest["data_root"]), cache_episodes=2, decoder_threads=1)
    destination = evaluation / "diagnostics"
    destination.mkdir(exist_ok=True)
    results = []
    for name in args.case:
        case = cases[name]
        runner.reset()
        count = min(args.frames, case["export_episode"]["frames"])
        category = torch.full((len(MODES),), manifest["categories"].index(case["task"]["target"]["name"]), dtype=torch.long)
        recursive_command = np.zeros(2, dtype=np.float32)
        rows = []
        for start in range(0, count, 16):
            data = reader.read_frames(name, list(range(start, min(count, start + 16))))
            for offset in range(len(data["rgb"])):
                timestamp = float(data["time_s"][offset])
                previous = np.stack((data["previous_applied_vw"][offset], recursive_command, np.zeros(2, dtype=np.float32)))
                output = runner.step(
                    torch.from_numpy(data["rgb"][offset].copy()).permute(2, 0, 1)[None].expand(len(MODES), -1, -1, -1),
                    torch.from_numpy(data["depth_mm"][offset].copy())[None, None].expand(len(MODES), -1, -1, -1),
                    torch.from_numpy(previous.copy()), category,
                )
                actions = output["action"].cpu().float().numpy()
                probabilities = output["stop_probability"].cpu().float().numpy()
                expert = data["expert_action_vw"][offset]
                for index, mode in enumerate(MODES):
                    rows.append({"case": name, "index": start + offset, "time_s": timestamp, "mode": mode,
                                 "previous_v": float(previous[index, 0]), "previous_w": float(previous[index, 1]),
                                 "v": float(actions[index, 0]), "w": float(actions[index, 1]),
                                 "stop_probability": float(probabilities[index]),
                                 "expert_v": float(expert[0]), "expert_w": float(expert[1])})
                desired = actions[1].copy()
                if timestamp < manifest["protocol"]["startup_hold_seconds"]:
                    desired[:] = 0
                # Exactly three 30 Hz slew-limit updates between adjacent 10 Hz frames.
                delta = np.asarray(manifest["protocol"]["max_command_delta_per_control"])
                for _ in range(manifest["protocol"]["control_hz"] // manifest["protocol"]["policy_hz"]):
                    recursive_command += np.clip(desired - recursive_command, -delta, delta)
        with (destination / f"{name}_feedback_replay.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        metrics = {}
        for mode in MODES:
            selected = [row for row in rows if row["mode"] == mode]
            metrics[mode] = {
                "frames": len(selected),
                "v_mae_m_s": float(np.mean([abs(row["v"] - row["expert_v"]) for row in selected])),
                "w_mae_rad_s": float(np.mean([abs(row["w"] - row["expert_w"]) for row in selected])),
                "spin_output_fraction": float(np.mean([abs(row["v"]) < .01 and abs(row["w"]) > .3 for row in selected])),
                "mean_v_m_s": float(np.mean([row["v"] for row in selected])),
                "mean_abs_w_rad_s": float(np.mean([abs(row["w"]) for row in selected])),
            }
        result = {"case": name, "duration_observed_s": rows[-1]["time_s"], "metrics": metrics}
        results.append(result)
        print(json.dumps(result), flush=True)
    write_json(destination / "feedback_replay.json", {
        "assessment": "Counterfactual replay on identical expert RGB-D; only previous-command inputs differ. Images do not respond to predictions. This is not physical closed-loop success or proof of a sole cause.",
        "policy_sha256": manifest["policy_sha256"], "gru_reset": "episode start only, independent hidden state per history mode",
        "stop_handling": "same per-frame probability gating as PolicyRunner, without episode termination",
        "spin_output_definition": "abs(v)<0.01 m/s and abs(w)>0.3 rad/s", "results": results,
    })


if __name__ == "__main__":
    main()
