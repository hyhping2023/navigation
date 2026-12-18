#!/usr/bin/env python3
"""Diagnose full-episode GRU inference on fixed expert RGB-D and expert command history."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from scripts.navigation_training_dataset import NavigationClipReader
from training.data import read_manifest
from training.inference import PolicyRunner
from training.sim_evaluation import read_json, sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    evaluation = args.evaluation.resolve()
    manifest = read_json(evaluation / "manifest.json")
    policy = evaluation / manifest["policy"]
    if sha256(policy) != manifest["policy_sha256"]:
        raise ValueError("Frozen policy mismatch")
    root = Path(manifest["data_root"])
    rows, summary = read_manifest(root)
    if summary["fingerprint"] != manifest["dataset_fingerprint"]:
        raise ValueError("Dataset fingerprint changed")
    expected = {row["episode"] for row in rows if row["split"] == "test_same_layout"}
    if expected != {case["id"] for case in manifest["cases"]}:
        raise ValueError("Evaluation cases differ from the held-out test split")
    torch.set_num_threads(4)
    runner = PolicyRunner(policy, device=args.device, stop_threshold=manifest["protocol"]["stop_threshold"])
    reader = NavigationClipReader(root, cache_episodes=2, decoder_threads=1)
    totals = np.zeros(6, dtype=np.float64)
    per_episode = []
    with (evaluation / "offline_streaming_predictions.jsonl").open("w") as stream:
        for case in manifest["cases"]:
            runner.reset()
            count = case["export_episode"]["frames"]
            category = torch.tensor([manifest["categories"].index(case["task"]["target"]["name"])])
            episode_totals = np.zeros(6, dtype=np.float64)
            for start in range(0, count, 16):
                data = reader.read_frames(case["id"], list(range(start, min(count, start + 16))))
                for offset in range(len(data["rgb"])):
                    output = runner.step(
                        torch.from_numpy(data["rgb"][offset].copy()).permute(2, 0, 1)[None],
                        torch.from_numpy(data["depth_mm"][offset].copy())[None, None],
                        torch.from_numpy(data["previous_applied_vw"][offset].copy())[None], category,
                    )
                    action = output["action"][0].cpu().float().numpy()
                    probability = float(output["stop_probability"][0].item())
                    stop = probability >= manifest["protocol"]["stop_threshold"]
                    truth = bool(data["stop"][offset])
                    error = np.abs(action - data["expert_action_vw"][offset])
                    episode_totals += [1, *error, stop and truth, stop and not truth, not stop and truth]
                    stream.write(json.dumps({"episode": case["id"], "index": start + offset,
                                             "action": action.tolist(), "stop_probability": probability,
                                             "expert_action": data["expert_action_vw"][offset].tolist(), "expert_stop": truth}) + "\n")
            totals += episode_totals
            per_episode.append({"id": case["id"], "frames": count, "v_mae_m_s": episode_totals[1] / count,
                                "w_mae_rad_s": episode_totals[2] / count})
            print(json.dumps(per_episode[-1]), flush=True)
    frames, v_error, w_error, tp, fp, fn = totals
    result = {
        "split": "test_same_layout", "policy_sha256": manifest["policy_sha256"],
        "assessment": "Offline expert-camera trajectories with expert previous commands; GRU state retained for the entire episode. This is not physical closed-loop success.",
        "gru_reset": "At episode start only", "previous_action_source": "expert logged commands",
        "action_metric": "Deployment action after fixed stop-probability gating",
        "metrics": {"frames": int(frames), "v_mae_m_s": v_error / frames, "w_mae_rad_s": w_error / frames,
                    "stop_tp": int(tp), "stop_fp": int(fp), "stop_fn": int(fn),
                    "stop_precision": tp / max(tp + fp, 1), "stop_recall": tp / max(tp + fn, 1),
                    "stop_f1": 2 * tp / max(2 * tp + fp + fn, 1)},
        "episodes": per_episode,
    }
    write_json(evaluation / "offline_streaming_metrics.json", result)
    print(json.dumps(result["metrics"], indent=2))


if __name__ == "__main__":
    main()
