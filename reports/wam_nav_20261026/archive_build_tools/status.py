"""Report concrete readiness; backbones never count as a navigation checkpoint."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Archived outputs are deliberately absent; do not report completed work as pending.
archive = ROOT.parent / "reports/wam_nav_20261026"
if (archive / "cleanup_receipt.json").exists():
    result = json.loads((archive / "report_data.json").read_text())
    manifest = json.loads((archive / "archive_manifest.json").read_text())
    print(json.dumps(dict(
        status="archived_after_completed_experiments",
        report=str(archive / "WAM_Nav_Experiment_Report.html"),
        evidence=str(archive / "evidence/curated_results.json"),
        official_navigation_checkpoint_loaded=False,
        local_trained_checkpoints_preserved=len(manifest["models"]),
        effective_split={"train":1149,"validation_same_layout":27,"test_same_layout":24},
        completed_execution_counts=result["counts"],
        fine_alignment=result["fine_summary"],
        deployment_approved=False,
        real_time_wall_clock_control_verified=False,
        derived_feature_caches_removed=True,
        next_priority="SLAM handoff, reachable staging, geometric refinement and autonomous stop"),
        ensure_ascii=False, indent=2))
    sys.exit(0)


def read(path):
    file = ROOT / path
    return json.loads(file.read_text()) if file.exists() else {}


assets = read("outputs/assets_receipt.json")
data = read("data/kitchen_windows_v1/manifest.json")
probe = read("outputs/adaptation_probe.json")
audit = read("outputs/data_audit.json")
workflow = read("config/workflow.json")
local_runs = {name: read(f"outputs/{name}/result.json") for name in ("local_pilot_v1", "local_full_v1")}
completed = {name: result for name, result in local_runs.items() if result.get("status") == "completed"}
full_evaluation = read("outputs/local_full_v1/full_validation.json")
raw_prediction = read("outputs/local_full_v1/raw_rgb_prediction.json")
closed_loop = read("outputs/test_v76_test3_20261024_run1/test3_analysis.json")
blockers = (["Improve closed-loop obstacle avoidance: all three frozen cases terminated in collision"]
            if closed_loop.get("status") == "completed" else ["Closed-loop controller integration and evaluation remain pending"])
if full_evaluation:
    metrics = full_evaluation["metrics"]
    if metrics["ade_m"] > metrics["constant_twist_ade_m"]:
        blockers.append("Overall offline trajectory error still exceeds the wheel-motion baseline")
if raw_prediction.get("warmed_median_wall_s", 0) > .2:
    blockers.append("Raw RGB replay inference including I/O exceeds the current 0.2-second command lease")
status = dict(
    backbones={name: value.get("status") for name, value in assets.get("backbones", {}).items()},
    interndata_payload=assets.get("dataset", {}).get("status", "not_checked"),
    local_data_episodes=data.get("episode_counts", {}),
    local_data_windows=data.get("window_counts", {}),
    local_data_audit=audit.get("status", "not_run"),
    active_data_source=workflow.get("active_data_source"),
    interndata_required_for_current_training=False,
    pretrained_encoder_probe=probe.get("status", "not_run"),
    author_navigation_checkpoint_available=False,
    local_trained_navigation_checkpoint_available=bool(completed),
    local_navigation_training={name: dict(status=result["status"], optimizer_steps=result["optimizer_steps"])
                               for name, result in completed.items()},
    official_training_code_available=False,
    author_policy_finetuning_started=False,
    local_navigation_training_started=bool(completed) or (ROOT / "outputs/local_pilot_v1/run_config.json").exists(),
    full_validation_metrics=full_evaluation.get("metrics"),
    raw_rgb_warmed_replay_wall_s=raw_prediction.get("warmed_median_wall_s"),
    physical_rollout_performed=closed_loop.get("actual_physical_wheel_control", False),
    closed_loop_test3={key: closed_loop.get(key) for key in ("status", "current_strict_success", "current_practical_success",
        "current_collisions", "baseline_strict_success", "baseline_practical_success", "baseline_collisions",
        "total_learned_inferences", "checkpoint_unchanged", "automatic_trial_retries")},
    real_time_wall_clock_control_verified=False,
    author_policy_finetuning_blockers=["WAM-Nav public repository contains no navigation code or checkpoint"],
    current_work_remaining=blockers)
print(json.dumps(status, ensure_ascii=False, indent=2))
