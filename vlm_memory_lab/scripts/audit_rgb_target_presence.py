"""Bind model-only visibility judgments and check coordinate convention sensitivity."""
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from PIL import Image
from check_rgb_target_presence import iou

LAB = Path(__file__).resolve().parents[1]
ROOT = LAB.parent


def read(path): return json.loads(path.read_text())
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def unpad_box(box, width, height):
    # The worker uses ImageOps.pad to 448x448. Check both raw and padding-aware
    # coordinate interpretations; do not select a favorable one to pass a gate.
    scale = min(448/width, 448/height)
    scaled_width, scaled_height = round(width*scale), round(height*scale)
    pad_x, pad_y = (448-scaled_width)//2, (448-scaled_height)//2
    return [(box[0]*448-pad_x)/scaled_width, (box[1]*448-pad_y)/scaled_height,
            (box[2]*448-pad_x)/scaled_width, (box[3]*448-pad_y)/scaled_height]


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--suffix", required=True)
    a = p.parse_args(); runs = LAB / "runs"
    suite = runs / f"m4_rgb_presence_suite_{a.suffix}"; out = runs / f"m4_rgb_presence_{a.suffix}"
    queue = runs / f"m4_rgb_presence_worker_{a.suffix}"; receipt = out / "audit.json"
    if receipt.exists(): raise RuntimeError("Do not overwrite an audit")
    protocol = read(suite / "protocol.json"); result = read(out / "rgb_target_presence.json")
    raw = read(out / "raw_judgments.json"); inputs = read(suite / "inputs.json"); checks = {}
    checks["annotations_match_before_inference_hash"] = sha(suite / "annotations_eval_only.json") == protocol["annotations_sha256_before_inference"]
    checks["raw_outputs_match_before_scoring_hash"] = sha(out / "raw_judgments.json") == result["raw_outputs_sha256_before_scoring"]
    checks["anonymous_inputs_are_identical_unannotated_saved_RGB"] = all(sha(suite / row["image"]) == row["sha256"] for row in protocol["images"])
    checks["six_predeclared_cases_completed_once"] = len(raw) == len(inputs) == len(list(queue.glob("response_*.json"))) == 6
    checks["request_and_output_binding_match"] = all(sha(queue / f"request_{row['response']['request_id']}.json") == row["response"]["request_sha256"] and
        read(queue / f"response_{row['response']['request_id']}.json") == row["response"] for row in raw)
    checks["only_one_original_image_and_query_in_each_request"] = all(read(queue / f"request_{row['response']['request_id']}.json")["image_paths"] == [row["case"]["image_path"]]
        and row["case"]["query"] in row["prompt"] and "candidate" not in row["prompt"].lower() for row in raw)
    checks["owned_worker_closed"] = (queue / "stopped.json").exists() and read(queue / "stopped.json")["processed_requests"] == 6
    checks["no_motion_in_worker_outputs"] = all(row["response"]["actions_executed"] == 0 for row in raw)
    sensitivity = []
    for case, row in zip(inputs, result["rows"]):
        if not row["expected"]["visible"]: continue
        value = row["parsed"]; image = Image.open(case["image_path"])
        mapped = unpad_box(value["bbox_xyxy"], *image.size)
        score = iou(mapped, row["expected"]["bbox_xyxy_normalized"])
        sensitivity.append({"case_id": row["case_id"], "raw_source_normalized_IoU": row["bbox_IoU"],
            "alternative_padding_aware_IoU": score, "alternative_box_source_normalized": mapped,
            "both_interpretations_fail_localization": max(score, row["bbox_IoU"]) < protocol["bbox_IoU_pass_threshold"]})
    checks["localization_failure_is_not_resolved_by_unpadding"] = all(row["both_interpretations_fail_localization"] for row in sensitivity)
    previous_path = runs / "vlm_segment_validation_receipt_20261115.json"; previous = read(previous_path)
    checks["previous_artifacts_unchanged"] = all(sha(ROOT / name) == h for name, h in previous["artifact_sha256"].items())
    baseline = read(LAB / "environment_audit_20261114.json")["protected_before_sha256"]
    checks["protected_files_unchanged"] = all(sha(ROOT / name) == h for name, h in baseline.items())
    frozen = {}
    for label, directory, manifest in [
        ("depth_v17", "depth_method/candidates/rgbd-v4-target-centered-v17/source", "depth_method/candidates/rgbd-v4-target-centered-v17/source_sha256.json"),
        ("memory_v26", "memory-bench/runs/recovery_scheduler_candidate_20261112_v3/source_snapshot", "memory-bench/runs/recovery_scheduler_candidate_20261112_v3/source_sha256.json")]:
        entries = read(ROOT / manifest); bad = [name for name, h in entries.items() if sha(ROOT / directory / name) != h]
        frozen[label] = {"file_count": len(entries), "mismatches": bad}
    checks["frozen_sources_unchanged"] = all(not value["mismatches"] for value in frozen.values())
    sources = [LAB / "scripts" / name for name in ["prepare_rgb_target_presence.py", "check_rgb_target_presence.py",
        "run_rgb_target_presence_pipeline.py", "render_rgb_target_presence.py", "audit_rgb_target_presence.py",
        "vlm_probe_worker.py", "check_vlm.py", "check_target_surface.py"]]
    snapshot = out / "source"; snapshot.mkdir(exist_ok=False); hashes = {}
    for source in sources:
        ast.parse(source.read_text()); shutil.copy2(source, snapshot / source.name); hashes[source.name] = sha(source)
    artifacts = {path for directory in [suite, queue, out] for path in directory.rglob("*") if path.is_file()}
    artifacts.update(path for path in [Path(str(queue)+".log"), Path(str(out)+".log"), runs / f"m4_rgb_presence_pipeline_{a.suffix}.json"] if path.exists())
    artifact_hashes = {str(path.relative_to(ROOT)): sha(path) for path in sorted(artifacts)}
    audit = {"created_utc": datetime.now(timezone.utc).isoformat(), "status": "recognition_not_accepted",
        "checks": checks, "evidence_integrity_checks_passed": all(checks.values()),
        "presence_correct": result["presence_correct"], "presence_total": result["presence_total"],
        "positive_localizations_passed": result["positive_localizations_passed"], "positive_total": result["positive_total"],
        "preprocessing_sensitivity": sensitivity, "frozen_source_preservation": frozen,
        "source_sha256": hashes, "artifact_sha256": artifact_hashes, "new_VLM_calls": 6,
        "new_physics_steps": 0, "active_search_accepted": False,
        "annotation_review": "Board reference encloses its broad body; handle extent is ambiguous. Predicted box is on the wall and has zero overlap even if the handle is included.",
        "scope": "Small, disclosed saved-development-image diagnostic; not a target-search success rate.",
        "gpu_after": subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,memory.used,utilization.gpu", "--format=csv,noheader"], text=True).splitlines()}
    receipt.write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps({"status": audit["status"], "checks": checks, "preprocessing_sensitivity": sensitivity}, indent=2))
    return 0 if all(checks.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
