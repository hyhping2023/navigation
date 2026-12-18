"""Preserve failed grounding/policy attempts and bind the bounded native evidence."""
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "vlm_memory_lab"
RUNS = LAB / "runs"


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--receipt", type=Path, required=True)
    a = p.parse_args()
    if a.receipt.exists(): raise RuntimeError("Do not overwrite a receipt")
    summary = RUNS / "vlm_segment_validation_20261115"
    native_names = ["m4_vlm_segment_native_20261114_v1", "m4_vlm_segment_native_20261114_v2",
                    "m4_vlm_segment_native_20261115_v3", "m4_vlm_segment_native_20261115_v4"]
    queue_names = ["m4_vlm_segment_worker_20261114_v1", "m4_vlm_segment_worker_20261115_v1",
                   "m4_vlm_pipeline_worker_20261115_v3", "m4_policy_worker_20261115_v1",
                   "m4_vlm_pipeline_worker_20261115_v4"]
    other_names = ["m4_target_surface_20261114_v1", "m4_decision_handoff_20261114_v1",
                   "m4_decision_handoff_20261114_v2", "m4_decision_handoff_20261114_v3",
                   "m4_target_candidates_20261114_v1", "m4_target_candidates_20261115_v1",
                   "m4_target_candidates_20261115_v3", "m4_target_candidates_20261115_v4",
                   "m4_policy_representation_20261115_v1", "m4_vlm_segment_sources_20261115_v4"]
    queues = {}; image_bindings = {}
    for name in queue_names:
        directory = RUNS / name; requests = sorted(directory.glob("request_*.json")); responses = sorted(directory.glob("response_*.json"))
        matches = []
        for path in responses:
            response = read(path); request = directory / path.name.replace("response_", "request_", 1)
            matches.append(request.is_file() and response["request_sha256"] == sha(request) and response["request_id"] == read(request)["request_id"])
        for path in requests:
            for name_in_container in read(path)["image_paths"]:
                local = ROOT / Path(name_in_container).relative_to("/workspace/navigation")
                image_bindings[name_in_container] = sha(local)
        queues[name] = {"requests": len(requests), "responses": len(responses),
                        "completed_model_calls": sum(read(path)["status"] == "completed" for path in responses),
                        "response_request_hashes_match": all(matches), "worker_stopped": (directory / "stopped.json").exists()}
    experiments = {}
    for name in native_names:
        directory = RUNS / name; rt = read(directory / "runtime.json"); samples = read(directory / "motion_samples.json")
        experiments[name] = {"status": rt["status"], "physical_steps": len(samples),
            "step_sequence_complete": [s["step"] for s in samples] == list(range(1, len(samples) + 1)),
            "actual_RGBD_frames": len(list(directory.glob("rgbd_*.npz"))),
            "actual_segments": len(rt["segments"]), "runtime_checks": rt["checks"],
            "physical_time_s": len(samples) / 120, "wall_seconds": rt["wall_seconds"],
            "nonzero_wheel_writes": sum(any(v != 0 for v in s["wheel_targets_rad_s"]) for s in samples),
            "reported_model_calls_may_exclude_failed_grounding": rt["model_calls"],
            "segments_actual_forward_eval_only_m": [s["gt_forward_eval_only_m"] for s in rt["segments"]]}
        for report, key in [("independent_audit.json", "independent_audit"), ("policy_audit.json", "policy_audit")]:
            if (directory / report).exists(): experiments[name][key] = read(directory / report)
    snapshots = {}
    for name in native_names[:3] + ["m4_vlm_segment_sources_20261115_v4"]:
        directory = RUNS / name; manifest = read(directory / "source_sha256.json")
        mismatches = [rel for rel, h in manifest.items() if sha(directory / "source" / rel) != h]
        snapshots[name] = {"file_count": len(manifest), "mismatches": mismatches}
    final_source = read(RUNS / "m4_vlm_segment_sources_20261115_v4/source_sha256.json")
    final_source_current = {rel: sha(LAB / rel) == h for rel, h in final_source.items()}
    native_source_binding = {}
    for name in native_names:
        source = RUNS / (name if name != native_names[-1] else "m4_vlm_segment_sources_20261115_v4") / "source/scripts/check_vlm_segment_runtime.py"
        native_source_binding[name] = read(RUNS / name / "runtime.json")["source_sha256"] == sha(source)
    baseline = read(LAB / "environment_audit_20261114.json")["protected_before_sha256"]
    protected = {name: {"expected": h, "actual": sha(ROOT / name), "unchanged": sha(ROOT / name) == h} for name, h in baseline.items()}
    frozen = {}
    for label, base, manifest_path in [
        ("depth_v17", "depth_method/candidates/rgbd-v4-target-centered-v17/source", "depth_method/candidates/rgbd-v4-target-centered-v17/source_sha256.json"),
        ("memory_v26", "memory-bench/runs/recovery_scheduler_candidate_20261112_v3/source_snapshot", "memory-bench/runs/recovery_scheduler_candidate_20261112_v3/source_sha256.json")]:
        entries = read(ROOT / manifest_path)
        bad = [name for name, h in entries.items() if not (ROOT / base / name).is_file() or sha(ROOT / base / name) != h]
        frozen[label] = {"file_count": len(entries), "matched_count": len(entries) - len(bad), "mismatches": bad}
    previous_path = RUNS / "control_readiness_validation_receipt_20261114.json"; previous = read(previous_path)
    previous_artifacts = {name: sha(ROOT / name) == h for name, h in previous["artifact_sha256"].items()}
    inherited = {name: sha(LAB / name) == h for name, h in previous["source_sha256"].items() if name.startswith("src/")}
    syntax = {}
    sources = sorted(list((LAB / "scripts").glob("*.py")) + list((LAB / "src").rglob("*.py")) + list((LAB / "configs").glob("*.json")))
    docs = [LAB / name for name in ["README.md", "PLAN.md", "CONTROL_READINESS_VALIDATION.md", "VLM_SEGMENT_VALIDATION.md"]]
    sources += docs
    for path in sources:
        if path.suffix == ".py": ast.parse(path.read_text()); syntax[str(path.relative_to(LAB))] = True
    missing_links = {}
    for path in docs:
        missing_links[path.name] = [link for link in re.findall(r"\]\(([^)]+)\)", path.read_text())
            if "://" not in link and not link.startswith("#") and (path.parent / link).resolve() != a.receipt.resolve()
            and not (path.parent / link.split("#", 1)[0]).exists()]
    snapshot = summary / "source"; snapshot.mkdir(exist_ok=False); source_hashes = {}
    for path in sources:
        rel = path.relative_to(LAB); dest = snapshot / rel; dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest); source_hashes[str(rel)] = sha(path)
    preservation = {"protected": protected, "frozen": frozen, "previous_artifacts": previous_artifacts,
                    "inherited_sources": inherited, "snapshots": snapshots, "final_runtime_source_current": final_source_current,
                    "native_self_source_binding": native_source_binding}
    (summary / "preservation.json").write_text(json.dumps(preservation, indent=2) + "\n")
    representation = read(RUNS / "m4_policy_representation_20261115_v1/policy_representation.json")
    handoff = read(RUNS / "m4_decision_handoff_20261114_v3/handoff.json")
    final = experiments[native_names[-1]]
    checks = {"protected_files_unchanged": all(v["unchanged"] for v in protected.values()),
        "frozen_sources_unchanged": all(not v["mismatches"] for v in frozen.values()),
        "previous_receipt_artifacts_unchanged": all(previous_artifacts.values()), "inherited_modules_unchanged": all(inherited.values()),
        "source_snapshots_match": all(not v["mismatches"] for v in snapshots.values()) and all(native_source_binding.values()),
        "final_runtime_source_unchanged": all(final_source_current.values()),
        "worker_bindings_match_and_workers_closed": all(v["response_request_hashes_match"] and v["worker_stopped"] for v in queues.values()),
        "physical_step_sequences_complete": all(v["step_sequence_complete"] for v in experiments.values()),
        "handoff_contract_passed": handoff["all_checks_passed"],
        "revised_saved_frame_policy_contract_passed": representation["all_revised_cases_passed"],
        "final_native_policy_contract_passed": final["policy_audit"]["all_model_proposals_respect_given_geometry"],
        "final_native_actuation_and_target_checks_passed": final["independent_audit"]["all_checks_passed"],
        "wrong_target_and_invalid_region_failures_preserved": not experiments[native_names[0]]["independent_audit"]["all_checks_passed"] and experiments[native_names[1]]["status"] == "runtime_error",
        "old_policy_violation_preserved": not experiments[native_names[2]]["policy_audit"]["all_model_proposals_respect_given_geometry"],
        "source_syntax_and_document_links_valid": all(syntax.values()) and not any(missing_links.values())}
    artifacts = {previous_path, summary / "preservation.json"}
    artifacts.update(p for p in summary.iterdir() if p.is_file())
    for name in native_names + queue_names + other_names:
        directory = RUNS / name
        artifacts.update(path for path in directory.rglob("*") if path.is_file())
        log = Path(str(directory) + ".log")
        if log.exists(): artifacts.add(log)
    artifacts.update(path for path in RUNS.glob("m4_*pipeline*20261115*.json") if path.is_file())
    artifacts.update(snapshot.rglob("*.py")); artifacts.update(snapshot.rglob("*.json")); artifacts.update(snapshot.rglob("*.md"))
    counts = {"native_attempts": len(native_names), "physical_steps": sum(v["physical_steps"] for v in experiments.values()),
              "actual_RGBD_frames": sum(v["actual_RGBD_frames"] for v in experiments.values()),
              "completed_VLM_calls": sum(v["completed_model_calls"] for v in queues.values()),
              "actual_short_segments": sum(v["actual_segments"] for v in experiments.values()),
              "full_navigation_runs": 0, "arrival_declarations": 0, "retreat_completions": 0, "SAM_calls": 0, "training_runs": 0}
    result = {"created_utc": datetime.now(timezone.utc).isoformat(), "status": "partial_validation",
        "scope": "VLM target-region selection, per-direction evidence and fixed-start stopped short segments; no full navigation acceptance",
        "previous_receipt": str(previous_path.relative_to(ROOT)), "since_previous_receipt": counts,
        "queues": queues, "native_experiments": experiments, "saved_frame_policy_comparison": representation["counts"],
        "source_snapshot": str(snapshot.relative_to(ROOT)), "source_sha256": source_hashes,
        "input_image_sha256": image_bindings, "preservation": preservation, "document_missing_links": missing_links,
        "artifact_sha256": {str(path.relative_to(ROOT)): sha(path) for path in sorted(artifacts)},
        "checks": checks, "all_scoped_checks_passed": all(checks.values()),
        "full_approach_alignment_arrival_retreat_accepted": False,
        "gpu_after": subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,memory.used,utilization.gpu", "--format=csv,noheader"], text=True).splitlines(),
        "limitations": ["Static paused-physics diagnostics with a privileged fixed-start certificate and emergency GT containment.",
            "Uncalibrated pose/target bounds; no general motor authority, dynamic rear-safety or real-time acceptance.",
            "One repeatedly reset near-field initial condition; finite prompt comparison is not independent task accuracy.",
            "Arrival, retreat, long-term memory transfers and training remain unaccepted; all earlier failures remain failures."]}
    a.receipt.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "counts": counts, "checks": checks}, indent=2))
    return 0 if all(checks.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
