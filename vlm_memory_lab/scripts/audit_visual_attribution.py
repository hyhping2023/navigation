"""Independent saved-evidence audit; never loads model weights or executes inference."""
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image, ImageFilter
from transformers import AutoTokenizer

LAB = Path(__file__).resolve().parents[1]
ROOT = LAB.parent


def read(path): return json.loads(path.read_text())
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def independent_mass(values, bbox):
    # Area integration over unsmoothed 28x28 token supports, clipped to actual RGB.
    image_rect = (0., 98., 448., 350.)
    x1, y1, x2, y2 = bbox
    roi_rect = (x1*.7, 98+y1*.7, x2*.7, 98+y2*.7)
    def mass(rect):
        total = 0.
        for idx, value in enumerate(values):
            row, col = divmod(idx, 16)
            dx = max(0., min((col+1)*28, rect[2])-max(col*28, rect[0]))
            dy = max(0., min((row+1)*28, rect[3])-max(row*28, rect[1]))
            total += float(value)*dx*dy/784
        return total
    total = mass(image_rect); target = mass(roi_rect)
    enrichment = (target/total)/((x2-x1)*(y2-y1)/(640*360)) if total else None
    return total, enrichment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--audit-name", default="audit.json")
    args = parser.parse_args(); run = args.run_dir
    receipt = run / args.audit_name
    if receipt.parent != run or receipt.suffix != ".json": raise ValueError("Audit name must be a JSON basename")
    if receipt.exists(): raise RuntimeError("Do not overwrite an audit")
    d = read(run / "attribution.json"); p = read(run / "protocol.json")
    c = read(run / "contrastive/contrastive.json"); cp = read(run / "contrastive/protocol.json")
    checks = {}; details = {}
    def check(name, value): checks[name] = bool(value)
    def local(path):
        value = Path(path)
        prefix = "/workspace/navigation/"
        return ROOT / str(value)[len(prefix):] if str(value).startswith(prefix) else value

    check("main_protocol_matches_pre_inference_digest", sha(run/"protocol.json") == d["protocol_sha256_before_inference"])
    check("supplement_protocol_matches_pre_computation_digest", sha(run/"contrastive/protocol.json") == c["protocol_sha256_before_computation"])
    check("supplement_bound_to_unchanged_primary_result", cp["source_report_sha256"] == sha(run/"attribution.json"))
    check("supplement_explicitly_post_hoc", "post-hoc" in cp["scope"] and not cp["calibrated_confidence"])
    check("input_images_identical_to_saved_originals", all(sha(local(v["path"])) == sha(local(v["source"])) == v["sha256"] for v in p["images"].values()))
    check("all_input_sizes_640x360", all(Image.open(local(v["path"])).size == (640,360) for v in p["images"].values()))
    check("all_six_predeclared_cases_executed_in_order", [x["id"] for x in d["cases"]] == [x["id"] for x in p["cases"]] and len(d["cases"]) == 6)
    config = read(args.model_dir/"config.json"); recovery = read(args.model_dir/"recovery_receipt.json")
    check("model_revision_matches_recovered_candidate", d["model_revision"] == recovery["revision"] and recovery["status"] == "recovered")
    check("spatial_model_configuration", config["ps_version"] == "v2" and config["force_image_size"] == 448 and config["vision_config"]["patch_size"] == 14 and config["downsample_ratio"] == .5)
    check("eager_decoder_36_layers_32_heads", d["language_attention_implementation"] == "eager" and config["llm_config"]["num_hidden_layers"] == 36 and config["llm_config"]["num_attention_heads"] == 32)
    check("runtime_v2_grid_orientation_verified", d["v2_visual_grid_orientation_check"])
    tok = AutoTokenizer.from_pretrained(str(args.model_dir), trust_remote_code=True, local_files_only=True)
    image_id = tok.convert_tokens_to_ids("<IMG_CONTEXT>")
    objectives = []; arrays_ok = True; metrics_ok = True; offsets_ok = True; generation_ok = True
    attention_aggregates_ok = True; signs_ok = True; reduction_diagnostics = []
    for case, planned in zip(d["cases"], p["cases"]):
        g = case["generation"]; text = g["decoded_with_special_tokens"]
        encoded = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        positions = [i for i,value in enumerate(g["prompt_ids"]) if value == image_id]
        generation_ok &= (case["question"] == planned["question"] and g["captured_generation_matches_actual_chat"]
            and text.strip() == g["response"] and not g["generation_reached_maximum_tokens"]
            and positions == g["image_token_positions"] and len(positions) == 256
            and positions == list(range(positions[0], positions[0]+256))
            and read(run/case["id"]/"generation.json")["generation"] == g)
        offsets_ok &= encoded["input_ids"] == g["answer_ids"]
        for obj in case["objectives"]:
            s = obj["span"]; indices = [i for i,(a,b) in enumerate(encoded["offset_mapping"]) if b>s["start"] and a<s["end"]]
            offsets_ok &= (s["text"] == text[s["start"]:s["end"]] and indices == s["token_indices"]
                and obj["prediction_query_positions"] == [len(g["prompt_ids"])+i-1 for i in indices]
                and np.isclose(obj["mean_log_probability"], np.mean(obj["scored_token_log_probabilities"])))
            data = np.load(run/case["id"]/(s["name"]+"_maps.npz"))
            arrays_ok &= all(np.isfinite(data[key]).all() and (data[key].shape == ((36,32,len(indices),256) if key == "attention_all_layers" else (256,))) for key in data.files)
            a = data["attention_all_layers"]
            for key,part in [("attention_last4",a[-4:]), ("attention_early12",a[:12]), ("attention_middle12",a[12:24]), ("attention_late12",a[24:])]:
                # Compare float32 stored reductions to a float64 reference. The
                # initial audit's numpy float32 sum introduced its own error.
                reference = part.mean((0,1,2), dtype=np.float64)
                relative = np.abs(data[key]-reference)/np.maximum(np.abs(reference),1e-40)
                naive_relative = np.abs(part.mean((0,1,2))-reference)/np.maximum(np.abs(reference),1e-40)
                reduction_diagnostics.append({"case":case["id"],"span":s["name"],"map":key,
                    "stored_vs_float64_max_relative_error":float(relative.max()),
                    "numpy_float32_vs_float64_max_relative_error":float(naive_relative.max())})
                attention_aggregates_ok &= np.allclose(data[key],reference,rtol=1e-6,atol=1e-9)
            signs_ok &= (np.allclose(data["feature_gradient_times_input_signed"], data["feature_gradient_times_input_positive"]-data["feature_gradient_times_input_negative"])
                and all(np.min(data[key]) >= 0 for key in data.files if key != "feature_gradient_times_input_signed")
                and data["feature_gradient_L2"].max() > 0)
            for roi_name, roi_metrics in obj["ROI_diagnostics"].items():
                box = p["evaluation_ROIs_only_not_model_prompts"][case["view"]][roi_name]
                for method, metric in roi_metrics.items():
                    mass,enrichment = independent_mass(data[method],box)
                    metrics_ok &= np.isclose(mass,metric["image_content_mass"],rtol=1e-6) and np.isclose(enrichment,metric["ROI_enrichment_over_uniform_area"],rtol=1e-6)
            objectives.append({"case":case["id"],"span":s["name"],"tokens":len(indices),
                "gradient_finite":obj["gradient_finite"],"gradient_nonzero":obj["gradient_nonzero"],
                "first_token_matches":obj["first_answer_token_prediction_matches_generation"]})
    check("actual_baseline_token_capture_and_image_position_consistency", generation_ok)
    check("exact_token_offsets_and_autoregressive_row_shift", offsets_ok)
    check("all_saved_arrays_expected_shapes_and_finite", arrays_ok)
    check("fixed_attention_aggregates_match_all_layer_records", attention_aggregates_ok)
    check("signed_feature_maps_consistent_and_nonzero", signs_ok)
    check("roi_mass_and_enrichment_independently_recomputed", metrics_ok)
    check("nine_objectives_report_finite_nonzero_gradients_and_matching_first_token", len(objectives)==9 and all(all(r[k] for k in ["gradient_finite","gradient_nonzero","first_token_matches"]) for r in objectives))
    old_raw = read(LAB/"runs/m4_rgb_presence_20261115_v1/raw_judgments.json")
    replay_ok = True
    for case, old_id in [("sink_json_replay","view_02_query_02"),("board_json_replay","view_02_query_01")]:
        current = next(r for r in d["cases"] if r["id"]==case)
        old = next(r for r in old_raw if r["case"]["case_id"]==old_id)
        replay_ok &= current["exact_previous_response_reproduced"] and current["generation"]["response"]==old["response"]["raw_response"] and current["question"]==old["prompt"]
    check("both_old_json_failures_reproduced_exactly", replay_ok)
    image = Image.open(run/"input_01.png").convert("RGB"); original = np.array(image)
    blur = image.filter(ImageFilter.GaussianBlur(18)); mean = tuple(original.mean((0,1)).round().astype(int).tolist())
    perturb_ok = True; target_changed = 0; background_unchanged = 0
    for row in d["perturbations"]:
        box = row["bbox_source_xyxy"]; x1,y1,x2,y2 = box
        expected = image.copy(); expected.paste(mean if row["method"]=="global_image_mean_fill" else blur.crop(box),box)
        path = local(row["image_path"]); actual = np.array(Image.open(path).convert("RGB"))
        outside = np.ones((360,640),bool); outside[y1:y2,x1:x2] = False
        perturb_ok &= (box == p["evaluation_ROIs_only_not_model_prompts"]["room"][row["region"]]
            and sha(path)==row["image_sha256"] and np.array_equal(actual,np.array(expected))
            and np.array_equal(actual[outside],original[outside]))
        if row["region"].startswith("target"): target_changed += row["free_response"] == "未看到水槽。"
        else: background_unchanged += row["free_response"] == "水槽在图像的左侧。"
    check("ten_fixed_region_perturbations_match_protocol_and_unchanged_outside_roi", len(d["perturbations"])==10 and perturb_ok)
    boxes = p["evaluation_ROIs_only_not_model_prompts"]["room"]
    area = lambda b:(b[2]-b[0])*(b[3]-b[1])
    check("three_background_controls_equal_full_fixture_area", all(area(boxes[k])==area(boxes["target_context"]) for k in ["control_1","control_2","control_3"]))
    check("reported_perturbation_response_pattern_matches_all_records", target_changed==4 and background_unchanged==6)
    contrast_ok = True; eos_id = config["eos_token_id"]; deltas = {}
    baseline = c["rows"][0]["positive_minus_negative_log_likelihood"]
    for row,item in zip(c["rows"],cp["inputs"]):
        contrast_ok &= row["label"]==item["label"] and sha(local(row["path"]))==row["image_sha256"]
        for candidate,answer in zip(row["candidate_scores"],[cp["positive"],cp["negative"]]):
            contrast_ok &= (candidate["answer_including_termination"]==answer and candidate["token_count_including_EOS"]==len(tok(answer,add_special_tokens=False)["input_ids"])+1
                and len(candidate["token_log_probabilities"])==candidate["token_count_including_EOS"]
                and np.isclose(sum(candidate["token_log_probabilities"]),candidate["sum_log_probability"],atol=1e-5))
        margin = row["candidate_scores"][0]["sum_log_probability"]-row["candidate_scores"][1]["sum_log_probability"]
        contrast_ok &= np.isclose(margin,row["positive_minus_negative_log_likelihood"])
        deltas[row["label"]] = margin-baseline
    check("eleven_contrastive_rows_include_both_complete_answers_and_eos", len(c["rows"])==len(cp["inputs"])==11 and contrast_ok and eos_id==151645)
    data = np.load(run/"contrastive/contrastive_maps.npz")
    check("contrastive_gradient_maps_finite_nonzero_signed_consistent", c["rows"][0]["gradient_finite_and_nonzero"]
        and all(v.shape==(256,) and np.isfinite(v).all() for v in data.values())
        and data["gradient_L2"].max()>0
        and np.allclose(data["gradient_times_input_signed"],data["gradient_times_input_positive"]-data["gradient_times_input_negative"]))
    check("runtime_records_frozen_parameters_no_updates_no_parameter_gradients", d["all_parameters_frozen"] and d["frozen_parameter_count"]==745 and all(r["parameter_versions_unchanged"] and r["no_parameter_gradients"] for r in [d,c]))
    check("exact_separate_generation_forward_backward_counts", d["generation_calls"]==16 and d["teacher_forced_forward_calls"]==16 and d["backward_objectives"]==9 and c["generation_calls"]==0 and c["teacher_forced_forward_calls"]==22 and c["backward_objectives"]==2)
    check("no_motion_physics_or_training_recorded", all(d[k]==0 for k in ["actions_executed","training_runs","new_physics_steps"]))
    check("both_model_runs_restricted_to_gpu0_uuid", all(r["CUDA_VISIBLE_DEVICES"]=="GPU-1cd43954-ea65-e5db-2702-6b686d59f674" for r in [d,c]))
    check("run_sources_match_current_reviewed_scripts", all(sha(a)==sha(b) for a,b in
        [(run/"analyze_visual_attribution.py",LAB/"scripts/analyze_visual_attribution.py"),
         (run/"check_vlm.py",LAB/"scripts/check_vlm.py"),
         (run/"contrastive/analyze_sink_contrastive.py",LAB/"scripts/analyze_sink_contrastive.py"),
         (run/"figures/render_visual_attribution.py",LAB/"scripts/render_visual_attribution.py")]))
    previous = {}
    for label,path in [("recognition",LAB/"runs/m4_rgb_presence_20261115_v1/audit.json"),
                       ("segments",LAB/"runs/vlm_segment_validation_receipt_20261115.json")]:
        old = read(path); bad = [name for name,h in old["artifact_sha256"].items() if not (ROOT/name).is_file() or sha(ROOT/name)!=h]
        previous[label] = {"files":len(old["artifact_sha256"]),"mismatches":bad}
    check("previous_recognition_and_segment_artifacts_preserved", all(not r["mismatches"] for r in previous.values()))
    protected = read(LAB/"environment_audit_20261114.json")["protected_before_sha256"]
    check("all_12_protected_files_unchanged", len(protected)==12 and all(sha(ROOT/name)==h for name,h in protected.items()))
    frozen = {}
    for label,base,manifest in [
        ("depth_v17","depth_method/candidates/rgbd-v4-target-centered-v17/source","depth_method/candidates/rgbd-v4-target-centered-v17/source_sha256.json"),
        ("memory_v26","memory-bench/runs/recovery_scheduler_candidate_20261112_v3/source_snapshot","memory-bench/runs/recovery_scheduler_candidate_20261112_v3/source_sha256.json")]:
        entries = read(ROOT/manifest); bad = [name for name,h in entries.items() if sha(ROOT/base/name)!=h]
        frozen[label] = {"files":len(entries),"mismatches":bad}
    check("485_depth_and_599_memory_frozen_sources_preserved", [r["files"] for r in frozen.values()]==[485,599] and all(not r["mismatches"] for r in frozen.values()))
    fm = read(run/"figures/manifest.json")
    check("all_ten_figure_files_match_render_manifest", len(fm["figures"])==10 and all(sha(run/"figures"/name)==h for name,h in fm["figures"].items())
        and fm["source_report_sha256"]==sha(run/"attribution.json") and fm["source_contrastive_sha256"]==sha(run/"contrastive/contrastive.json"))
    # Scientific checks describe evidence integrity, never a recognition acceptance gate.
    source = run/(receipt.stem+"_source"); source.mkdir(exist_ok=False)
    for name in ["audit_visual_attribution.py","render_visual_attribution.py","analyze_visual_attribution.py","analyze_sink_contrastive.py","check_vlm.py"]:
        path=LAB/"scripts"/name; ast.parse(path.read_text()); shutil.copy2(path,source/name)
    gpu = subprocess.check_output(["nvidia-smi","--query-compute-apps=pid,gpu_uuid,used_memory","--format=csv,noheader"],text=True).splitlines()
    check("no_compute_process_on_used_gpu_after_runs", all("GPU-1cd43954-ea65-e5db-2702-6b686d59f674" not in line for line in gpu))
    artifacts = {str(path.relative_to(ROOT)):sha(path) for path in sorted(run.rglob("*")) if path.is_file()}
    for path in [Path(str(run)+".log"),LAB/"runs/m4_sink_contrastive_20261115_v1.log"]:
        artifacts[str(path.relative_to(ROOT))]=sha(path)
    result = {"created_utc":datetime.now(timezone.utc).isoformat(),
        "status":"diagnostic_completed_recognition_not_accepted", "checks":checks,
        "all_evidence_integrity_checks_passed":all(checks.values()),
        "objective_audit":objectives,"full_answer_score_deltas":deltas,
        "attention_reduction_precision":reduction_diagnostics,
        "audit_revision_note":"Initial audit.json retained. Replaced the auditor's float32 numpy reduction with a float64 reference; the same rtol=1e-6/atol=1e-9 applies. No model, map, answer or acceptance threshold changed.",
        "observed_response_pattern":{"target_changed_to_absent":target_changed,"target_conditions":4,
                                     "background_kept_original_answer":background_unchanged,"background_conditions":6},
        "counts":{"new_generations":16,"teacher_forced_forwards":38,"backward_objectives":11,"new_physics_steps":0,"actions":0,"training_runs":0},
        "previous_artifact_preservation":previous,"frozen_source_preservation":frozen,
        "artifact_sha256":artifacts,"gpu_processes_after":gpu,
        "scope":"Independent token/array/image/provenance consistency audit, not an independent model rerun or recognition benchmark.",
        "limits":["Two reused images; sink occlusion uses just one image/question. Conditions are not independent sampled scenes.",
                  "Generation capture and runtime gradient/parameter flags are checked against saved records; model computation was not rerun by the auditor.",
                  "Perturbed free-response tokens were not separately archived; their response strings and executed-call logs were preserved.",
                  "Language and output format change together between natural and JSON prompts.",
                  "Full-answer contrastive score is post-hoc and length-dependent; original margin is negative despite positive greedy output.",
                  "Feature attribution has global vision context and coarse token supports; not a pixel-precise detector."]}
    receipt.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({"status":result["status"],"checks_passed":sum(checks.values()),"checks_total":len(checks),"failed":[k for k,v in checks.items() if not v],"counts":result["counts"]},indent=2))
    return 0 if all(checks.values()) else 2


if __name__=="__main__": raise SystemExit(main())
