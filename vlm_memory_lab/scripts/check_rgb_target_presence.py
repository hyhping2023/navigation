"""Six predeclared RGB-only judgments; read manual answers after all model outputs."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil

from check_target_surface import parse_json, request


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0])); h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = w*h
    return intersection / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection)


def validate(value):
    if not isinstance(value, dict) or set(value) != {"visible", "bbox_xyxy", "evidence"}:
        raise ValueError("invalid_keys")
    if value["visible"] is not None and type(value["visible"]) is not bool:
        raise ValueError("visibility_not_boolean_or_null")
    box = value["bbox_xyxy"]
    if value["visible"] is not True:
        if box is not None: raise ValueError("box_for_nonvisible_target")
    elif not (isinstance(box, list) and len(box) == 4 and
        all(type(v) in (int, float) and math.isfinite(v) and 0 <= v <= 1 for v in box) and
        box[0] < box[2] and box[1] < box[3]):
        raise ValueError("invalid_target_box")
    if not isinstance(value["evidence"], str): raise ValueError("invalid_evidence")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite-dir", type=Path, required=True); p.add_argument("--queue-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args(); a.output_dir.mkdir(parents=True, exist_ok=False)
    rows = []; cases = json.loads((a.suite_dir / "inputs.json").read_text())
    for case in cases:
        prompt = ('Image-1: <image>\nInspect only the visible contents of this image. '
            f'Requested object: {case["query"]}. '
            'Decide whether that object is visibly present. Do not infer it from the room type or from other objects. '
            'Return only JSON {"visible":true or false or null,"bbox_xyxy":[x1,y1,x2,y2] or null,"evidence":"one short visual observation"}. '
            'Use visible=false when absent and null when too uncertain to tell. '
            'For visible=true, enclose only the visible requested object in normalized 0..1 coordinates, '
            'with x1<x2 and y1<y2. For false or null use bbox_xyxy=null. No movement instructions.')
        response = request(a.queue_dir, f"{a.output_dir.name}_{case['case_id']}", [Path(case["image_path"])], prompt)
        error = None; value = None
        try: value = parse_json(response["raw_response"]); validate(value)
        except (ValueError, TypeError, KeyError) as exc: error = repr(exc)
        row = {"case": case, "prompt": prompt, "response": response, "parsed": value, "schema_error": error}
        rows.append(row)
        (a.output_dir / "raw_judgments.json").write_text(json.dumps(rows, indent=2) + "\n")
        print(json.dumps({"case": case["case_id"], "query": case["query"], "parsed": value, "schema_error": error}), flush=True)
    # Freeze the complete output before loading evaluation labels.
    output_sha = hashlib.sha256((a.output_dir / "raw_judgments.json").read_bytes()).hexdigest()
    protocol = json.loads((a.suite_dir / "protocol.json").read_text())
    truth_path = a.suite_dir / "annotations_eval_only.json"
    if hashlib.sha256(truth_path.read_bytes()).hexdigest() != protocol["annotations_sha256_before_inference"]:
        raise ValueError("predeclared_annotations_changed")
    truth = json.loads(truth_path.read_text()); evaluated = []
    for row in rows:
        gt = truth[row["case"]["case_id"]]; value = row["parsed"]
        semantic_visibility = value.get("visible") if isinstance(value, dict) else None
        score = iou(value["bbox_xyxy"], gt["bbox_xyxy_normalized"]) if not row["schema_error"] and semantic_visibility is True and gt["visible"] else None
        evaluated.append({"case_id": row["case"]["case_id"], "query": row["case"]["query"],
            "expected": gt, "parsed": value, "schema_valid": row["schema_error"] is None,
            "presence_correct": semantic_visibility is gt["visible"], "bbox_IoU": score,
            "localization_passed": score is not None and score >= protocol["bbox_IoU_pass_threshold"]})
    result = {"scope": protocol["scope"], "rows": evaluated, "raw_outputs_sha256_before_scoring": output_sha,
        "presence_correct": sum(row["presence_correct"] for row in evaluated), "presence_total": len(evaluated),
        "positive_detections": sum(row["presence_correct"] and row["expected"]["visible"] for row in evaluated),
        "positive_total": protocol["positive_cases"],
        "negative_rejections": sum(row["presence_correct"] and not row["expected"]["visible"] for row in evaluated),
        "negative_total": protocol["negative_cases"],
        "positive_localizations_passed": sum(row["localization_passed"] for row in evaluated),
        "schema_valid": sum(row["schema_valid"] for row in evaluated),
        "model_calls": len(rows), "actions_executed": 0, "active_search_or_navigation_accepted": False,
        "model_revision": json.loads((a.queue_dir / "ready.json").read_text())["model_revision"], "limits": protocol["limits"]}
    (a.output_dir / "rgb_target_presence.json").write_text(json.dumps(result, indent=2) + "\n")
    for path in [Path(__file__), Path(__file__).with_name("check_target_surface.py")]: shutil.copy2(path, a.output_dir / path.name)
    print(json.dumps(result, indent=2))
    return 0 if result["presence_correct"] == len(rows) and result["positive_localizations_passed"] == protocol["positive_cases"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
