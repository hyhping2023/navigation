"""Freeze two unannotated saved RGB views and manual scoring before inference."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

LAB = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args(); a.output_dir.mkdir(parents=True, exist_ok=False)
    sources = [LAB / "runs/m3_nearfield_capture_20261114_v1/rgb_first.png",
               LAB / "runs/m1_stationary_20261114_v6/rgb.png"]
    # Human visual annotations, never sent to the model. Both images are 640 x 360.
    labels = [[True, False, False], [False, True, False]]
    boxes = [[[292, 116, 424, 133], None, None], [None, [0, 98, 103, 143], None]]
    targets = ["cutting board", "sink basin", "refrigerator"]
    inputs = []; annotations = {}; provenance = []
    for i, source in enumerate(sources):
        dest = a.output_dir / f"view_{i+1:02d}.png"; shutil.copy2(source, dest)
        provenance.append({"image": dest.name, "source": str(source), "sha256": sha(source), "transformation": "byte-identical copy; no boxes or crops"})
        for j, target in enumerate(targets):
            case = f"view_{i+1:02d}_query_{j+1:02d}"
            inputs.append({"case_id": case, "image_path": str(dest.resolve()), "query": target})
            annotations[case] = {"visible": labels[i][j], "bbox_xyxy_normalized":
                [v / (640 if k % 2 == 0 else 360) for k, v in enumerate(boxes[i][j])] if boxes[i][j] else None,
                "label_source": "manual inspection of visible RGB; not scene-coordinate projection"}
    (a.output_dir / "inputs.json").write_text(json.dumps(inputs, indent=2) + "\n")
    truth = a.output_dir / "annotations_eval_only.json"; truth.write_text(json.dumps(annotations, indent=2) + "\n")
    protocol = {"scope": "RGB-only visible-object presence and localization on two saved views, no active search",
        "images": provenance, "case_count": 6, "positive_cases": 2, "negative_cases": 4,
        "annotations_sha256_before_inference": sha(truth), "bbox_IoU_pass_threshold": .5,
        "unknown_scored_as_unresolved": True, "candidate_boxes_given_to_model": False,
        "depth_or_scene_map_given_to_model": False, "model_input_labels": "only the requested object name",
        "limits": ["Two views, one positive example per board/basin; refrigerator has no positive example.",
            "Saved development observations, not independent held-out scenes or a search/navigation test.",
            "Thin/partial object boxes are manual approximate annotations; report continuous IoU too."]}
    (a.output_dir / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    shutil.copy2(__file__, a.output_dir / Path(__file__).name)
    print(json.dumps(protocol, indent=2))


if __name__ == "__main__":
    main()
