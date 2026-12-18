"""Scientific evidence figure: predictions over saved RGB, never model input."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite-dir", type=Path, required=True); p.add_argument("--result-dir", type=Path, required=True)
    a = p.parse_args(); out = a.result_dir / "rgb_target_presence.png"
    if out.exists(): raise RuntimeError("Do not overwrite an evidence figure")
    cases = json.loads((a.suite_dir / "inputs.json").read_text())
    result = json.loads((a.result_dir / "rgb_target_presence.json").read_text())
    fig, axes = plt.subplots(2, 3, figsize=(16, 7.2), layout="constrained")
    for ax, case, row in zip(axes.flat, cases, result["rows"]):
        data = np.array(Image.open(case["image_path"])); h, w = data.shape[:2]; ax.imshow(data); ax.axis("off")
        gt = row["expected"]; pred = row["parsed"]
        for bbox, color, label in [(gt["bbox_xyxy_normalized"], "#3cc270", "Manual reference"),
                                   (pred["bbox_xyxy"], "#ef4141", "Model box")]:
            if bbox is None: continue
            x1, y1, x2, y2 = bbox
            ax.add_patch(Rectangle((x1*w, y1*h), (x2-x1)*w, (y2-y1)*h, fill=False, edgecolor=color, linewidth=2))
            ax.text(x1*w, max(12, y1*h-4), label, color=color, fontsize=8, bbox={"facecolor": "black", "alpha": .65, "pad": 1})
        correct = "correct" if row["presence_correct"] else "FALSE POSITIVE"
        truth = "present" if gt["visible"] else "absent"
        prediction = "present" if pred["visible"] is True else "absent" if pred["visible"] is False else "uncertain"
        metric = f" | box IoU {row['bbox_IoU']:.3f}" if row["bbox_IoU"] is not None else ""
        ax.set_title(f"View {1 if case['case_id'].startswith('view_01') else 2} | query: {case['query']}\n"
                     f"Truth: {truth}; model: {prediction} ({correct}){metric}", fontsize=10)
    fig.suptitle("RGB-only target judgments | two saved views, six queries | no candidate boxes in model input\n"
                 "Presence 5/6; positive localization 0/2 at IoU >= 0.5 | scoring overlays added after inference", fontsize=12)
    fig.savefig(out, dpi=150); print(out)


if __name__ == "__main__":
    main()
