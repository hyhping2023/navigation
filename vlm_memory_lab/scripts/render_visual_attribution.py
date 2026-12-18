"""Render saved attribution arrays without inference or spatial smoothing."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image


def read(path): return json.loads(path.read_text())
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def content_grid(values):
    # Exact token support: 448-square input, 640x360 -> 448x252, y padding 98.
    square = np.repeat(np.repeat(values.reshape(16, 16), 28, 0), 28, 1)
    return square[98:350, :]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args(); run = args.run_dir
    out = run / "figures"; out.mkdir(exist_ok=False)
    report = read(run / "attribution.json"); protocol = read(run / "protocol.json")
    contrastive = read(run / "contrastive/contrastive.json")
    cases = {c["id"]: c for c in report["cases"]}
    sink = np.asarray(Image.open(run / "input_01.png").convert("RGB"))
    board = np.asarray(Image.open(run / "input_02.png").convert("RGB"))
    rois = protocol["evaluation_ROIs_only_not_model_prompts"]
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "figure.facecolor": "white"})
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(),
        "source_report_sha256": sha(run / "attribution.json"),
        "source_contrastive_sha256": sha(run / "contrastive/contrastive.json"),
        "rendering": "16x16 block support expanded to 448; crop y=98:350; no interpolation, smoothing, thresholding or head/layer selection",
        "normalization": "Each nonnegative map has its own 0-to-visible-content-max color scale; raw maxima and ROI enrichment printed; colors are not comparable across panels.",
        "ROI_note": "Manual outlines are evaluation only. On sink-view board queries the outline is the actual sink, NOT an absent board annotation.",
        "figures": {}}

    def outlines(ax, view="room"):
        for name, color, style in [("target_context", "cyan", "--"), ("target_tight", "lime", "-")]:
            x1, y1, x2, y2 = rois[view][name]
            ax.add_patch(Rectangle((x1, y1), x2-x1, y2-y1, fill=False,
                                   edgecolor=color, linestyle=style, linewidth=1.5))

    def base(ax, image, title, view="room"):
        ax.imshow(image, extent=(0, 640, 360, 0)); outlines(ax, view)
        ax.set(xlim=(0, 640), ylim=(360, 0), title=title); ax.set_axis_off()

    def overlay(ax, image, values, title, metric, view="room"):
        base(ax, image, title, view)
        grid = content_grid(values); vmax = float(grid.max())
        ax.imshow(grid, extent=(0, 640, 360, 0), interpolation="nearest", cmap="magma",
                  vmin=0, vmax=vmax if vmax else 1, alpha=.60)
        outlines(ax, view)
        ax.text(.01, .01, f"Basin/body enrichment={metric['ROI_enrichment_over_uniform_area']:.2f}x; max={vmax:.2e}",
                transform=ax.transAxes, fontsize=8, color="white", va="bottom",
                bbox={"facecolor": "black", "alpha": .75, "pad": 2})

    def save(fig, filename):
        fig.savefig(out / filename, dpi=160, bbox_inches="tight")
        fig.savefig(out / filename.replace(".png", ".pdf"), bbox_inches="tight")
        plt.close(fig)

    objective = cases["sink_present"]["objectives"][0]
    maps = np.load(run / "sink_present/decision_maps.npz")
    methods = [("attention_last4", "Attention: fixed last 4 layers, all heads"),
               ("feature_gradient_L2", "Projected-feature gradient L2"),
               ("feature_gradient_times_input_positive", "Positive feature x gradient"),
               ("feature_gradient_times_input_negative", "Negative feature x gradient magnitude"),
               ("local_attention_times_gradient_positive", "Positive local attention x gradient")]
    fig, axes = plt.subplots(2, 3, figsize=(16, 7.7), layout="constrained")
    base(axes.flat[0], sink, "Original RGB; answer: 'The sink is on the left'")
    for ax, (key, title) in zip(list(axes.flat)[1:], methods):
        overlay(ax, sink, maps[key], title, objective["ROI_diagnostics"]["target_tight"][key])
    fig.suptitle("Sink question: attribution of the actual answer token 'left'\n"
                 "Green = manual basin ROI; cyan = fixture/context. Each heatmap normalized separately.\n"
                 f"Attention mass to all image tokens = {objective['image_attention_mass_last4']:.4f}; maps are diagnostics, not detection boxes.", fontsize=13)
    save(fig, "sink_attention_gradient.png")

    selections = [("sink_present", "decision", "Chinese short answer / 'left'"),
                  ("sink_json_replay", "presence", "English JSON sink / true"),
                  ("sink_json_replay", "coordinates", "English JSON sink / coordinates (wrong box)"),
                  ("sink_json_replay", "direction", "English JSON sink / left"),
                  ("board_json_replay", "presence", "English JSON absent board / true (hallucination)"),
                  ("board_json_replay", "coordinates", "English JSON absent board / coordinates")]
    keys = [("attention_last4", "Attention, last 4"),
            ("feature_gradient_times_input_positive", "Positive feature x gradient"),
            ("local_attention_times_gradient_positive", "Positive local attention x gradient")]
    fig, axes = plt.subplots(len(selections), 3, figsize=(14, 16), layout="constrained")
    for row, (case_id, name, label) in enumerate(selections):
        obj = next(o for o in cases[case_id]["objectives"] if o["span"]["name"] == name)
        data = np.load(run / case_id / f"{name}_maps.npz")
        for col, (key, heading) in enumerate(keys):
            overlay(axes[row, col], sink, data[key],
                    f"{label}\n{heading}; span mean logP={obj['mean_log_probability']:.3g}",
                    obj["ROI_diagnostics"]["target_tight"][key])
    fig.suptitle("Same sink RGB, different output spans and question settings\n"
                 "All outlines mark the REAL SINK, including the absent-board hallucination rows.\n"
                 "Independent color scales; near-saturated scores can yield tiny gradients with bright normalized colors.", fontsize=12)
    save(fig, "output_span_comparison.png")

    fig, axes = plt.subplots(2, 2, figsize=(12, 7.8), layout="constrained")
    for ax, case_id, label in zip(axes.flat,
            ["sink_present", "sink_absent", "board_present", "board_absent"],
            ["Sink present: 'The sink is on the left'", "Sink absent: 'No sink seen'",
             "Board present: 'The board is on the table'", "Board absent: 'No board seen'"]):
        case = cases[case_id]; obj = case["objectives"][0]; view = case["view"]
        data = np.load(run / case_id / (obj["span"]["name"]+"_maps.npz"))
        overlay(ax, sink if view == "room" else board, data["attention_last4"],
                label+"\nScored: "+("full answer (fallback)" if case_id == "board_present" else ("left" if case_id == "sink_present" else "not seen")),
                obj["ROI_diagnostics"]["target_tight"]["attention_last4"], view)
    fig.suptitle("Four reused Chinese short-answer cases; fixed last-4-layer attention\n"
                 "Absent-query outlines mark the other visible fixture, NOT ground truth for the absent queried object.", fontsize=12)
    save(fig, "natural_answer_cases.png")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.1), layout="constrained")
    data = np.load(run / "contrastive/contrastive_maps.npz")
    for ax, (key, title) in zip(axes, [("gradient_times_input_positive", "Positive feature x gradient"),
                                     ("gradient_times_input_negative", "Negative feature x gradient magnitude"),
                                     ("gradient_L2", "Projected-feature gradient L2")]):
        overlay(ax, sink, data[key], title, contrastive["rows"][0]["ROI_diagnostics"]["target_tight"][key])
    fig.suptitle("Post-hoc supplement: full-answer positive-minus-negative log likelihood, including EOS\n"
                 "Not calibrated confidence; projected visual features already mix spatial context. Independent color scales.", fontsize=12)
    save(fig, "full_answer_contrastive_gradient.png")

    labels = ["target_tight", "target_context", "control_1", "control_2", "control_3"]
    region_names = ["Basin only", "Full fixture", "Background 1", "Background 2", "Background 3"]
    method_names = ["global_image_mean_fill", "Gaussian_blur_radius_18"]
    baseline = contrastive["rows"][0]["positive_minus_negative_log_likelihood"]
    fig = plt.figure(figsize=(15, 8.7), layout="constrained")
    gs = fig.add_gridspec(3, 5, height_ratios=[1.2, .8, .8])
    ax = fig.add_subplot(gs[0, :])
    deltas = {}
    for index, (method, color, short) in enumerate(zip(method_names, ["#b23b3b", "#3070a8"], ["Mean fill", "Gaussian blur"])):
        vals = [next(r for r in contrastive["rows"][1:] if r["region"] == region and r["method"] == method)["positive_minus_negative_log_likelihood"]-baseline for region in labels]
        deltas[method] = dict(zip(labels, vals)); pos = np.arange(5)+(index-.5)*.30
        ax.bar(pos, vals, width=.30, color=color, label=short)
        for x, y in zip(pos, vals): ax.text(x, y-.25 if y<0 else y+.18, f"{y:.2f}", ha="center", va="top" if y<0 else "bottom", fontsize=9)
    ax.axhline(0, color="black", lw=.8); ax.set_xticks(range(5), region_names)
    ax.set_ylabel("Score change vs original (log units)"); ax.set_ylim(-19, 3); ax.legend(loc="lower right")
    ax.set_title("Full-answer score change: logP('sink on left' + EOS) - logP('no sink seen' + EOS)\n"
                 "Original margin = -0.629; use CHANGE, not the margin sign, to assess perturbation sensitivity.")
    for method_idx, method in enumerate(method_names):
        for col, (region, title) in enumerate(zip(labels, region_names)):
            p = next(p for p in report["perturbations"] if p["region"] == region and p["method"] == method)
            ax = fig.add_subplot(gs[1+method_idx, col]); im = np.asarray(Image.open(run / Path(p["image_path"]).name))
            ax.imshow(im); x1,y1,x2,y2 = p["bbox_source_xyxy"]
            ax.add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,edgecolor="yellow",lw=1))
            ax.set_axis_off(); answer = "NO SINK SEEN" if p["free_response"] == "未看到水槽。" else "SINK ON LEFT"
            ax.set_title(title+" / "+("fill" if method_idx == 0 else "blur")+"\n"+answer, fontsize=10)
    fig.suptitle("Actual free responses: 4/4 target perturbations changed to 'no sink seen'; 6/6 background controls stayed 'sink on left'\n"
                 "Controls match full-fixture area. Two reused views, one sink perturbation view; no general recognition acceptance.", fontsize=12)
    save(fig, "sink_occlusion_evidence.png")
    manifest["occlusion_score_deltas"] = deltas
    shutil.copy2(__file__, out / Path(__file__).name)
    manifest["figures"] = {p.name: sha(p) for p in sorted(out.iterdir()) if p.suffix in [".png", ".pdf"]}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(json.dumps({"status": "rendered", "figure_files": len(manifest["figures"]), "output": str(out)}))


if __name__ == "__main__": main()
