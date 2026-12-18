"""Plot only recorded target estimates, issued proposals and physical progress."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--runtime-dir",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise RuntimeError("Do not overwrite a figure")
    r=json.loads((a.runtime_dir/"runtime.json").read_text());audit=json.loads((a.runtime_dir/"independent_audit.json").read_text())
    fig,axes=plt.subplots(1,3,figsize=(15,4.7),layout="constrained")
    selection=r["current_view_grounding"]["candidate_selection"]
    response_id=selection["response"]["request_id"]
    axes[0].imshow(Image.open(a.runtime_dir/f"{response_id}_candidates.png"));axes[0].axis("off")
    axes[0].set_title(f"VLM selected candidate {selection['parsed']['candidate_id']}\nRGB/depth candidates; no target-map input")
    rows=audit["target_evaluation_only"];x=np.arange(len(rows))
    axes[1].plot(x,[d["measured_gap_m"]*100 for d in rows],"o-",label="Measured front-rim gap")
    axes[1].plot(x,[d["expected_gap_eval_only_m"]*100 for d in rows],"s--",label="Actual gap (evaluation only)")
    axes[1].set(xticks=x,xticklabels=["Commit 1","Commit 2","Commit 3"],ylabel="Front clearance (cm)",title="Three post-inference fresh observations\nAbout 1 mm error in this fixed scene")
    axes[1].legend(fontsize=8);axes[1].grid(alpha=.2)
    ax=axes[2];labels=[s["name"].replace("native_vlm_","Turn ") for s in r["segments"]]
    actual=[s["gt_forward_eval_only_m"]*1000 for s in r["segments"]]
    ax.bar(labels,actual,color="#58768c");ax.bar_label(ax.containers[0],fmt="%.3f mm")
    ax.set(ylim=(0,3.2),ylabel="Actual forward travel including stop (mm)",title="Each proposal requested 10 mm\nOnly a 0.2 s segment was executed")
    ax.text(.5,.88,"Third forward proposal rejected\nModel ignored known geometry denial",ha="center",transform=ax.transAxes,color="#a23e32",fontsize=9)
    fig.suptitle("Functional paused-physics diagnostic | two actual segments | no arrival or retreat acceptance",fontsize=12)
    a.output.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.output,dpi=160);print(a.output)


if __name__=="__main__":main()
