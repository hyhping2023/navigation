"""Standalone engineering figure; analytic corridor and actual fault stops."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"vlm_memory_lab/src"))
from vlm_memory_lab.geometry.free_volume import box_vertices, local_from_base
from vlm_memory_lab.geometry.v17_pixel_volume import transform


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runtime-dir",type=Path,required=True)
    p.add_argument("--sweep-dir",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise RuntimeError("Refuse to overwrite a figure")
    runtime=json.loads((a.runtime_dir/"runtime.json").read_text())
    sweep=json.loads((a.sweep_dir/"volume_sweep.json").read_text())
    if runtime["status"]!="passed" or not sweep["all_checks_passed"]:raise ValueError("Unvalidated inputs")
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    ax=axes[0]
    for angle,color,label in [(0,"tab:green","Entry heading: supported"),(np.deg2rad(20),"tab:orange","After 20 deg turn: denied")]:
        for i,box in enumerate(runtime["collision_bounds_from_current_usd"]):
            low,high=np.array(box["bounds_base_m"])
            vv=transform(box_vertices(low-[.04,.04,0],high+[.04,.04,0]),local_from_base([0,0,angle]))
            ax.add_patch(Polygon(vv[::2,:2],closed=True,facecolor=color,edgecolor=color,alpha=.15,label=label if i==0 else None))
        end=-.15*np.array([np.cos(angle),np.sin(angle)])
        ax.annotate("",xy=end,xytext=(0,0),arrowprops={"arrowstyle":"->","color":color,"lw":2})
    for y in [-.29,.29]:ax.axhline(y,color="black",ls="--",lw=1)
    ax.set(xlim=(-.45,.4),ylim=(-.43,.43),xlabel="Local x (m)",ylabel="Local y (m)",title="Analytic corridor control\nFull body changes when heading changes")
    ax.set_aspect("equal");ax.legend(fontsize=8,loc="lower right");ax.grid(alpha=.2)
    ax=axes[1]
    faults=runtime["gate_probe"]["faults"]
    values=[f["braking_translation_eval_only_m"]*1000 for f in faults]
    ax.bar(["Tracking\ninvalid","Evidence\nexpired","Anchor\nchanged"],values,color="tab:blue",width=.6)
    ax.axhline(4,color="tab:red",ls="--",label="Unchanged 4 mm check")
    for i,v in enumerate(values):ax.text(i,v+.1,f"{v:.3f} mm",ha="center",fontsize=9)
    ax.set(ylabel="Motion after fault, evaluation only (mm)",ylim=(0,4.7),title="Native injected-fault result\nFixed-start diagnostic motion fixture")
    ax.grid(axis="y",alpha=.2);ax.legend(fontsize=8)
    fig.suptitle("Nominal sweep evidence and motor-stop validation | no autonomous retreat acceptance",fontsize=11)
    fig.savefig(a.output,dpi=170)
    print(a.output)


if __name__=="__main__":main()
