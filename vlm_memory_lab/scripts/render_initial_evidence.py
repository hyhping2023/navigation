"""Show actual source partitions and unchanged evidence deadlines."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cover-dir",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise RuntimeError("Do not overwrite an existing figure")
    r=json.loads((a.cover_dir/"initial_cover.json").read_text())
    peak=next(x for x in r["snapshots"] if x["index"]==r["peak_index"])
    proof=peak["body_proofs"][0]["proof"]
    if not proof["geometry_supported"]:raise ValueError("Peak body was not completely covered")
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout="constrained")
    ax=axes[0]
    kinds={"privileged_fixed_setup_prior":("tab:blue","Fixed startup prior"),"measured_depth":("tab:orange","Measured depth")}
    labelled=set()
    # A fixed-Y slice avoids plotting multiple overlapping partitions as if they
    # were independent space; every rectangle is a full source-backed leaf.
    slice_y=-.25
    for leaf in proof["leaves"]:
        low,high=np.array(leaf["low_m"]),np.array(leaf["high_m"])
        if not low[1]<=slice_y<high[1]:continue
        color,label=kinds[leaf["kind"]]
        ax.add_patch(Rectangle((low[0],low[2]),high[0]-low[0],high[2]-low[2],
            color=color,alpha=.5,label=label if label not in labelled else None))
        labelled.add(label)
    ax.axhline(.1,color="black",ls="--",lw=1,label="Retained low blind band")
    ax.set(xlim=(-.36,.38),ylim=(.03,.27),xlabel="Fixed local x (m)",ylabel="Height (m)",
        title="Actual base-volume source partition\ny = -0.25 m slice, peak forward position")
    ax.legend(fontsize=8,loc="upper left");ax.grid(alpha=.2)
    ax=axes[1]
    prior=next(l for l in proof["leaves"] if l["kind"]=="privileged_fixed_setup_prior")
    sources=[("Startup prior",prior["observed_s"],prior["valid_until_s"],"tab:blue")]
    sources += [(f"Depth frame {s['source_frame_id']}",s["observed_s"],s["valid_until_s"],"tab:orange") for s in sorted(proof["depth_sources"],key=lambda x:x["source_frame_id"])]
    for i,(label,observed,until,color) in enumerate(sources):
        ax.hlines(i,observed,until,color=color,lw=4);ax.plot(observed,i,"o",color=color)
        ax.text(until+.05,i,f"{until:.1f}s",va="center",fontsize=8)
    ax.axvline(peak["time_s"],color="black",ls="--",label=f"Query {peak['time_s']:.1f}s")
    ax.axvline(peak["time_s"]+.5,color="tab:red",ls=":",label="Required stop horizon")
    ax.set(yticks=range(len(sources)),yticklabels=[s[0] for s in sources],xlabel="Simulation evidence time (s)",
        xlim=(.8,17),ylim=(-.6,len(sources)-.4),title="Each witness keeps its own expiry\nQueries and trajectory do not renew evidence")
    ax.legend(fontsize=8,loc="upper right");ax.grid(axis="x",alpha=.2)
    fig.suptitle("Conditional initial evidence + measured depth | no-prior condition still fails | no motor authority",fontsize=11)
    fig.savefig(a.output,dpi=170)
    print(a.output)


if __name__=="__main__":main()
