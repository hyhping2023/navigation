"""Render measured offline query costs and the labelled cumulative-bias replay."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise RuntimeError("Do not overwrite an existing figure")
    primitive=json.loads((a.runs/"m2_primitive_envelope_20261114_v2/primitive_envelope.json").read_text())
    budget=json.loads((a.runs/"m1_pose_consistency_20261114_v2/pose_consistency.json").read_text())
    decisions=json.loads((a.runs/"m1_pose_consistency_20261114_v2/causal_decisions.json").read_text())
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),layout="constrained")
    ax=axes[0];rows=primitive["measured_motion_queries"];x=np.arange(len(rows));width=.35
    for offset,key,label,color in [(-width/2,"reference","Sampled sweep","#58768c"),(width/2,"envelope","Primitive envelope","#b66b36")]:
        values=[r[key]["wall_s"] for r in rows]
        bars=ax.bar(x+offset,values,width,label=label,color=color)
        ax.bar_label(bars,labels=[f"{v:.3f}" for v in values],padding=3,fontsize=8)
    ax.set(yscale="log",ylim=(.1,55),xticks=x,xticklabels=[r["name"] for r in rows],
        ylabel="Offline wall time per complete query (s)",title="Both implementations use selective pixel proofs\nSingle query per direction; no online timing acceptance")
    ax.axhline(.2,color="black",lw=1,ls=":",label="0.2 s requested segment")
    ax.legend(fontsize=8);ax.grid(axis="y",alpha=.2)
    ax=axes[1];rows=[r for r in decisions["biased"] if r["time_s"]<=2.1]
    ax.plot([r["time_s"] for r in rows],[r["monitor"]["yaw_disagreement_lower_bound_rad"] for r in rows],
        "o-",color="#b66b36",label="Observed discrepancy + reserve")
    errors=[r for r in budget["evaluation_only"]["biased"]["errors"] if r["time_s"]<=2.1]
    ax.plot([r["time_s"] for r in errors],[r["yaw_rad"] for r in errors],"--",color="#58768c",label="Actual yaw error (evaluation only)")
    allocation=budget["config"]["allocated_yaw_rad"]
    fault=budget["first_fault"]["time_s"];violation=budget["evaluation_only"]["biased"]["first_yaw_budget_violation_s"]
    ax.axhline(allocation,color="black",lw=1,label="Provisional yaw allocation")
    ax.axvline(fault,color="#b66b36",ls=":",label=f"Offline fault at {fault:.1f} s")
    ax.axvline(violation,color="#58768c",ls=":",label=f"First scored violation at {violation:.1f} s")
    ax.set(xlabel="Recorded simulation time (s)",ylabel="Yaw (rad)",
        title="Encoder scale x1.25; gyro bias +0.015 rad/s\nDisagreement is not a calibrated error upper bound")
    ax.legend(fontsize=8,loc="upper left");ax.grid(alpha=.2)
    fig.suptitle("Offline components only | explicit static startup prior retained | motor authority remains off",fontsize=11)
    a.output.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.output,dpi=170)
    print(a.output)


if __name__=="__main__":main()
