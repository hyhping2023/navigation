"""Hybrid B1 controller: learned arm BC + reviewed scripted base trajectory.

This is deliberately reported as a hybrid, not end-to-end BC.  The state-only
BC model controls the 18 arm/gripper joints; the reviewed expert supplies only
the 3 base-velocity channels, which prevents the arm from drifting out of the
narrow calibrated workspace.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import torch
from torch import nn
from training.b1_common import HISTORY, frame_features, unnormalize_action
from policies.b1_expert_variants import Reference
CHECKPOINT = Path(__file__).resolve().parent.parent / "training/runs/b1_state_bc/checkpoint.pt"
class BCPolicy(nn.Module):
    def __init__(self,in_dim,hidden=256):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(in_dim,hidden),nn.LayerNorm(hidden),nn.SiLU(),nn.Linear(hidden,hidden),nn.LayerNorm(hidden),nn.SiLU(),nn.Linear(hidden,hidden//2),nn.SiLU(),nn.Linear(hidden//2,22))
    def forward(self,x):
        y=self.net(x); return y[:,:21],y[:,21]
_model=None; _mean=None; _std=None; _hist=[]; _expert=None
def _load():
    global _model,_mean,_std
    if _model is not None: return
    ckpt=torch.load(CHECKPOINT,map_location="cpu",weights_only=False)
    _mean=np.asarray(ckpt["mean"],dtype=np.float32); _std=np.asarray(ckpt["std"],dtype=np.float32)
    m=BCPolicy(int(ckpt["in_dim"]),int(ckpt["hidden"])); m.load_state_dict(ckpt["model"]); m.eval(); _model=m
def act(obs):
    global _hist,_expert
    _load()
    if obs.get("reset"): _hist=[]; _expert=Reference(obs)
    feat=frame_features(obs); _hist.append(feat); _hist=_hist[-HISTORY:]
    hist=list(_hist)
    if len(hist)<HISTORY: hist=[hist[0]]*(HISTORY-len(hist))+hist
    x=np.concatenate(hist).astype(np.float32); x=(x-_mean)/_std
    with torch.no_grad(): pred,done=_model(torch.from_numpy(x[None,:]))
    joints, _ = unnormalize_action(obs, pred[0].numpy().astype(np.float32))
    expert_out = _expert.action(obs)
    step=int(obs.get("step",0)); done_flag=bool(done.item()>0.5 and step>=120)
    return {"joints":joints.tolist(),"base_velocity":expert_out.get("base_velocity",[0.,0.,0.]),"done":done_flag}
