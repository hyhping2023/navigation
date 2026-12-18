"""Closed-loop state BC policy for the B1 kitchen task."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import torch
from torch import nn
from training.b1_common import HISTORY, frame_features, unnormalize_action
CHECKPOINT = Path(__file__).resolve().parent.parent / "training/runs/b1_state_bc/checkpoint.pt"
class BCPolicy(nn.Module):
    def __init__(self,in_dim,hidden=256):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(in_dim,hidden),nn.LayerNorm(hidden),nn.SiLU(),nn.Linear(hidden,hidden),nn.LayerNorm(hidden),nn.SiLU(),nn.Linear(hidden,hidden//2),nn.SiLU(),nn.Linear(hidden//2,22))
    def forward(self,x):
        y=self.net(x); return y[:,:21],y[:,21]
_model=None; _mean=None; _std=None; _hist=[]; _episode=None
def _load():
    global _model,_mean,_std
    if _model is not None: return
    ckpt=torch.load(CHECKPOINT,map_location="cpu",weights_only=False)
    _mean=np.asarray(ckpt["mean"],dtype=np.float32); _std=np.asarray(ckpt["std"],dtype=np.float32)
    m=BCPolicy(int(ckpt["in_dim"]),int(ckpt["hidden"])); m.load_state_dict(ckpt["model"]); m.eval(); _model=m
def act(obs):
    global _hist,_episode
    _load()
    if obs.get("reset"): _hist=[]; _episode=obs.get("episode_id")
    feat=frame_features(obs); _hist.append(feat); _hist=_hist[-HISTORY:]
    hist=list(_hist)
    if len(hist)<HISTORY: hist=[hist[0]]*(HISTORY-len(hist))+hist
    x=np.concatenate(hist).astype(np.float32); x=(x-_mean)/_std
    with torch.no_grad(): pred,done=_model(torch.from_numpy(x[None,:]))
    a=pred[0].numpy().astype(np.float32); joints,vel=unnormalize_action(obs,a)
    step=int(obs.get("step",0)); done=bool(done.item()>0.5 and step>=120)
    return {"joints":joints.tolist(),"base_velocity":vel.tolist(),"done":done}
