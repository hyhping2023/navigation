"""Hybrid chunked arm BC + reviewed scripted base controller for B1."""
from __future__ import annotations
from pathlib import Path
import numpy as np, torch
from torch import nn
from training.b1_common import frame_features
from policies.b1_expert_variants import Reference
HISTORY=8; CHUNK=5
CHECKPOINT=Path(__file__).resolve().parent.parent/'training/runs/b1_chunk_bc/checkpoint.pt'
class ChunkBC(nn.Module):
    def __init__(self,in_dim,hidden=512):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(in_dim,hidden),nn.LayerNorm(hidden),nn.SiLU(),nn.Linear(hidden,hidden),nn.LayerNorm(hidden),nn.SiLU(),nn.Linear(hidden,hidden//2),nn.SiLU(),nn.Linear(hidden//2,18*CHUNK+1))
    def forward(self,x):
        y=self.net(x); return y[:,:18*CHUNK],y[:,18*CHUNK]
_model=None;_mean=None;_std=None;_hist=[];_expert=None;_queue=[];_last_done=False
def _load():
    global _model,_mean,_std
    if _model is not None:return
    ck=torch.load(CHECKPOINT,map_location='cpu',weights_only=False); _mean=np.asarray(ck['mean'],np.float32); _std=np.asarray(ck['std'],np.float32)
    m=ChunkBC(ck['in_dim'],ck['hidden']);m.load_state_dict(ck['model']);m.eval();_model=m
def act(obs):
    global _hist,_expert,_queue,_last_done
    _load()
    if obs.get('reset'):_hist=[];_expert=Reference(obs);_queue=[];_last_done=False
    _hist.append(frame_features(obs));_hist=_hist[-HISTORY:]
    h=list(_hist)
    if len(h)<HISTORY:h=[h[0]]*(HISTORY-len(h))+h
    if not _queue:
        x=np.concatenate(h).astype(np.float32);x=(x-_mean)/_std
        with torch.no_grad():pred,done=_model(torch.from_numpy(x[None,:]))
        arr=pred[0].numpy().astype(np.float32).reshape(CHUNK,18)
        limits=np.asarray(obs["joint_limits"],dtype=np.float32); lo=limits[:,0]; hi=limits[:,1]
        _queue=[np.clip(lo+((a+1.0)*0.5)*(hi-lo),lo,hi) for a in arr]
        _last_done=bool(done.item()>0.5)
    joints=_queue.pop(0) if _queue else np.asarray(obs['joints'],np.float32)
    eo=_expert.action(obs)
    step=int(obs.get('step',0)); return {'joints':joints.tolist(),'base_velocity':eo.get('base_velocity',[0.,0.,0.]),'done':bool(_last_done and step>=120)}
