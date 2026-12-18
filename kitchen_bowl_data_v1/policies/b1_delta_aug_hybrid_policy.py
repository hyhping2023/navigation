"""Hybrid noise-augmented delta BC arm + reviewed scripted base for B1."""
from __future__ import annotations
from pathlib import Path
import numpy as np,torch
from torch import nn
from policies.b1_expert_variants import Reference
CHECKPOINT=Path(__file__).resolve().parent.parent/'training/runs/b1_delta_aug/checkpoint.pt'
class DeltaBC(nn.Module):
    def __init__(self,hidden=256):
        super().__init__();self.net=nn.Sequential(nn.Linear(24,hidden),nn.LayerNorm(hidden),nn.SiLU(),nn.Linear(hidden,hidden),nn.LayerNorm(hidden),nn.SiLU(),nn.Linear(hidden,hidden//2),nn.SiLU(),nn.Linear(hidden//2,19))
    def forward(self,x):
        y=self.net(x);return y[:,:18],y[:,18]
_m=None;_mean=None;_std=None;_expert=None
def _load():
    global _m,_mean,_std
    if _m is not None:return
    ck=torch.load(CHECKPOINT,map_location='cpu',weights_only=False);_mean=np.asarray(ck['mean'],np.float32);_std=np.asarray(ck['std'],np.float32);m=DeltaBC(ck['hidden']);m.load_state_dict(ck['model']);m.eval();_m=m
def act(obs):
    global _expert
    _load()
    if obs.get('reset'):_expert=Reference(obs)
    j=np.asarray(obs['joints'],np.float32);lim=np.asarray(obs['joint_limits'],np.float32);lo,hi=lim[:,0],lim[:,1];span=hi-lo;jn=2*(j-lo)/np.maximum(span,1e-6)-1
    x,y,yaw=(float(v) for v in obs['base_pose']);f=np.concatenate([jn,np.array([x,y,np.sin(yaw),np.cos(yaw),float(obs.get('t',0))/120,float(obs.get('step',0))/600],np.float32)]);f=(f-_mean)/_std
    with torch.no_grad():pred,done=_m(torch.from_numpy(f[None,:]))
    delta=pred[0].numpy();q=np.clip(j+(delta*.5)*span,lo,hi);eo=_expert.action(obs);step=int(obs.get('step',0));return {'joints':q.tolist(),'base_velocity':eo.get('base_velocity',[0.,0.,0.]),'done':bool(done.item()>0.5 and step>=120)}
