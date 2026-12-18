"""Inference for the B1 arm model. Scripted base only. Never dispatches an expert arm action."""
import os, base64, sys
from pathlib import Path
from collections import deque
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parents[1])]
import numpy as np
import torch
from learn import Net, H, K, draw
from cache_rgb import decode
from training.b1_common import action_target, frame_features
from policies.b1_expert_variants import Reference
torch.set_num_threads(1)

class ArmPolicy:
    def __init__(self,path,obs):
        ck=torch.load(path,map_location='cpu',weights_only=True)
        info=ck['info']
        assert info['hist']==H and info['horizon']==K
        self.net=Net(info['kind'])
        self.net.load_state_dict(ck['weights']); self.net.eval()
        self.g=torch.Generator().manual_seed(9191)
        self.info=info
        self.xmu,self.xsd,self.amu,self.asd=[np.asarray(info[k],np.float32) for k in ('xmu','xstd','amu','astd')]
        self.hist=deque(maxlen=H)
        self.chunks=deque(maxlen=K)
        self.base=Reference(obs)
        self.step=0
    @torch.inference_mode()
    def infer(self,obs):
        assert obs['step']==self.step
        self.step+=1
        s=frame_features(obs)[:22]
        prev=action_target(obs,obs['previous_action'])[:21] if obs['step'] else np.r_[s[:18],np.zeros(3,np.float32)]
        v=np.clip((np.r_[s,prev]-self.xmu)/self.xsd,-12,12)
        if self.info.get('disable_prev'): v[22:]=0
        self.hist.append(v)
        while len(self.hist)<H: self.hist.append(v)
        x=torch.from_numpy(np.stack(self.hist)[None])
        im=torch.from_numpy(decode(base64.b64decode(obs['rgb']))[None]) if self.net.vis else None
        u,logit=draw(self.net,x,im,self.g)
        if self.info.get('relative'):
            block=(prev[None,:18]+u[0].numpy()*self.info['dsd']+self.info['dmu']).clip(-1,1)
        else:
            block=(u[0].numpy()*self.asd+self.amu).clip(-1,1)
        if not np.isfinite(block).all() or not torch.isfinite(logit).all(): raise ValueError('Nonfinite prediction')
        self.chunks.appendleft(block)
        # For step t use estimates (t|t), (t|t-1), ...; newest estimates have larger weights.
        a=np.average([p[i] for i,p in enumerate(self.chunks)],axis=0,weights=np.exp(-.5*np.arange(len(self.chunks))))
        lo,hi=np.asarray(obs['joint_limits']).T
        return (lo+(a+1)*.5*(hi-lo)).clip(lo,hi).tolist(),float(logit.sigmoid().item())
    def action(self,obs):
        q,stop=self.infer(obs)
        if stop>=.5:return {'done':True}
        velocity=self.base.action(obs).get('base_velocity',[0.,0.,0.])
        return {'joints':q,'base_velocity':velocity}

_instance=None
def act(obs):
    global _instance
    if obs.get('reset'):_instance=ArmPolicy(os.environ['MODEL_PATH'],obs)
    return _instance.action(obs)
