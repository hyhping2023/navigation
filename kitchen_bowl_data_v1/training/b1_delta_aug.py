#!/usr/bin/env python3
"""Noise-augmented delta BC for B1: learn small corrections around noisy states."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np, torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
class DeltaBC(nn.Module):
    def __init__(self,hidden=256):
        super().__init__();self.net=nn.Sequential(nn.Linear(24,hidden),nn.LayerNorm(hidden),nn.SiLU(),nn.Linear(hidden,hidden),nn.LayerNorm(hidden),nn.SiLU(),nn.Linear(hidden,hidden//2),nn.SiLU(),nn.Linear(hidden//2,19))
    def forward(self,x):
        y=self.net(x);return y[:,:18],y[:,18]
def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--output',required=True);p.add_argument('--epochs',type=int,default=160);p.add_argument('--batch-size',type=int,default=256);p.add_argument('--hidden',type=int,default=256);p.add_argument('--lr',type=float,default=3e-4);p.add_argument('--val-fraction',type=float,default=.2);p.add_argument('--split-seed',type=int,default=7);p.add_argument('--joint-noise',type=float,default=.025);p.add_argument('--base-noise',type=float,default=.01);p.add_argument('--cpu',action='store_true');a=p.parse_args()
    ds=np.load(a.dataset);F=ds['features'];A=ds['actions'];offs=ds['episode_offset'];lens=ds['episode_lengths'];epi=ds['episode_index']
    x=np.concatenate([F[:,:18],F[:,18:24]],axis=1).astype(np.float32);yabs=A[:,:18].astype(np.float32);done=A[:,21].astype(np.float32);es=epi
    mean=x.mean(0);std=np.maximum(x.std(0),0.05);xn=((x-mean)/std).astype(np.float32)
    unique=np.unique(es);rng=np.random.default_rng(a.split_seed);rng.shuffle(unique);nval=max(1,int(len(unique)*a.val_fraction));val=set(unique[:nval].tolist());mask=np.array([i in val for i in es]);tx,tabs,tdone=xn[~mask],yabs[~mask],done[~mask];vx,vabs,vdone=xn[mask],yabs[mask],done[mask]
    dev=torch.device('cuda' if torch.cuda.is_available() and not a.cpu else 'cpu');m=DeltaBC(a.hidden).to(dev);opt=torch.optim.AdamW(m.parameters(),lr=a.lr,weight_decay=1e-4);loader=DataLoader(TensorDataset(torch.from_numpy(tx),torch.from_numpy(tabs),torch.from_numpy(tdone)),batch_size=a.batch_size,shuffle=True)
    vxt=torch.from_numpy(vx).to(dev);vabs_t=torch.from_numpy(vabs).to(dev);vdone_t=torch.from_numpy(vdone).to(dev);best=1e9;state=None;hist=[]
    for ep in range(1,a.epochs+1):
        m.train();total=0.0
        for xb,ab,db in loader:
            xb,ab,db=xb.to(dev),ab.to(dev),db.to(dev)
            noisy=xb.clone()
            noisy[:,:18]+=a.joint_noise*torch.randn_like(noisy[:,:18])
            noisy[:,18:22]+=a.base_noise*torch.randn_like(noisy[:,18:22])
            target_delta=torch.clamp(ab-noisy[:,:18],-1,1)
            pred,dlog=m(noisy)
            loss=torch.mean(torch.abs(pred-target_delta))+0.2*torch.mean((pred-target_delta)**2)+0.05*torch.nn.functional.binary_cross_entropy_with_logits(dlog,db)
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);opt.step();total+=float(loss.detach())*len(xb)
        m.eval()
        with torch.no_grad():
            pred,dlog=m(vxt);target_delta=torch.clamp(vabs_t-vxt[:,:18],-1,1);ma=float(torch.mean(torch.abs(pred-target_delta)))
        row=dict(epoch=ep,train_loss=total/len(tx),val_delta_mae=ma);hist.append(row)
        if ma<best:best=ma;state={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
        if ep==1 or ep%10==0:print(json.dumps(row))
    m.load_state_dict(state);out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);torch.save(dict(model=m.state_dict(),hidden=a.hidden,mean=mean,std=std,metrics=dict(best_val_delta_mae=best,history=hist,train_steps=len(tx),val_steps=len(vx),train_episodes=len(unique)-nval,val_episodes=nval)),out);(out.with_suffix('.metrics.json')).write_text(json.dumps(dict(best_val_delta_mae=best,history=hist,train_steps=len(tx),val_steps=len(vx),train_episodes=len(unique)-nval,val_episodes=nval),indent=2));print('saved',out,best)
if __name__=='__main__':main()
