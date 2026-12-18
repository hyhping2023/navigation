#!/usr/bin/env python3
"""Time/state conditioned joint-delta BC for B1 (hybrid base at deployment)."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np, torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
# features: normalized current joints(18), x,y,sin,cos,t,step = 24
def feat(obs):
    j=np.asarray(obs['joints'],np.float32);lim=np.asarray(obs['joint_limits'],np.float32);lo,hi=lim[:,0],lim[:,1];jn=2*(j-lo)/np.maximum(hi-lo,1e-6)-1
    x,y,yaw=(float(v) for v in obs['base_pose']);return np.concatenate([jn,np.array([x,y,np.sin(yaw),np.cos(yaw),float(obs.get('t',0))/120,float(obs.get('step',0))/600],np.float32)]).astype(np.float32)
def target(obs,act):
    j=np.asarray(obs['joints'],np.float32);q=np.asarray(act['joints'],np.float32);lim=np.asarray(obs['joint_limits'],np.float32);span=(lim[:,1]-lim[:,0])/2
    return np.concatenate([np.clip((q-j)/np.maximum(span,1e-6),-1,1),[1.0 if act.get('done') else 0.0]]).astype(np.float32)
class DeltaBC(nn.Module):
    def __init__(self,hidden=256):
        super().__init__();self.net=nn.Sequential(nn.Linear(24,hidden),nn.LayerNorm(hidden),nn.SiLU(),nn.Linear(hidden,hidden),nn.LayerNorm(hidden),nn.SiLU(),nn.Linear(hidden,hidden//2),nn.SiLU(),nn.Linear(hidden//2,19))
    def forward(self,x):
        y=self.net(x);return y[:,:18],y[:,18]
def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--output',required=True);p.add_argument('--epochs',type=int,default=140);p.add_argument('--batch-size',type=int,default=256);p.add_argument('--hidden',type=int,default=256);p.add_argument('--lr',type=float,default=3e-4);p.add_argument('--val-fraction',type=float,default=.2);p.add_argument('--split-seed',type=int,default=7);p.add_argument('--cpu',action='store_true');a=p.parse_args()
    ds=np.load(a.dataset);F=ds['features'];A=ds['actions'];offs=ds['episode_offset'];lens=ds['episode_lengths'];epi=ds['episode_index'];xs=[];ys=[];es=[]
    for off,n in zip(offs[:-1],lens):
        for t in range(n):
            # reconstruct raw obs features: stored F has raw normalized joints + x,y,sin,cos,t,step
            f=F[off+t];cur_j=f[:18];x,y,si,co,tn,sn=f[18:24]
            lim=None; qtarget=A[off+t,:18]
            # action stores normalized absolute joints; convert to delta using current normalized joints and span ratio is unavailable here
            # use normalized delta = (target_norm - current_norm)/2 * 2 = target_norm-current_norm
            delta=np.clip(qtarget-cur_j,-1,1)
            xs.append(np.concatenate([cur_j,[x,y,si,co,tn,sn]]).astype(np.float32));ys.append(np.concatenate([delta,[A[off+t,21]]]).astype(np.float32));es.append(epi[off+t])
    x=np.asarray(xs,np.float32);y=np.asarray(ys,np.float32);es=np.asarray(es,np.int64);mean=x.mean(0);std=np.maximum(x.std(0),0.05);xn=((x-mean)/std).astype(np.float32)
    uq=np.unique(es);rng=np.random.default_rng(a.split_seed);rng.shuffle(uq);nval=max(1,int(len(uq)*a.val_fraction));val=set(uq[:nval].tolist());mask=np.array([i in val for i in es]);tx,ty=xn[~mask],y[~mask];vx,vy=xn[mask],y[mask]
    dev=torch.device('cuda' if torch.cuda.is_available() and not a.cpu else 'cpu');m=DeltaBC(a.hidden).to(dev);opt=torch.optim.AdamW(m.parameters(),lr=a.lr,weight_decay=1e-4);loader=DataLoader(TensorDataset(torch.from_numpy(tx),torch.from_numpy(ty)),batch_size=a.batch_size,shuffle=True);vxt=torch.from_numpy(vx).to(dev);vyt=torch.from_numpy(vy).to(dev);best=1e9;state=None;hist=[]
    for ep in range(1,a.epochs+1):
        m.train();total=0.0
        for xb,yb in loader:
            xb,yb=xb.to(dev),yb.to(dev);pred,done=m(xb);loss=torch.mean(torch.abs(pred-yb[:,:18]))+0.2*torch.mean((pred-yb[:,:18])**2)+0.05*torch.nn.functional.binary_cross_entropy_with_logits(done,yb[:,18]);opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);opt.step();total+=float(loss.detach())*len(xb)
        m.eval()
        with torch.no_grad():pred,done=m(vxt);ma=float(torch.mean(torch.abs(pred-vyt[:,:18])))
        row=dict(epoch=ep,train_loss=total/len(tx),val_delta_mae=ma);hist.append(row)
        if ma<best:best=ma;state={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
        if ep==1 or ep%10==0:print(json.dumps(row))
    m.load_state_dict(state);out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);torch.save(dict(model=m.state_dict(),hidden=a.hidden,mean=mean,std=std,metrics=dict(best_val_delta_mae=best,history=hist,train_steps=len(tx),val_steps=len(vx),train_episodes=len(uq)-nval,val_episodes=nval)),out);(out.with_suffix('.metrics.json')).write_text(json.dumps(dict(best_val_delta_mae=best,history=hist,train_steps=len(tx),val_steps=len(vx),train_episodes=len(uq)-nval,val_episodes=nval),indent=2));print('saved',out,best)
if __name__=='__main__':main()
