#!/usr/bin/env python3
"""Chunked arm behavior cloning for B1 (state history -> 5 future joint targets)."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np, torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from training.b1_common import frame_features
HISTORY=8
CHUNK=5

def windows(features,offsets,lengths):
    xs=[]; ys=[]
    for off,n in zip(offsets[:-1],lengths):
        ep=features[off:off+n]
        for t in range(n):
            start=max(0,t-HISTORY+1); w=ep[start:t+1]
            if len(w)<HISTORY: w=np.concatenate([np.repeat(w[:1],HISTORY-len(w),axis=0),w],axis=0)
            xs.append(w.reshape(-1))
            end=min(n,t+CHUNK); chunk=ep_actions=None
    return np.asarray(xs,dtype=np.float32)

class ChunkBC(nn.Module):
    def __init__(self,in_dim,hidden=512):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(in_dim,hidden),nn.LayerNorm(hidden),nn.SiLU(),nn.Linear(hidden,hidden),nn.LayerNorm(hidden),nn.SiLU(),nn.Linear(hidden,hidden//2),nn.SiLU(),nn.Linear(hidden//2,18*CHUNK+1))
    def forward(self,x):
        y=self.net(x); return y[:,:18*CHUNK],y[:,18*CHUNK]

def main():
    p=argparse.ArgumentParser(); p.add_argument('--dataset',required=True); p.add_argument('--output',required=True); p.add_argument('--epochs',type=int,default=120); p.add_argument('--batch-size',type=int,default=256); p.add_argument('--hidden',type=int,default=512); p.add_argument('--lr',type=float,default=1e-3); p.add_argument('--val-fraction',type=float,default=.2); p.add_argument('--split-seed',type=int,default=7); p.add_argument('--cpu',action='store_true'); a=p.parse_args()
    ds=np.load(a.dataset); feats=ds['features']; acts=ds['actions']; offsets=ds['episode_offset']; lengths=ds['episode_lengths']; epi=ds['episode_index']
    xs=[]; ys=[]; es=[]
    for off,n in zip(offsets[:-1],lengths):
        ep=feats[off:off+n]; ea=acts[off:off+n]
        for t in range(n):
            start=max(0,t-HISTORY+1); w=ep[start:t+1]
            if len(w)<HISTORY: w=np.concatenate([np.repeat(w[:1],HISTORY-len(w),axis=0),w],axis=0)
            xs.append(w.reshape(-1)); es.append(epi[off+t])
            inds=[min(t+k,n-1) for k in range(CHUNK)]
            ys.append(ea[inds,:18].reshape(-1))
    x=np.asarray(xs,np.float32); y=np.asarray(ys,np.float32); es=np.asarray(es,np.int64)
    mean=x.mean(0); std=np.maximum(x.std(0),0.05); xn=((x-mean)/std).astype(np.float32)
    unique=np.unique(es); rng=np.random.default_rng(a.split_seed); rng.shuffle(unique); n_val=max(1,int(len(unique)*a.val_fraction)); val=set(unique[:n_val].tolist()); mask=np.array([i in val for i in es])
    tx,ty=xn[~mask],y[~mask]; vx,vy=xn[mask],y[mask]
    device=torch.device('cuda' if torch.cuda.is_available() and not a.cpu else 'cpu')
    model=ChunkBC(tx.shape[1],a.hidden).to(device); opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-4)
    loader=DataLoader(TensorDataset(torch.from_numpy(tx),torch.from_numpy(ty)),batch_size=a.batch_size,shuffle=True)
    vxt=torch.from_numpy(vx).to(device); vyt=torch.from_numpy(vy).to(device); best=1e9; state=None; hist=[]
    for epoch in range(1,a.epochs+1):
        model.train(); total=0
        for xb,yb in loader:
            xb,yb=xb.to(device),yb.to(device); pred,done=model(xb)
            loss=torch.mean(torch.abs(pred-yb))+0.5*torch.mean((pred-yb)**2)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); total+=float(loss)*len(xb)
        model.eval()
        with torch.no_grad():
            pred,done=model(vxt); ma=float(torch.mean(torch.abs(pred-vyt)))
        row=dict(epoch=epoch,train_loss=total/len(tx),val_action_mae=ma); hist.append(row)
        if ma<best: best=ma; state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if epoch==1 or epoch%10==0: print(json.dumps(row))
    model.load_state_dict(state); out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(model=model.state_dict(),in_dim=tx.shape[1],hidden=a.hidden,mean=mean,std=std,history=HISTORY,chunk=CHUNK,metrics=dict(best_val_action_mae=best,history=hist,train_steps=len(tx),val_steps=len(vx),train_episodes=len(unique)-n_val,val_episodes=n_val)),out)
    (out.with_suffix('.metrics.json')).write_text(json.dumps(dict(best_val_action_mae=best,history=hist,train_steps=len(tx),val_steps=len(vx),train_episodes=len(unique)-n_val,val_episodes=n_val),indent=2))
    print('saved',out,'best',best)
if __name__=='__main__': main()
