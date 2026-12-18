#!/usr/bin/env python3
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from training.b1_common import HISTORY, FEATURE_DIM, action_target, frame_features

def read_json(path):
    with open(path, "r", encoding="utf-8") as f: return json.load(f)

def episode_rows(episode_dir: Path):
    actions_path = episode_dir / "actions.jsonl"; result_path = episode_dir / "result.json"; manifest_path = episode_dir / "manifest.json"
    if not actions_path.is_file() or not result_path.is_file(): return None
    result = read_json(result_path); final = result.get("final", {})
    manifest = read_json(manifest_path) if manifest_path.is_file() else {}
    seed = int(manifest.get("seed", -1)); rows = []
    with actions_path.open("r", encoding="utf-8") as f:
        for line in f:
            line=line.strip()
            if not line: continue
            row=json.loads(line); obs,action=row["observation"],row["action"]
            rows.append((frame_features(obs), action_target(obs,action)))
    if not rows: return None
    return dict(seed=seed, success=bool(final.get("success")), final=final,
                features=np.stack([r[0] for r in rows]), actions=np.stack([r[1] for r in rows]))

def discover_episodes(paths):
    seen=set()
    for raw in paths:
        root=Path(raw)
        candidates=[root.parent] if root.is_file() and root.name=="actions.jsonl" else sorted(root.glob("episodes/*/*"))
        for ep in candidates:
            if ep in seen or not ep.is_dir(): continue
            seen.add(ep); data=episode_rows(ep)
            if data is not None:
                data["path"]=str(ep); yield data

def export(args):
    eps=list(discover_episodes(args.run)); good=[e for e in eps if e["success"]]; bad=[e for e in eps if not e["success"]]
    if len(good)<args.min_success: raise SystemExit(f"Only {len(good)} successful episodes; need {args.min_success}")
    if args.require_zero_failures and bad: raise SystemExit(f"Found {len(bad)} failed episodes; refusing export")
    lengths=np.asarray([len(e["features"]) for e in good],dtype=np.int64); offset=np.concatenate([[0],np.cumsum(lengths)])
    features=np.concatenate([e["features"] for e in good],axis=0); actions=np.concatenate([e["actions"] for e in good],axis=0)
    seeds=np.concatenate([np.full(len(e["features"]),e["seed"],dtype=np.int64) for e in good])
    episode_ids=np.concatenate([np.full(len(e["features"]),i,dtype=np.int64) for i,e in enumerate(good)])
    out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out,features=features,actions=actions,seeds=seeds,episode_index=episode_ids,episode_lengths=lengths,episode_offset=offset)
    meta=dict(successful=len(good),failed=len(bad),steps=int(len(features)),feature_dim=int(features.shape[1]),action_dim=int(actions.shape[1]),source_paths=[e["path"] for e in good],source_seeds=[e["seed"] for e in good])
    out.with_suffix(".json").write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(meta,ensure_ascii=False))

def windows(features,offsets,lengths):
    xs=[]
    for off,n in zip(offsets[:-1],lengths):
        ep=features[off:off+n]
        for t in range(n):
            start=max(0,t-HISTORY+1); w=ep[start:t+1]
            if len(w)<HISTORY: w=np.concatenate([np.repeat(w[:1],HISTORY-len(w),axis=0),w],axis=0)
            xs.append(w.reshape(-1))
    return np.asarray(xs,dtype=np.float32)

class BCPolicy(nn.Module):
    def __init__(self,in_dim,hidden=256):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(in_dim,hidden),nn.LayerNorm(hidden),nn.SiLU(),nn.Linear(hidden,hidden),nn.LayerNorm(hidden),nn.SiLU(),nn.Linear(hidden,hidden//2),nn.SiLU(),nn.Linear(hidden//2,22))
    def forward(self,x):
        y=self.net(x); return y[:,:21],y[:,21]

def train(args):
    ds=np.load(args.dataset); x=windows(ds["features"],ds["episode_offset"],ds["episode_lengths"])
    mean=x.mean(axis=0); std=np.maximum(x.std(axis=0), 0.05); xn=((x-mean)/std).astype(np.float32); y=ds["actions"].astype(np.float32)
    epi=ds["episode_index"]; unique=np.unique(epi); rng=np.random.default_rng(args.split_seed); rng.shuffle(unique)
    n_val=max(1,int(len(unique)*args.val_fraction)); val_ids=set(unique[:n_val].tolist()); val_mask=np.array([i in val_ids for i in epi],dtype=bool)
    tx,ty=xn[~val_mask],y[~val_mask]; vx,vy=xn[val_mask],y[val_mask]
    device=torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model=BCPolicy(tx.shape[1],args.hidden).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4)
    loader=DataLoader(TensorDataset(torch.from_numpy(tx),torch.from_numpy(ty)),batch_size=args.batch_size,shuffle=True)
    vxt=torch.from_numpy(vx).to(device); vyt=torch.from_numpy(vy).to(device)
    best=float("inf"); best_state=None; hist=[]
    for epoch in range(1,args.epochs+1):
        model.train(); total=0.0
        for xb,yb in loader:
            xb,yb=xb.to(device),yb.to(device); pred,done=model(xb)
            loss=torch.mean(torch.abs(pred-yb[:,:21]))+0.5*torch.mean((pred-yb[:,:21])**2)+args.done_weight*torch.nn.functional.binary_cross_entropy_with_logits(done,yb[:,21])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); total+=float(loss.item())*len(xb)
        model.eval()
        with torch.no_grad():
            pred,done=model(vxt); va=float(torch.mean(torch.abs(pred-vyt[:,:21])).item()); vd=float(torch.nn.functional.binary_cross_entropy_with_logits(done,vyt[:,21]).item()); vl=va+args.done_weight*vd
        row=dict(epoch=epoch,train_loss=total/max(1,len(tx)),val_action_mae=va,val_done_bce=vd,val_loss=vl); hist.append(row)
        if vl<best: best=vl; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if epoch==1 or epoch%10==0: print(json.dumps(row))
    model.load_state_dict(best_state); out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(model=model.state_dict(),in_dim=int(tx.shape[1]),hidden=args.hidden,mean=mean,std=std,history=HISTORY,feature_dim=FEATURE_DIM,metrics=dict(best_val_loss=best,history=hist,train_steps=int(len(tx)),val_steps=int(len(vx)),train_episodes=int(len(unique)-n_val),val_episodes=n_val)),out)
    (out.with_suffix(".metrics.json")).write_text(json.dumps(dict(best_val_loss=best,history=hist,train_steps=int(len(tx)),val_steps=int(len(vx)),train_episodes=int(len(unique)-n_val),val_episodes=n_val),ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"saved {out} best_val_loss={best:.6f}")

def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest="cmd",required=True)
    e=sub.add_parser("export"); e.add_argument("--run",action="append",required=True); e.add_argument("--output",required=True); e.add_argument("--min-success",type=int,default=1); e.add_argument("--require-zero-failures",action="store_true"); e.set_defaults(func=export)
    t=sub.add_parser("train"); t.add_argument("--dataset",required=True); t.add_argument("--output",required=True); t.add_argument("--epochs",type=int,default=60); t.add_argument("--batch-size",type=int,default=256); t.add_argument("--hidden",type=int,default=256); t.add_argument("--lr",type=float,default=1e-3); t.add_argument("--done-weight",type=float,default=0.25); t.add_argument("--val-fraction",type=float,default=0.2); t.add_argument("--split-seed",type=int,default=7); t.add_argument("--cpu",action="store_true"); t.set_defaults(func=train)
    a=p.parse_args(); a.func(a)
if __name__=="__main__": main()
