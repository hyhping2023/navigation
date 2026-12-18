"""Small-scale B1 imitation-learning comparisons. Run from this directory."""
import argparse, hashlib, json, time, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

H=8
K=5
D=18
ARM=list(range(0,14,2))
GRIP=14
SEEDS=(2026,2027,2028)

def sha(path):
    with open(path,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def prepare(p, images=None):
    d=dict(np.load(p))
    m=json.loads(p.with_suffix('.json').read_text())
    o=d['episode_offset']; lens=np.diff(o); y=d['actions']; s=d['features']
    seeds=np.array(m['source_seeds'])
    assert len(seeds)==len(set(seeds))==len(lens) and np.array_equal(lens,d['episode_lengths'])
    assert o[0]==0 and o[-1]==len(y)==len(s) and np.isfinite(s).all() and np.isfinite(y).all()
    e=np.repeat(np.arange(len(lens)),lens)
    assert np.array_equal(e,d['episode_index']) and np.array_equal(d['seeds'],seeds[e])
    recovery=np.array(['/recovery_regrasp_' in t for t in m['source_paths']])
    # Reserve one whole behavior family for a shift diagnostic, including its injected errors.
    ids=np.random.default_rng(1612).permutation(np.where(~recovery)[0])
    n=round(.1*len(ids))
    groups={'train':ids[2*n:], 'valid':ids[n:2*n], 'test':ids[:n], 'regrasp':np.where(recovery)[0]}
    train=np.isin(e,groups['train'])
    t=np.arange(len(e)); starts=o[e]; ends=o[e+1]-1
    assert np.array_equal(y[:,21],(ends==t).astype(float))
    # Joint targets and state are both in joint-limit coordinates. No step, time or expert phase.
    prev=np.zeros((len(e),21),np.float32); prev[1:]=y[:-1,:21]
    prev[o[:-1],:18]=s[o[:-1],:18]; prev[o[:-1],18:]=0
    x=np.c_[s[:,:22],prev].astype(np.float32)
    mu=x[train].mean(0); sig=x[train].std(0).clip(.013)
    a=y[train & (t<ends),:18]; am=a.mean(0); std=a.std(0).clip(.04)
    hist=np.maximum(t[:,None]+np.arange(1-H,1),starts[:,None])
    future=t[:,None]+np.arange(K); valid=future<ends[:,None]
    assert np.all(e[hist]==e[:,None])
    assert np.all(e[np.minimum(future,ends[:,None])]==e[:,None])
    assert valid.sum()==sum(min(i,K) for b in lens for i in range(b))
    info=dict(hist=H,horizon=K,xmu=mu.tolist(),xstd=sig.tolist(),amu=am.tolist(),astd=std.tolist())
    sets={k:np.where(np.isin(e,v))[0] for k,v in groups.items()}
    rep=dict(source_sha256=sha(p),split_seed=1612,episodes={k:len(v) for k,v in groups.items()},
             frames={k:len(v) for k,v in sets.items()},seeds={k:seeds[v].tolist() for k,v in groups.items()},
             masked_labels=int((~valid).sum()),terminal_rows=int(y[:,-1].sum()))
    if images is not None: assert images.shape==(len(e),48,64,3) and images.dtype==np.uint8
    arrays=(np.clip((x-mu)/sig,-12,12),hist,np.minimum(future,ends[:,None]),valid,y[:,:18],y[:,21],e)
    return [torch.from_numpy(v) for v in arrays],sets,info,rep

class Net(nn.Module):
    """All arms use the same observed history and action supervision mask."""
    def __init__(self,kind,width=64):
        super().__init__()
        self.kind=kind; self.vis=kind.startswith('rgb'); self.flow='flow' in kind
        self.mlp='mlp' in kind
        if self.vis:
            self.vision=nn.Sequential(nn.Conv2d(3,16,5,3,1),nn.SiLU(),nn.Conv2d(16,24,3,2,1),nn.SiLU(),
                                      nn.Conv2d(24,32,3,2,1),nn.SiLU(),nn.AdaptiveAvgPool2d((2,3)),
                                      nn.Flatten(),nn.Linear(192,width),nn.LayerNorm(width))
        if self.mlp:
            self.body=nn.Sequential(nn.Linear(H*43+(width if self.vis else 0),192),nn.LayerNorm(192),nn.SiLU(),
                                     nn.Linear(192,192),nn.LayerNorm(192),nn.SiLU(),nn.Linear(192,128),nn.SiLU())
            self.readout=nn.Linear(128,K*D); self.stop=nn.Linear(128,1)
        else:
            self.inp=nn.Linear(43,width)
            self.pos=nn.Parameter(torch.randn(1,H+K+int(self.vis),width)*.08)
            self.q=nn.Parameter(torch.randn(1,K,width)*.12)
            # Joint attention, all observation tokens precede the queried action chunk.
            self.layers=nn.ModuleList([nn.TransformerEncoderLayer(width,4,2*width,dropout=0.,activation='gelu',
                                            batch_first=True,norm_first=True) for _ in range(2)])
            self.readout=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,D))
            self.stop=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,1))
            if self.flow:self.noisy=nn.Linear(D+3,width)
    def forward(self,x,im=None,z=None,t=None):
        if self.vis: visual=self.vision(im.permute(0,3,1,2).float()/127.5-1)
        if self.mlp:
            f=x.flatten(1)
            if self.vis:f=torch.cat([f,visual],1)
            f=self.body(f)
            return self.readout(f).view(-1,K,D),self.stop(f).flatten()
        h=self.inp(x)
        if self.vis:h=torch.cat((h,visual[:,None]),1)
        a=self.q.expand(len(x),-1,-1)
        if self.flow:
            tf=torch.cat([t,(t*torch.pi).sin(),(t*torch.pi).cos()],-1)
            a=a+self.noisy(torch.cat([z,tf.expand(-1,K,-1)],-1))
        u=torch.cat([h,a],1)+self.pos
        for layer in self.layers:u=layer(u)
        return self.readout(u[:,-K:]),self.stop(u[:,H-1]).flatten()

def draw(net,x,im,generator,steps=8):
    if not net.flow:return net(x,im)
    z=torch.randn(len(x),K,D,generator=generator)
    for i in range(steps):
        v,stop=net(x,im,z,torch.full((len(x),1,1),i/steps))
        z=z+v/steps
        if i==0:first=stop
    return z,first

class Experiment:
    def __init__(self,args):
        self.args=args
        self.images=None
        if args.kind.startswith('rgb'):
            assert json.loads(Path('rgb_audit.json').read_text())['verified_frames']==122559
            self.images=np.load('images.npy',mmap_mode='r')
        (self.data,self.groups,self.info,self.split)=prepare(args.data,self.images)
        x,h,f,m,y,stop,e=self.data
        self.norm=(y-torch.tensor(self.info['amu']))/torch.tensor(self.info['astd'])
        self.info.update(kind=args.kind,seed=args.seed)
    def batch(self,idx):
        x,h,f,m,y,stop,e=self.data
        images=torch.from_numpy(self.images[np.array(idx)]) if self.images is not None else None
        return x[h[idx]],images,self.norm[f[idx]],m[idx],stop[idx]
    @torch.inference_mode()
    def validate(self,net,group,thin=1):
        net.eval()
        x,h,f,m,y,stop,e=self.data
        ind=self.groups[group]
        idx=torch.from_numpy(ind[(np.arange(len(ind))%thin==0)|(stop[ind].numpy()==1)])
        g=torch.Generator().manual_seed(9191)
        pred=[]; done=[]
        for batch in idx.split(256):
            xb,im,_,_,_=self.batch(batch)
            q,ds=draw(net,xb,im,g)
            pred.append(q);done.append(ds)
        preds=torch.cat(pred)*torch.tensor(self.info['astd'])+torch.tensor(self.info['amu'])
        err=(preds.clamp(-1,1)-y[f[idx]]).abs()
        mask=m[idx]; ee=e[idx]; labels=stop[idx].bool(); positive=torch.cat(done).sigmoid()>=.5
        arm=err[:,:,ARM].mean(-1); gr=err[:,:,GRIP]*22.
        stats=[]
        for i in ee.unique():
            sel=ee==i; ok=mask&sel[:,None]
            stats.append([i.item(),arm[ok].mean().item(),gr[ok].mean().item(),arm[:,0][ok[:,0]].mean().item(),
                          (sel&positive&labels).sum().item(),(sel&positive&~labels).sum().item()])
        a=np.asarray(stats)
        result=dict(n=len(a),left_mae=a[:,1].mean(),grip_mm=a[:,2].mean(),left_h1=a[:,3].mean(),
                    stop_tp=int(a[:,4].sum()),stop_fp=int(a[:,5].sum()),stop_pos=int(labels.sum()))
        return result,a
    def train(self):
        opt=self.args
        out=opt.out/(opt.kind+'_'+str(opt.seed))
        out.mkdir(parents=True,exist_ok=False)
        (out/'split.json').write_text(json.dumps(self.split))
        torch.manual_seed(opt.seed)
        t0=time.monotonic(); model=Net(opt.kind)
        optim=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=1e-4)
        schedule=torch.optim.lr_scheduler.OneCycleLR(optim,max_lr=.0015,total_steps=opt.steps,pct_start=.06)
        train=torch.tensor(self.groups['train'])
        stream=torch.Generator().manual_seed(opt.seed)
        best=1e6; history=[]; t1=t0
        for i in range(1,opt.steps+1):
            model.train()
            ids=train[torch.randint(len(train),(opt.bs,),generator=stream)]
            xb,im,y,valid,term=self.batch(ids)
            if model.flow:
                z=torch.randn_like(y); t=torch.rand(len(y),1,1)
                # No terminal/post-terminal label can enter the flow field.
                target=torch.where(valid[:,:,None],y,torch.zeros_like(y))
                pred,ds=model(xb,im,z.lerp(target,t),t)
                error=(pred-(target-z)).square()
            else:
                pred,ds=model(xb,im)
                error=F.smooth_l1_loss(pred,y,reduction='none',beta=.1)
            loss=(error.mean(-1)*valid).sum()/valid.sum().clamp_min(1)
            loss+=.08*F.binary_cross_entropy_with_logits(ds,term,pos_weight=torch.tensor(20.))
            optim.zero_grad(set_to_none=True);loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.);optim.step();schedule.step()
            if i%500==0 or i==opt.steps or i==100:
                val,_=self.validate(model,'valid',thin=5)
                score=val['left_mae']
                history.append(dict(step=i,loss=float(loss.detach()),**val))
                print(opt.kind,i,round(time.monotonic()-t0,2),history[-1],flush=True)
                if score<best:
                    best=score
                    torch.save(dict(weights=model.state_dict(),info=self.info,best_step=i),out/'best.pt')
        ck=torch.load(out/'best.pt',map_location='cpu',weights_only=True)
        model.load_state_dict(ck['weights'])
        result=dict(kind=opt.kind,train_seed=opt.seed,n_params=sum(p.numel() for p in model.parameters()),
                torch=str(torch.__version__),best_step=ck['best_step'],steps=opt.steps,batch=opt.bs,
                sha=sha(out/'best.pt'),training_code=sha(Path(__file__)),valid_history=history)
        for group in ['valid','test','regrasp']:
            report,rows=self.validate(model,group)
            result[group]=report
            np.savetxt(out/(group+'.csv'),rows,fmt=['%d','%.8f','%.8f','%.8f','%d','%d'],delimiter=',',
                     header='episode,left_mae,grip_mm,left_h1,stop_tp,stop_fp',comments='')
        result['seconds']=time.monotonic()-t0
        (out/'metrics.json').write_text(json.dumps(result,indent=2))
        print('RESULT',out,result['test'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=Path('../data/b1_normal_recovery.npz'))
    p.add_argument('--kind',choices=['mlp','transformer','flow','rgb-transformer','rgb-mlp','rgb-flow'],required=True)
    p.add_argument('--out',type=Path,default=Path('models'))
    p.add_argument('--bs',type=int,default=96);p.add_argument('--steps',type=int,default=3000)
    p.add_argument('--seed',type=int,default=2026);p.add_argument('--threads',type=int,default=4)
    args=p.parse_args()
    torch.set_num_threads(args.threads);torch.set_num_interop_threads(1)
    Experiment(args).train()
