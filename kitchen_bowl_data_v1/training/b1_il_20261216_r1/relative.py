"""Controlled change to learn.py: encode each action relative to the previous command.
All five targets share an anchor in physical joint-limit coordinates, not a z-score.
Run from the B1 experiment directory. The evaluation is exploratory, on known splits.
"""
from types import SimpleNamespace
from pathlib import Path
import argparse, json, time
import numpy as np
import torch
from torch.nn import functional as F
from learn import Experiment, Net, ARM, GRIP, SEEDS, K, draw, sha

class Relative(Experiment):
    def __init__(self):
        src=Path('../data/b1_normal_recovery.npz')
        super().__init__(SimpleNamespace(data=src,kind='flow',seed=0))
        x,h,f,m,y,stop,e=self.data
        # Undoing a clipped z-score would lose information. Read raw episode starts instead.
        init=torch.from_numpy(np.load(src)['features'][:,:18])
        first=h[:,-2]==h[:,-1]
        self.anchor=y.roll(1,0)
        self.anchor[first]=init[first]
        dv=y[f]-self.anchor[:,None,:]
        tt=torch.tensor(self.groups['train'])
        mu=[];sd=[]
        for i in range(K):
            v=dv[tt[m[tt,i]],i]
            mu.append(v.mean(0));sd.append(v.std(0,unbiased=False).clamp_min(.004))
        self.mu=torch.stack(mu);self.sd=torch.stack(sd)
        self.dy=(dv-self.mu)/self.sd
        diff=(self.dy*self.sd+self.mu+self.anchor[:,None,:]-y[f]).abs()[m]
        assert diff.max()<1e-6
        self.info.update(relative=True,dmu=self.mu.tolist(),dsd=self.sd.tolist(),roundtrip=float(diff.max()))
    @torch.inference_mode()
    def measure(self,net,group,thin=1):
        net.eval()
        x,h,f,m,y,stop,e=self.data
        ii=self.groups[group]
        ids=torch.tensor(ii[(np.arange(len(ii))%thin==0)|(stop[ii].numpy()==1)])
        rng=torch.Generator().manual_seed(9191)
        blocks=[];logits=[]
        for idx in ids.split(256):
            q,s=draw(net,x[h[idx]],None,rng)
            blocks.append(q*self.sd+self.mu+self.anchor[idx,None,:]);logits.append(s)
        err=(torch.cat(blocks).clamp(-1,1)-y[f[ids]]).abs()
        arm=err[:,:,ARM].mean(-1); grip=err[:,:,GRIP]*22.
        pos=torch.cat(logits).sigmoid()>=.5; labels=stop[ids].bool()
        rows=[]
        for episode in e[ids].unique():
            select=e[ids]==episode;ok=m[ids]&select[:,None]
            rows.append([episode.item(),arm[ok].mean().item(),grip[ok].mean().item(),arm[:,0][ok[:,0]].mean().item(),
                         (select&pos&labels).sum().item(),(select&pos&~labels).sum().item()])
        a=np.array(rows)
        return dict(n=len(rows),left_mae=a[:,1].mean(),grip_mm=a[:,2].mean(),left_h1=a[:,3].mean(),
                    stop_tp=int(a[:,4].sum()),stop_fp=int(a[:,5].sum()),stop_pos=int(labels.sum())),a
    def run(self,seed):
        out=Path(f'relative/flow_{seed}');out.mkdir(exist_ok=False,parents=True)
        (out/'split.json').write_text(json.dumps(self.split))
        self.info['seed']=seed
        torch.manual_seed(seed)
        t0=time.monotonic();net=Net('flow')
        opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=1e-4)
        sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.0015,total_steps=3000,pct_start=.06)
        x,h,f,m,y,stop,e=self.data
        stream=torch.Generator().manual_seed(seed)
        tt=torch.tensor(self.groups['train'])
        best=float('inf'); history=[]
        for i in range(1,3001):
            net.train()
            ii=tt[torch.randint(len(tt),(96,),generator=stream)]
            valid=m[ii];target=torch.where(valid[:,:,None],self.dy[ii],torch.zeros_like(self.dy[ii]))
            z=torch.randn_like(target); t=torch.rand(len(ii),1,1)
            v,ds=net(x[h[ii]],None,z.lerp(target,t),t)
            loss=((v-(target-z)).square().mean(-1)*valid).sum()/valid.sum().clamp_min(1)
            loss+=.08*F.binary_cross_entropy_with_logits(ds,stop[ii],pos_weight=torch.tensor(20.))
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();sched.step()
            if i==100 or i%500==0:
                val,_=self.measure(net,'valid',thin=5)
                history.append(dict(step=i,loss=loss.item(),**val))
                print(seed,i,round(time.monotonic()-t0,1),val['left_mae'],flush=True)
                if val['left_mae']<best:
                    best=val['left_mae']
                    torch.save(dict(weights=net.state_dict(),info=self.info,best_step=i),out/'best.pt')
        ck=torch.load(out/'best.pt',map_location='cpu',weights_only=True)
        net.load_state_dict(ck['weights'])
        report=dict(kind='relative-flow',train_seed=seed,n_params=sum(p.numel() for p in net.parameters()),
                    torch=str(torch.__version__),best_step=ck['best_step'],steps=3000,batch=96,
                    sha=sha(out/'best.pt'),training_code=sha(Path('learn.py')),relative_code=sha(Path(__file__)),
                    valid_history=history,roundtrip=self.info['roundtrip'])
        for group in ['valid','test','regrasp']:
            report[group],a=self.measure(net,group)
            np.savetxt(out/(group+'.csv'),a,fmt=['%d','%.8f','%.8f','%.8f','%d','%d'],delimiter=',',
                       header='episode,left_mae,grip_mm,left_h1,stop_tp,stop_fp',comments='')
        report['seconds']=time.monotonic()-t0
        (out/'metrics.json').write_text(json.dumps(report,indent=2))
        print('RESULT',seed,report['test'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    args=p.parse_args()
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    exp=Relative()
    for s in args.seeds:exp.run(s)
