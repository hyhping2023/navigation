"""Hold-last-command baseline and paired image interventions; run after RGB training."""
from pathlib import Path
from types import SimpleNamespace
import json,sys
import numpy as np
import torch
from learn import Experiment, Net, GRIP, ARM, SEEDS

class Remap:
    def __init__(self,src,perm): self.src,self.perm=src,perm
    def __getitem__(self,idx): return self.src[self.perm[idx]]

def save(out,stats):
    np.savetxt(out,stats,fmt=['%d','%.8f','%.8f','%.8f','%d','%d'],delimiter=',',
               header='episode,left_mae,grip_mm,left_h1,stop_tp,stop_fp',comments='')

def previous(exp,group,raw):
    x,h,f,m,y,stop,e=[a.numpy() for a in exp.data]
    ii=exp.groups[group]
    # Use the actual previous target, not a clipped standardized feature.
    prev=y[np.maximum(0,ii-1)].copy()
    start=h[ii,-2]==ii
    prev[start]=raw[ii[start]]
    err=np.abs(prev[:,None,:]-y[f[ii]])
    arm=err[:,:,ARM].mean(axis=2)
    grip=err[:,:,GRIP]*22.
    stats=[]
    for i in np.unique(e[ii]):
        ok=(e[ii,None]==i)&m[ii]
        stats.append([i,arm[ok].mean(),grip[ok].mean(),arm[:,0][ok[:,0]].mean(),-1,-1])
    return np.array(stats)

def main():
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    root=Path('probes')
    root.mkdir(exist_ok=True)
    exp=Experiment(SimpleNamespace(data=Path('../data/b1_normal_recovery.npz'),kind='rgb-transformer',seed=0))
    imgs=exp.images
    raw=np.load('../data/b1_normal_recovery.npz')['features'][:,:18]
    for group in ['test','regrasp']:
        ii=exp.groups[group]
        id0=np.arange(len(imgs))
        # Shuffle within the held-out pool only. Reuse the permutation for all training seeds.
        perm=id0.copy()
        perm[ii]=np.random.default_rng(704).permutation(ii)
        first=id0.copy()
        episodes=exp.data[-1].numpy()
        starts=np.where(np.r_[True,np.diff(episodes)!=0])[0]
        first[ii]=starts[episodes[ii]]
        matched=id0.copy()
        elapsed=ii-first[ii]
        rng=np.random.default_rng(705)
        for tick in np.unique(elapsed):
            peers=rng.permutation(ii[elapsed==tick])
            matched[peers]=np.roll(peers,1)  # preserve step, replace episode wherever possible
        assert np.array_equal(elapsed,matched[ii]-first[matched[ii]])
        print('same-step replacements',group,int((matched[ii]!=ii).sum()),len(ii))
        save(root/('hold_'+group+'.csv'),previous(exp,group,raw))
        for seed in SEEDS:
            parent=Path(f'models/rgb-transformer_{seed}')
            if not (parent/'metrics.json').exists():
                print('missing',parent,flush=True)
                continue
            ck=torch.load(parent/'best.pt',weights_only=True,map_location='cpu')
            for key in ['xmu','xstd','amu','astd']:assert ck['info'][key]==exp.info[key]
            net=Net('rgb-transformer')
            net.load_state_dict(ck['weights'])
            for name,p in [('original',id0),('shuffle',perm),('first',first),('same_step',matched)]:
                exp.images=Remap(imgs,p)
                report,rows=exp.validate(net,group)
                if name=='original':
                    orig=json.load(open(parent/'metrics.json'))[group]
                    assert abs(orig['left_mae']-report['left_mae'])<1e-6
                else:save(root/f'{name}_{seed}_{group}.csv',rows)
                print(group,seed,name,round(report['left_mae'],6),flush=True)
if __name__=='__main__': main()
