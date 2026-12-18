"""Data ablation. Replace 10% of nonterminal draws with training-set transition starts."""
from types import SimpleNamespace
from pathlib import Path
import json, torch, numpy as np
from learn import Experiment,SEEDS,Net,ARM,GRIP,draw,sha
class EventExperiment(Experiment):
    def __init__(self):
        super().__init__(SimpleNamespace(data=Path('../data/b1_normal_recovery.npz'),kind='transformer',bs=96,steps=3000,seed=0,out=Path('events')))
        a=dict(np.load('event_masks.npz',allow_pickle=False))
        assert a['source_sha256'].item()==self.split['source_sha256']
        self.key=torch.tensor(a['train_transition'])
        self.idx=self.key.nonzero().flatten()
        assert len(self.idx)==2404 and np.isin(self.idx.numpy(),self.groups['train']).all()
        self.flags=torch.tensor(a['action_valid']&(a['open_cmd']|a['close_cmd']|a['goal_on']|a['goal_off']|a['basin_off']|a['basin_on']))
    def batch(self,idx):
        # validate() runs in inference mode. Only the training sampler may see privileged events.
        if torch.is_grad_enabled():
            eligible=~self.data[5][idx].bool()
            mask=(torch.rand(len(idx),generator=self.stream)<.1)&eligible
            ii=idx.clone()
            ii[mask]=self.idx[torch.randint(len(self.idx),(int(mask.sum()),),generator=self.stream)]
            assert torch.equal(self.data[5][idx],self.data[5][ii])
            self.count += np.array([len(idx),int(eligible.sum()),int(self.key[idx].sum()),int(self.key[ii].sum())])
            idx=ii
        return super().batch(idx)
    @torch.inference_mode()
    def event_errors(self,folder,dest=None):
        ck=torch.load(folder/'best.pt',weights_only=True,map_location='cpu')
        model=Net('transformer');model.load_state_dict(ck['weights']);model.eval()
        for group in ('test','regrasp'):
            x,h,f,m,y,stop,e=self.data
            ii=torch.tensor(self.groups[group])
            ii=ii[self.flags[ii]]
            z=model(x[h[ii]])[0]
            pred=(z*torch.tensor(self.info['astd'])+torch.tensor(self.info['amu'])).clamp(-1,1)
            error=(pred-y[f[ii]]).abs()
            stats=[]
            for i in e[ii].unique():
                sel=e[ii]==i;mask=sel[:,None]&m[ii]
                stats.append([int(i),int(sel.sum()),float(error[:,:,ARM].mean(-1)[mask].mean()),float(error[:,:,GRIP][mask].mean()*22)])
            np.savetxt((dest or folder)/(group+'_event.csv'),stats,fmt=['%d','%d','%.8f','%.8f'],delimiter=',',header='episode,n_starts,left_mae,grip_mm',comments='')
    def run(self,seed):
        self.info.update(seed=seed,transition_resampling=.1)
        self.args.seed=seed
        self.stream=torch.Generator().manual_seed(117+seed)
        self.count=np.zeros(4,dtype=np.int64)
        self.train()
        out=self.args.out/('transformer_'+str(seed))
        (out/'sampling.json').write_text(json.dumps(dict(event_code=sha(Path(__file__)),mask=sha(Path('event_masks.npz')),keys=['total','valid','before','after'],count=self.count.tolist())))
        self.event_errors(out)
        # Store comparison metrics alongside the new experiment; leave original run intact.
        ref=Path('models')/out.name
        base=self.args.out/('uniform_'+str(seed));base.mkdir()
        self.event_errors(ref,base)
if __name__=='__main__':
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    exp=EventExperiment()
    for seed in SEEDS:exp.run(seed)
