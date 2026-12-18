"""Evaluate archived, unused demonstrations. No changes to training or model selection."""
from pathlib import Path
import argparse, csv, hashlib, json
import numpy as np
import torch
from learn import H,K,ARM,GRIP,Net,SEEDS,draw
from cache_rgb import decode
@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('names',nargs='+')
    runs=p.parse_args().names
    torch.set_num_threads(3)
    used={s for v in json.load(open('models/mlp_2026/split.json'))['seeds'].values() for s in v}
    rows=[]
    for run in runs:
        pack=dict(np.load(run+'.success.npz',allow_pickle=False))
        meta=json.load(open(run+'.audit.json'))
        src=Path('../../runs')/run
        assert len(pack['episode_seed'])==sum(r['qualified'] for r in meta['episodes'])
        for k,seed in enumerate(pack['episode_seed']):
            assert int(seed) not in used
            used.add(int(seed))
            sl=slice(*pack['episode_offset'][k:k+2])
            s=pack['features'][sl,:22]; y=pack['actions'][sl,:21];n=len(y)
            prev=np.vstack((np.r_[s[0,:18],np.zeros(3,np.float32)],y[:-1]))
            x=np.c_[s,prev]
            idx=np.arange(n)[:,None]
            hist=np.maximum(0,idx+np.arange(1-H,1))
            f=idx+np.arange(K);m=f<n-1
            assert np.array_equal(m[:,0],pack['action_valid'][sl])
            target=y[np.minimum(f,n-1),:18]
            frames=[]
            for path,dig in zip(pack['rgb_relpath'][sl],pack['rgb_sha256'][sl]):
                b=(src/path).read_bytes()
                assert hashlib.sha256(b).hexdigest()==dig
                frames.append(decode(b))
            rgb=torch.from_numpy(np.stack(frames))
            for kind in ('mlp','transformer','rgb-transformer','flow','relative-flow'):
                for i in SEEDS:
                    path=Path(f'relative/flow_{i}' if kind=='relative-flow' else f'models/{kind}_{i}')/'best.pt'
                    ck=torch.load(path,map_location='cpu',weights_only=True);info=ck['info']
                    model=Net(info['kind']);model.load_state_dict(ck['weights']);model.eval()
                    u=torch.from_numpy(((x-info['xmu'])/info['xstd']).clip(-12,12).astype(np.float32)[hist])
                    z,stop=draw(model,u,rgb,torch.Generator().manual_seed(9191+int(seed)))
                    if info.get('relative'):
                        pred=prev[:,None,:18]+z.numpy()*info['dsd']+info['dmu']
                    else:
                        pred=z.numpy()*info['astd']+info['amu']
                    err=np.abs(pred.clip(-1,1)-target)
                    rows.append(dict(run=run,demo=int(seed),frames=n,method=kind,train_seed=i,
                            left_mae=err[:,:,ARM][m].mean(),left_h1=err[:-1,0,ARM].mean(),
                            grip_mm=err[:,:,GRIP][m].mean()*22.,stop_tp=int(stop[-1]>=0),
                            stop_fp=int((stop[:-1]>=0).sum())))
            print(run,int(seed),n,flush=True)
    with open('external.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
