"""Paired effect of resampling. Only training uses privileged information."""
import json,csv,hashlib
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parent
def read(path):
    return np.loadtxt(path,delimiter=',',skiprows=1)
def main():
    rows=[]
    for seed in range(2026,2029):
        old=p/'models'/f'transformer_{seed}';new=p/'events'/f'transformer_{seed}'
        s=json.loads((new/'sampling.json').read_text())
        assert s['event_code']==hashlib.sha256((p/'event_train.py').read_bytes()).hexdigest()
        assert s['mask']==hashlib.sha256((p/'event_masks.npz').read_bytes()).hexdigest()
        assert (old/'split.json').read_bytes()==(new/'split.json').read_bytes()
        print(seed,s['count'])
        for split in ['test','regrasp']:
            for starts in ['all','event']:
                subset=starts=='event'
                a=read(p/'events'/f'uniform_{seed}'/(split+'_event.csv') if subset else old/(split+'.csv'))
                b=read(new/(split+('_event' if subset else '')+'.csv'))
                assert np.array_equal(a[:,0],b[:,0])
                if subset: assert np.array_equal(a[:,1],b[:,1])
                for j,name in enumerate(['left_mae','grip_mm']):
                    rows.append(dict(split=split,starts=starts,seed=seed,metric=name,
                       uniform=a[:,1+j+subset].mean(),resampled=b[:,1+j+subset].mean()))
    with open(p/'event_results.csv','w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
    for row in rows[:8]:
        values=[r for r in rows if all(row[k]==r[k] for k in ['split','starts','metric'])]
        a,b=[np.mean([v[k] for v in values]) for k in ['uniform','resampled']]
        print(row['split'],row['starts'],row['metric'],round(a,6),round(b,6),round(100*(b/a-1),2))
if __name__=='__main__':main()
