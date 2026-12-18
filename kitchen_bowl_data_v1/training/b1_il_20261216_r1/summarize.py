"""Rebuild tabular results from per-episode records using only NumPy. No weights needed."""
import csv, json, hashlib
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
seeds=(2026,2027,2028)
stats=['left_mae','grip_mm','left_h1']
conditions=['mlp','transformer','rgb-transformer','flow','no_prev','relative-flow']
probes=['hold','shuffle','same_step','first']
def paths(name,group):
    if name=='relative-flow':return [P/'relative'/f'flow_{i}'/(group+'.csv') for i in seeds]
    if name=='hold':return [P/'probes'/f'hold_{group}.csv']
    if name in probes:return [P/'probes'/f'{name}_{i}_{group}.csv' for i in seeds]
    return [(P/'no_prev'/f'transformer_{i}' if name=='no_prev' else P/'models'/f'{name}_{i}')/(group+'.csv') for i in seeds]

def tab(name,rows):
    with open(P/name,'w',newline='') as f:
        writer=csv.DictWriter(f,list(rows[0].keys()));writer.writeheader();writer.writerows(rows)

def main():
    sums=[]; effects=[]; splits=set(); detail=[]
    methods=[('rgb-transformer','transformer'),('rgb-transformer','mlp'),('flow','transformer'),
             ('relative-flow','flow'),('no_prev','transformer'),('shuffle','rgb-transformer'),('same_step','rgb-transformer'),
             ('first','rgb-transformer'),('mlp','hold')]
    for group,n in [('test',51),('regrasp',31)]:
        data={}; ids=None
        for name in conditions+probes:
            arr=[]
            for path in paths(name,group):
                a=np.loadtxt(path,skiprows=1,delimiter=',')
                if ids is None: ids=a[:,0]
                assert a.shape==(n,6) and np.array_equal(ids,a[:,0]) and np.isfinite(a).all()
                v=a[:,1:4];arr.append(v)
                if name in conditions:
                    metrics=json.loads((path.parent/'metrics.json').read_text())
                    if name=='relative-flow':assert hashlib.sha256((P/'relative.py').read_bytes()).hexdigest()==metrics['relative_code']
                    split=(path.parent/'split.json').read_bytes()
                    splits.add(hashlib.sha256(split).hexdigest())
                    assert metrics['steps']==3000 and metrics['batch']==96 and metrics['train_seed']==seeds[len(arr)-1]
                    assert all(abs(metrics[group][s]-u)<2e-7 for s,u in zip(stats,v.mean(0)))
                    pt=path.parent/'best.pt'
                    if pt.exists():assert hashlib.sha256(pt.read_bytes()).hexdigest()==metrics['sha']
                    assert hashlib.sha256((P/'learn.py').read_bytes()).hexdigest()==metrics['training_code']
                    detail.append(dict(split=group,model=name,seed=metrics['train_seed'],params=metrics['n_params'],
                        best_step=metrics['best_step'],**metrics[group]))
            data[name]=np.array(arr)
            row=dict(split=group,method=name,n_episodes=n,n_seeds=len(arr))
            for j,s in enumerate(stats):
                means=data[name][:,:,j].mean(1)
                row[s]=float(means.mean());row[s+'_sd']=float(means.std(ddof=1)) if len(means)>1 else ''
            print(group,name,*(round(row[k],6) for k in stats))
            sums.append(row)
        ii=np.random.default_rng(401).integers(0,n,(5000,n))
        for a,b in methods:
            for j,k in enumerate(stats):
                x=data[a][:,:,j].mean(0);y=data[b][:,:,j].mean(0)
                dlo,dhi=np.quantile((x-y)[ii].mean(1),[.025,.975])
                plo,phi=np.quantile((x[ii].mean(1)/y[ii].mean(1)-1)*100,[.025,.975])
                effects.append(dict(split=group,method=a,reference=b,measure=k,delta=(x-y).mean(),
                    delta_lo=dlo,delta_hi=dhi,change_percent=100*(x.mean()/y.mean()-1),pct_lo=plo,pct_hi=phi,
                    episodes_better=int((x<y).sum()),n_episodes=n))
    assert len(splits)==1
    tab('comparison.csv',sums);tab('paired.csv',effects);tab('seeds.csv',detail)
if __name__=='__main__':main()
