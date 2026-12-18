"""Verify log replay: offline and online inputs, temporal ensemble and decoded commands.
Uses teacher forcing only for this consistency test; does not simulate contact.
"""
from pathlib import Path
import base64, json, torch, numpy as np
from deploy import ArmPolicy
from learn import Experiment, draw, H, K
from training.b1_common import action_target
from types import SimpleNamespace

def main():
    exp=Experiment(SimpleNamespace(kind='rgb-transformer',seed=2026,data=Path('../data/b1_normal_recovery.npz')))
    meta=json.load(open('../data/b1_normal_recovery.json'))
    x,h,f,m,y,stop,e=exp.data
    tests={}
    for root in [Path('models/rgb-transformer_2026'),Path('relative/flow_2026')]:
        max_state=max_action=0.;total=0
        for ep in torch.unique(e[exp.groups['test']])[:2]:
            offset=int(torch.where(e==ep)[0][0])
            base=Path('../..')/meta['source_paths'][int(ep)]
            buffer=[];g=torch.Generator().manual_seed(9191)
            with open(base/'actions.jsonl') as stream:
                for j,line in enumerate(stream):
                    item=json.loads(line)
                    obs=item['observation']
                    obs['rgb']=base64.b64encode((base/item['image']).read_bytes()).decode()
                    idx=offset+j
                    if j==0: policy=ArmPolicy(root/'best.pt',obs)
                    with torch.inference_mode():
                        q,score=policy.infer(obs)
                        target,done=draw(policy.net,x[h[idx]][None],torch.from_numpy(np.array(exp.images[idx:idx+1])),g)
                    max_state=max(max_state,float(np.max(abs(np.stack(policy.hist)-x[h[idx]].numpy()))))
                    assert abs(score-done.sigmoid().item())<1e-6
                    if policy.info.get('relative'):
                        anchor=y[idx-1].numpy() if j else action_target(obs,dict(joints=obs['joints']))[:18]
                        block=anchor+target[0].numpy()*policy.info['dsd']+policy.info['dmu']
                    else:
                        block=target[0].numpy()*np.array(exp.info['astd'],np.float32)+np.array(exp.info['amu'],np.float32)
                    buffer.append(block.clip(-1,1))
                    w=[];pred=[]
                    for age in range(min(j+1,K)):
                        w.append(np.exp(-.5*age))
                        pred.append(buffer[j-age][age])
                    expected=np.average(pred,axis=0,weights=w)
                    decoded=action_target(obs,{'joints':q})[:18]
                    max_action=max(max_action,float(np.max(np.abs(expected-decoded))))
                    total+=1
        assert max_state<1e-6 and max_action<1e-6
        tests[str(root)]=dict(records=total,max_state_error=max_state,max_action_error=max_action)
    print(tests)
    Path('online_checks.json').write_text(json.dumps(tests,indent=2))
if __name__=='__main__':main()
