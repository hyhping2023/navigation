"""Extract only time, goal state and gripper facts for one paired simulator case."""
from pathlib import Path
import json, gzip
def compact(path,seed):
    ep=path/'episodes/B1'/str(seed)
    log=json.loads((ep/'result.json').read_text())
    states=json.load(gzip.open(ep/'episode.json.gz'))['frames']
    rows=[]
    for step in states:
        current=int(all(step['values'][k] for k in ('small_a','large_basin')))
        if not rows or rows[-1][-1]!=current: rows.append([round(step['t'],5),current])
    assert bool(rows[-1][1])==log['final']['success']
    hand=[];support=[]
    for line in gzip.open(ep/'physics.jsonl.gz','rt'):
        d=json.loads(line);t=round(d['t'],5);facts=d['facts']
        parents=sorted(b for a,b in facts['support'] if a=='BowlSmall')
        for seq,key in [(hand,int('BowlSmall' in facts['hands']['left'])),(support,parents)]:
            if not seq or seq[-1][1]!=key:seq.append([t,key])
    return dict(seed=seed,source=path.name,stop=log['reason'],success=log['final']['success'],duration=log['final']['t'],
        decisions=log['decisions'],both=rows,held=hand,support=support,final=support[-1][1])
if __name__=='__main__':
    out={}
    for k,run in [('expert','screen_fresh'),('rgb','b1_il_20261216_r1_eval_rgb-transformer_2026_970006'),('relative','b1_il_20261216_r1_eval_relative-flow_2026_970006')]:
        p=Path('../../runs')/run
        if (p/'episodes/B1/970006/result.json').exists():
            out[k]=r=compact(p,970006);print(k,r['duration'],r['held'][:4],r['both'][:6],r['final'])
    Path('timeline.json').write_text(json.dumps(out,indent=2))
