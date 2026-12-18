"""Plot a saved causal map and only the trajectory already executed by it."""
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

OUT=Path(__file__).resolve().parents[1];CASE=OUT/'runs/kitchen20_12'
read=lambda p:json.loads(p.read_text())
def main():
    evidence=read(OUT/'transfer_observation_validation.json')
    events=evidence['events'];selected=next((e for e in events if e['event']=='observation_position_selected'),None)
    if selected is None:
        (OUT/'diagnosis_figure_validation.json').write_text(json.dumps(dict(passed=True,produced=False,reason='No next-goal observation pose selected in this run.'))+'\n')
        return
    end=next((e for e in events if e['event']=='near_front_ready'),None)
    end=end or next((e for e in events if e['event']=='facing_target_stopped'),selected)
    maps=sorted(CASE.joinpath('maps').glob('*.npz'))
    path=max((p for p in maps if int(p.stem)<=end['sequence']),key=lambda p:int(p.stem))
    rows=list(map(json.loads,(CASE/'decisions.jsonl').open()))
    with np.load(path) as data:
        image=np.zeros(data['single_free'].shape,dtype=np.uint8)
        image[data['single_free']]=1;image[data['single_occupied']]=2
        origin=data['origin'];resolution=float(data['resolution']);pose=data['pose']
        stamp=float(data['time_s']);seq=int(path.stem)
    fig,ax=plt.subplots(figsize=(9,7),layout='constrained')
    from matplotlib.colors import ListedColormap
    ax.imshow(image.T,origin='lower',extent=[origin[0],origin[0]+image.shape[0]*resolution,
        origin[1],origin[1]+image.shape[1]*resolution],cmap=ListedColormap(['#abb4c0','#e4f1ed','#bb524c']),vmin=0,vmax=2,interpolation='nearest')
    center=np.asarray(selected['center']);q=np.asarray(selected['point'])
    ax.add_patch(Circle(center[:2],1.5,fill=False,color='#316eb0',linestyle='--',lw=1.5,label='1.5 m observation disk'))
    ax.scatter(*center[:2],marker='*',s=180,color='#d5a117',edgecolor='black',label='Bound faucet target')
    ax.scatter(*q,marker='o',s=90,color='#39bfc5',edgecolor='black',label='Selected observation position')
    source=next(e for e in events if e['event']=='coarse_target_bound')
    prefix=np.array([r['estimated_pose_se2'] for r in rows if source['sequence']<=r['observation_sequence']<=seq])
    if len(prefix):ax.plot(prefix[:,0],prefix[:,1],color='#3f54a3',lw=2,label='Already executed estimated path')
    radius=rows[seq]['v4']['circle_radius_m']
    ax.add_patch(Circle(pose[:2],radius,fill=False,color='#1d7c50',lw=2,label='Robot planning circle'))
    ax.arrow(pose[0],pose[1],.3*np.cos(pose[2]),.3*np.sin(pose[2]),width=.015,color='#1d7c50',length_includes_head=True)
    edge=rows[seq]['v4']['workarea_edge']
    if 'point' in edge:
        p=np.asarray(edge['point']);n=np.asarray(edge['normal']);t=np.asarray(edge['tangent'])
        line=np.array([p-.45*t,p+.45*t]);ax.plot(line[:,0],line[:,1],color='#e08035',lw=3,label='Recorded measured front')
    xy=np.vstack((center[:2],q,pose[:2]));lo=xy.min(0)-1.;hi=xy.max(0)+1.
    ax.set(xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),xlabel='Estimated map X (m)',ylabel='Estimated map Y (m)',
        title=f'v27 actual observation transfer | causal map at {stamp:.1f} s\nPose selected at {selected["time_s"]:.1f} s; no world-truth geometry')
    ax.set_aspect('equal');ax.legend(loc='best',fontsize=8);ax.grid(alpha=.15)
    output=OUT/'transfer_observation_map.png';fig.savefig(output,dpi=150);plt.close(fig)
    proof=dict(passed=True,produced=True,map_sequence=seq,map_time_s=stamp,
        source_map_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        trajectory_not_after_map=True,GT_geometry_input=False,planned_pose_not_claimed_as_executed=True,
        figure_sha256=hashlib.sha256(output.read_bytes()).hexdigest())
    (OUT/'diagnosis_figure_validation.json').write_text(json.dumps(proof,indent=2)+'\n')
    print(json.dumps(proof))
if __name__=='__main__':main()
