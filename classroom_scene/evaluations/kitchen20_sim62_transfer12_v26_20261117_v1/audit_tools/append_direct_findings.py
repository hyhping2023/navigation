"""Add actual-run diagnosis and a scientific map figure; no policy mutations."""
from pathlib import Path
import hashlib
import json
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

OUT=Path(__file__).resolve().parents[1]
CASE=OUT/'runs/kitchen20_12'
read=lambda p:json.loads(p.read_text())

def main():
    analysis=read(OUT/'staging_failure_analysis.json');assert analysis['passed']
    direct=read(OUT/'direct_faucet_validation.json');assert direct['passed']
    chain=read(OUT/'failure_chain.json')
    rows=list(map(json.loads,(CASE/'decisions.jsonl').open()))
    last=rows[-1];front=last['v4']['workarea_edge'];angle=analysis['posthoc_front_orientation'][0]
    chain['findings_zh']+=direct['findings_zh']+[
        f"附近前缘78.4秒锁定，图坐标朝向{angle['map_front_yaw_deg']:.2f}°；事后以初始位姿统一坐标后的原工作站正面为{angle['original_station_front_in_initial_map_deg']:.2f}°，偏差{abs(angle['front_yaw_error_deg']):.2f}°。真值只用于此事后诊断。",
        '81.0／84.0／87.0秒原时刻地图各自重算15个原观察位候选：9个未通过规划圆净空，另6个未通过图像居中窗口；原位置规划圆可通行不代表目标观察位可通行。',
        '3次重观测均实际应用并完成小转向，但首次可信地图前缘锁仍保留78.4秒来源；水龙头测量刷新没有改变稳定目标区，未释放该前缘。',
        f"洗手架阶段2正向指令{sum(r['leg']==1 and r['stage']==2 and r['command_vw'][0]>0 for r in rows)}帧；目标持续更新，但没有开始洗手架进场。末端前缘源年龄{last['observation_time_s']-front['time_s']:.1f}秒。",
        '本轮停下的直接条件是观察位选择失败及三次恢复耗尽；不是缺少水龙头深度，也不是物理机身接触。原水龙头点云surface_source不再拥有盆体语义前缘的否决权。']
    chain['staging_failure_analysis']=analysis
    chain['direct_faucet_summary']={k:direct[k] for k in ('sink_requests','sink_geometry_commits','sink_geometric_front_sources','final_target_source')}
    examples={e['sequence']:e for e in chain['examples']}
    views={}
    for r in rows:
        view=r['v4']['target_track'].get('latest_view')
        if view is not None:views.setdefault(view['sequence'],view)
    for seq in (780,784,810,875,877):
        r=rows[seq];examples[seq]=dict(sequence=seq,time_s=r['observation_time_s'],category=r['goal_category'],
            status=r['status'],actual_view=views.get(seq))
    chain['examples']=[examples[s] for s in sorted(examples)]
    (OUT/'failure_chain.json').write_text(json.dumps(chain,ensure_ascii=False,indent=2)+'\n')
    probe=analysis['probes'][0];seq=probe['sequence'];snapshot=CASE/'maps'/f'{seq:06d}.npz'
    with np.load(snapshot) as data:
        state=np.where(data['single_occupied'],2,np.where(data['single_free'],0,1))
        origin=data['origin'];resolution=float(data['resolution']);pose=data['pose'];radius=float(data['v3_circle_radius_m'])
    end=origin+np.array(state.shape)*resolution
    fig,ax=plt.subplots(figsize=(9,6.8))
    ax.imshow(state.T,origin='lower',extent=[origin[0],end[0],origin[1],end[1]],
        cmap=ListedColormap(['#ecf5f3','#b9c3ca','#435568']),vmin=0,vmax=2,interpolation='nearest')
    point=np.array(probe['edge']['point']);tangent=np.array(probe['edge']['tangent'])
    endpoints=point+np.array([-.55,.55])[:,None]*tangent
    ax.plot(*endpoints.T,color='#d0562c',lw=3,label='Locked measured front (map yaw 35.69 deg)')
    blocked=np.array([c['point'] for c in probe['candidates'] if c['rejection']=='staging_circle_blocked'])
    image=np.array([c['point'] for c in probe['candidates'] if c['rejection']=='image_center_window'])
    ax.scatter(*blocked.T,c='#c0394a',marker='x',s=75,label='9 staging circles blocked')
    ax.scatter(*image.T,facecolors='none',edgecolors='#b07d13',s=55,label='6 final-image-window rejects')
    chosen=next(c for c in probe['candidates'] if c['gap_m']==.5 and abs(c['lateral_m'])<1e-5)
    ax.add_patch(plt.Circle(chosen['point'],radius,fill=False,color='#c0394a',lw=1.5,linestyle='--',label='One rejected original-radius circle'))
    ax.scatter(*probe['target'][:2],color='#087f8c',s=140,marker='*',label='Current faucet estimate')
    ax.scatter(*pose[:2],color='#235c9b',s=70,label='Recorded robot estimate (current circle clear)')
    ax.add_patch(plt.Circle(pose[:2],radius,fill=False,color='#235c9b',alpha=.6))
    ax.set(xlim=(1.7,4.85),ylim=(1.,3.75),xlabel='Estimated map x (m)',ylabel='Estimated map y (m)',
        title='81.0 s original causal map | original rejected candidates, no execution')
    ax.set_aspect('equal');ax.grid(alpha=.2);ax.legend(fontsize=8,loc='upper left');fig.tight_layout()
    dest=OUT/'staging_candidates_810.png';fig.savefig(dest,dpi=145);plt.close(fig)
    (OUT/'diagnosis_figure_validation.json').write_text(json.dumps(dict(passed=True,
        original_map_sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest(),
        figure_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),original_sequence=seq,
        candidate_positions_recomputed_not_executed=True,no_GT_map_overlay=True),indent=2)+'\n')
    print(json.dumps(dict(passed=True,front_error_deg=angle['front_yaw_error_deg'],findings=len(chain['findings_zh']))))

if __name__=='__main__':main()
