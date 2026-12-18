"""Compare case12 return legs and validate the source of the exported semantic layer."""
import base64
from collections import Counter, defaultdict
from html import escape
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def summarize(folder):
    case = folder / 'trial/runs/kitchen20_12'
    result = read(case / 'result.json')
    score = read(case / 'scoring_eval_only.json')
    legs = []
    events = []
    routes = defaultdict(list)
    last = None
    moving = 0
    for line in (case / 'decisions.jsonl').open():
        d = json.loads(line)
        sequence, stamp = d['observation_sequence'], d['observation_time_s']
        leg = d['leg']
        if not legs or leg != legs[-1]['leg']:
            legs.append(dict(leg=leg, category=d['goal_category'], start_s=stamp, end_s=stamp,
                             start_sequence=sequence, local_scan_frames=0, exploration_transit_frames=0, memory_travel_frames=0, memory_facing_frames=0,
                             memory_wait_frames=0, current_fix_s=None))
        row = legs[-1]
        row['end_s'] = stamp
        track = d.get('v4', {}).get('target_track', {})
        if (d['target_identity_anchor'] and row['current_fix_s'] is None
                and track.get('category') == row['category'] and track.get('source_sequence',-1) >= row['start_sequence']):
            row['current_fix_s'] = stamp
            row['current_fix_source_sequence'] = track['source_sequence']
        row['exploration_transit_frames'] += d['status'] == 'v4_semantic_exploration_transit'
        row['local_scan_frames'] += d['status'] == 'v4_next_goal_local_scan'
        row['memory_travel_frames'] += d['status'] == 'v5_travel_to_remembered_view'
        row['memory_facing_frames'] += d['status'] == 'v5_face_remembered_object'
        row['memory_wait_frames'] += d['status'] == 'v5_wait_for_current_sam'
        if np.any(d['command_vw']):
            assert d['all_early_brakes_certified']
            moving += 1
        for e in d.get('v5', {}).get('events', []):
            annotated=dict(leg=leg,category=d['goal_category'],**e)
            if annotated not in events:
                assert e['source_sequence'] <= e['sequence'] <= sequence
                events.append(annotated)
        routes[leg].append(d['estimated_pose_se2'][:2])
        last=d
    receipts=[read(p) for p in sorted((case/'inference').glob('*.receipt.json'))]
    surveys=[r for r in receipts if r.get('survey')]
    counts=Counter(label for s in surveys for label in s['survey_labels'])
    snapshot_count=0
    last_objects=[]
    for snapshot in sorted((case/'maps').glob('*.npz')):
        with np.load(snapshot) as z:
            if 'v5_semantic_objects_json' not in z:
                continue
            last_objects=json.loads(str(z['v5_semantic_objects_json']))
            assert all(r['sequence']<=int(z['sequence']) and np.isfinite(r['bearing_rad']) for r in last_objects)
            assert all(r['center_xy'] is None or np.isfinite(r['center_xy']).all() for r in last_objects)
            snapshot_count+=1
    handovers=read(case/'continuous_handovers_eval_only.json') if (case/'continuous_handovers_eval_only.json').exists() else []
    assert all(not h['teleport'] and not h['new_start_prior_added'] for h in handovers)
    arrivals=result['leg_results']
    for i,row in enumerate(legs):
        row['duration_s']=round(row['end_s']-row['start_s'],2)
        row['practical_success']=(arrivals[i]['evaluation']['practical_success'] if i<len(arrivals)
                                  else score['final_leg_practical_success'] if i==len(result['planned_goal_sequence'])-1
                                  else False)
        row['active_rgb_requests']=sum(row['start_s']<=r['time_s']<=row['end_s'] for r in receipts)
    audit_files=sorted((folder/'renderer').glob('kitchen20_12_*.pose_audit.json'))
    audits=[read(a) for a in audit_files]
    assert audits and all(a['passed'] and a['checked_descendants']==138 for a in audits)
    return (dict(outcome=result['outcome'],seconds=result['sim_seconds'],contacts=len(result['contacts']),
                practical_success=score['practical_success'],goals=result['planned_goal_sequence'],
                whole_return_reached=score['final_goal_reached'],legs=legs,handovers=handovers,
                events=events,frames=result['frames'],requests=len(receipts),surveys=len(surveys),
                ordinary_request_model_wall_median_s=float(np.median([r['model_wall_s'] for r in receipts if not r.get('survey')])),
                survey_request_model_wall_median_s=float(np.median([r['model_wall_s'] for r in surveys])) if surveys else None,
                wall_seconds=result['wall_seconds'],
                survey_observations=dict(counts),surveys_integrated=last.get('v5',{}).get('surveys',0),
                final_objects=last_objects,validated_semantic_maps=snapshot_count,
                moving_packets_with_brake_certificate=moving,camera_pose_audits=len(audits)),
            routes, case)


def plot_map(case,routes,objects):
    with np.load(sorted((case/'maps').glob('*.npz'))[-1]) as z:
        free=z['v4_longterm_free'];occupied=z['v4_longterm_occupied']
        layer=np.zeros((*free.shape,3))+[.92,.93,.94]
        layer[free]=[1,1,1];layer[occupied]=[.38,.4,.4]
        origin=z['origin'][:2];end=origin+np.array(free.shape)*float(z['resolution'])
    fig,ax=plt.subplots(figsize=(8,5.7),layout='constrained')
    ax.imshow(layer.transpose(1,0,2),origin='lower',extent=[origin[0],end[0],origin[1],end[1]])
    colors=['#586e75','#268289','#ba4a2c']
    points=[]
    for (leg,poses),color in zip(routes.items(),colors):
        path=np.array(poses)
        ax.plot(*path.T,color=color,label=f'Leg {leg+1}',linewidth=2)
        points.extend(path)
    for label,color in [('board','#ab422c'),('sink','#1666aa'),('fridge','#805c9a')]:
        views=[o for o in objects if o['label']==label]
        for o in views:
            xy=o['view_xy'];a=o['bearing_rad']
            ax.arrow(*xy,.25*np.cos(a),.25*np.sin(a),color=color,width=.008,
                     head_width=.065,length_includes_head=True)
            if o['center_xy'] is not None:
                pt=o['center_xy'];points.append(pt)
                ax.scatter(*pt,c=color,s=32,marker='x')
                ax.annotate(label,pt,xytext=(3,3),textcoords='offset points',fontsize=8,color=color)
    pts=np.array(points)
    for dim,fn in enumerate((ax.set_xlim,ax.set_ylim)):
        fn(pts[:,dim].min()-.8,pts[:,dim].max()+.8)
    ax.set(xlabel='Map x (m)',ylabel='Map y (m)',aspect='equal')
    ax.legend()
    stream=io.BytesIO()
    fig.savefig(stream,format='png',dpi=135)
    plt.close(fig)
    return base64.b64encode(stream.getvalue()).decode()


def main():
    v5,paths,case=summarize(OUT)
    baseline,_,_=summarize(OUT/'reference')
    assert v5['goals']==baseline['goals']==['board','sink','board']
    assert v5['surveys_integrated'] and v5['validated_semantic_maps']
    reference=OUT/'reference/trial'
    trial=OUT/'trial'
    for name in ('cases20_original.json','setup_manifest.json','frozen_source_sha256.json'):
        assert (trial/name).read_bytes()==(reference/name).read_bytes()
    original_layers=lambda path:{r['original']: r['original_sha256'] for r in read(path/'scene_adaptation.json')['layers']}
    assert original_layers(trial)==original_layers(reference)
    data=dict(v5=v5,v4=baseline,parent_source_manifest_identical=True,registered_case_identical=True,
              scene_source_layers_compared=len(original_layers(trial)),baseline_policy='rgbd-v4final',comparison='one shared initial condition, independent native executions')
    (OUT/'comparison.json').write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')
    img=plot_map(case,paths,v5['final_objects'])
    table=[]
    for name,record in [('v4',baseline),('v5',v5)]:
        for row in record['legs']:
            table.append(f"<tr><td>{name}</td><td>{row['leg']+1}</td><td>{escape(row['category'])}</td>"
                         f"<td>{row['duration_s']:.1f}</td><td>{row['local_scan_frames']}</td><td>{row['exploration_transit_frames']}</td>"
                         f"<td>{row['memory_travel_frames']}</td><td>{row['active_rgb_requests']}</td>"
                         f"<td>{'通过' if row['practical_success'] else '未通过'}</td></tr>")
    videos = ''
    for name, caption in [('v5', 'v5 记忆导航'), ('v4', 'v4 对照')]:
        video = OUT / (name+'.webm')
        if video.exists():
            encoded = base64.b64encode(video.read_bytes()).decode()
            videos += f'<h3>{caption}</h3><video preload="metadata" controls playsinline style="width:100%" src="data:video/webm;base64,{encoded}"></video>'
    page=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>v5 功能区返回实验</title><style>body{{font:16px/1.6 system-ui,sans-serif;max-width:920px;margin:2rem auto;padding:0 1rem;color:#183439}}table{{border-collapse:collapse}}td,th{{padding:.45rem;border-bottom:1px solid #ccd6d5;text-align:left}}img{{width:100%;max-width:760px}}section{{overflow:auto}}</style>
<h1>案板 → 洗手台 → 案板</h1><p>同一 case12 起点，各执行一次 Isaac Sim 6.2 闭环。v5 整例使用验收{'通过' if v5['practical_success'] else '未通过'}，耗时 {v5['seconds']:.1f} 仿真秒，接触 {v5['contacts']} 次。v4 整例使用验收{'通过' if baseline['practical_success'] else '未通过'}，耗时 {baseline['seconds']:.1f} 仿真秒，接触 {baseline['contacts']} 次。</p>
<section><table><thead><tr><th>版本</th><th>段</th><th>目标</th><th>仿真秒</th><th>局部扫描帧</th><th>探索行驶帧</th><th>记忆路线指令帧</th><th>RGB 请求</th><th>使用验收</th></tr></thead><tbody>{''.join(table)}</tbody></table></section>
<p>局部扫描仅统计控制器状态 <code>v4_next_goal_local_scan</code>，探索行驶统计 <code>v4_semantic_exploration_transit</code>。每个 RGB 请求包含当前目标检测，v5 其中 {v5['surveys']} 帧还执行了多类别普查。{v5['surveys_integrated']} 帧普查结果进入策略。v5 普通请求的模型耗时中位数 {v5['ordinary_request_model_wall_median_s']:.2f} 墙钟秒，普查请求 {v5['survey_request_model_wall_median_s']:.2f} 墙钟秒。</p>
<h2>v5 的长期地图与观察方向</h2><img alt="各段估计轨迹和图上记忆" src="data:image/png;base64,{img}">
<p>底图来自终帧长期地图，线为定位轨迹，叉号为带有效深度的功能区标注，箭头从实际观察位指向当时看到物体的方向。没有深度的观测只保留箭头。</p>
{videos}<p><a href="comparison.json">逐段指标、来源帧和全部物体标注</a> · <a href="trial/runs/kitchen20_12/result.json">v5 原始结果</a> · <a href="reference/trial/runs/kitchen20_12/result.json">v4 原始结果</a></p></html>"""
    (OUT/'index.html').write_text(page)


if __name__=='__main__':
    main()
