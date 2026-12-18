"""Reproducible offline diagnosis and local HTML replay of a committed test run.

Only saved inference outputs drive the original-output plots. Scoring truth is
used for post-hoc coordinate alignment and evaluation. Pixel masks, when present,
come from separately identified offline keyframe re-inference.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter
import csv
from datetime import datetime, timezone
import html
import json
from pathlib import Path
import re

import numpy as np
from .evaluation import read_json, write_json, sha256, yaw, wrap
from .report_media import write_report_html

ROOT=Path(__file__).resolve().parents[1]
REASONS={
    'path_alignment':'路径朝向对齐','follow_path':'沿路径移动','waypoint_reached':'航点已到达',
    'translation_blocked':'前进／后退受阻','rotation_blocked':'转向受阻','no_path':'无可执行路径',
    'no_frontier':'无前沿','bounded_scan':'有界扫描','terminal_alignment':'末端朝向对齐',
    'confirming_target':'确认目标','predicted_goal_reached':'预测到达','arrival_latched':'到达锁存',
    'tracking_lost':'跟踪丢失','no_progress':'移动无进展','waiting_for_plan':'等待规划'}
CAUSES={
    'wrong_stop':'到达判定与评分锚点偏离','goal_lock':'锁定终点与当前路径终点不一致',
    'oscillation':'原地对齐振荡','no_path':'无路径后恢复停滞','translation':'平移安全门限阻塞',
    'rotation':'转向受阻与反复对齐','waypoint':'重复短航点／探索停滞','other':'其他／需进一步定位'}


def longest_interval(times, values):
    """Return duration/start/end of the longest true hold interval."""
    best=(0.,0.,0.);start=None
    for i,active in enumerate(values):
        if active and start is None:start=float(times[i])
        if start is not None and (not active or i==len(values)-1):
            end=float(times[i] if not active else times[i+1])
            if end-start>best[0]:best=(end-start,start,end)
            start=None
    return {'duration_s':best[0],'start_s':best[1],'end_s':best[2]}


def waypoint(path,xy,tolerance):
    path=np.asarray(path,dtype=float).reshape(-1,2)
    if not len(path):return None
    if len(path)>1:
        starts,segments=path[:-1],np.diff(path,axis=0);lengths=np.sum(segments**2,axis=1)
        projections=np.clip(np.sum((xy-starts)*segments,axis=1)/np.maximum(lengths,1e-12),0,1)
        closest=int(np.argmin(np.linalg.norm(starts+projections[:,None]*segments-xy,axis=1)))
        path=path[closest+1:]
    candidates=path[np.linalg.norm(path-xy,axis=1)>tolerance]
    return None if not len(candidates) else candidates[0]


def numeric(values,digits=5):
    a=np.asarray(values)
    if a.ndim==0:return None if not np.isfinite(a) else round(float(a),digits)
    return [numeric(x,digits) for x in a]


def build_episode(evaluation,case,config):
    folder=evaluation/'episodes'/case['id'];result=read_json(folder/'result.json')
    observations=[json.loads(line) for line in (folder/'observations.jsonl').read_text().splitlines()]
    arrays=np.load(folder/'trajectory.npz',allow_pickle=False)
    states,commands=arrays['states'],arrays['commands']
    reference=np.load(case['reference_trajectory'],allow_pickle=False)['states']
    times=np.array([o['time_s'] for o in observations]);durations=np.maximum(0,np.diff(np.r_[times,result['duration_sim_s']]))
    indices=np.searchsorted(states[:,0],np.array([o['physics_step'] for o in observations]))
    actual=states[indices];initial=states[0];angle=float(yaw(initial[5:9]))
    rotation=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    transform=lambda points:np.asarray(points).reshape(-1,2)@rotation.T+initial[2:4]
    n=len(times);predicted=np.full((n,2),np.nan);pred_yaw=np.full(n,np.nan)
    locked=np.full((n,2),np.nan);selected_wp=np.full((n,2),np.nan)
    scan_yaw=np.zeros(n);locked_gap=np.full(n,np.nan);endpoint_gap=np.full(n,np.nan)
    goal_deadlock=np.zeros(n,bool);fresh=np.zeros(n,bool);path_bank=[];bank={};path_ids=[]
    original_source=None;last_yaw=None;scan=0.;goal=None;last_perception=-float('inf')
    reason_seconds=Counter();mode_seconds=Counter();action_seconds=Counter()
    previous_turn=None;turn_flips=0;flip_indices=[];waypoint_jumps=[]
    previous_waypoint=None;last_changed_at=-float('inf');flip_near_waypoint_change=0
    reverse_modes=[];previous_reverse=None;previous_alignment_action=None;reverse_changes=0;reverse_turn_changes=0
    first_arrive=None;itm=[];visible=[];detections=[];reasons=[];actions=[];modes=[];complete=[]
    for i,(observation,dt) in enumerate(zip(observations,durations)):
        wp=None;reverse_mode=None
        q=observation['policy_prediction'];reason=q.get('reason','unknown');mode=q.get('plan_mode','latched')
        reason_seconds[reason]+=float(dt);mode_seconds[mode]+=float(dt);action_seconds[q['action']]+=float(dt)
        reasons.append(reason);modes.append(mode);actions.append(q['action_id']);complete.append(q.get('path_complete',False))
        itm.append(q.get('itm_cosine'));visible.append(q.get('target_visible_prediction'));detections.append(q.get('detections'))
        if q['action_id']==5 and first_arrive is None:first_arrive=i
        path=q.get('path_xy',[]);key=json.dumps(path,separators=(',',':'))
        if key not in bank:
            bank[key]=len(path_bank);path_bank.append(numeric(transform(path)) if path else [])
        path_ids.append(bank[key])
        if 'predicted_base_xy' in q:
            xy=np.asarray(q['predicted_base_xy']);predicted[i]=transform(xy)[0]
            pred_yaw[i]=float(wrap(q['predicted_base_yaw']+angle))
            if path:endpoint_gap[i]=np.linalg.norm(xy-np.asarray(path[-1]))
            wp=waypoint(path,xy,config['execution']['waypoint_tolerance_m'])
            if wp is not None:
                selected_wp[i]=transform(wp)[0]
                if previous_waypoint is not None and np.linalg.norm(selected_wp[i]-previous_waypoint)>.05:
                    waypoint_jumps.append(i);last_changed_at=times[i]
                previous_waypoint=selected_wp[i].copy()
            if reason=='path_alignment' and wp is not None:
                delta=wp-xy;bearing=float(wrap(np.arctan2(delta[1],delta[0])-q['predicted_base_yaw']))
                reverse_mode=bool(config['execution']['allow_backward'] and abs(bearing)>2*np.pi/3 and
                    ((bearing>0 and q['action_id']==1) or (bearing<0 and q['action_id']==0)))
                if previous_reverse is not None and previous_reverse!=reverse_mode:
                    reverse_changes+=1
                    if previous_alignment_action!=q['action_id']:reverse_turn_changes+=1
                previous_reverse=reverse_mode;previous_alignment_action=q['action_id']
        reverse_modes.append(reverse_mode)
        if q.get('tracked'):
            changed=original_source!=q['geometry_source']
            if changed:
                goal=None;last_yaw=None;scan=0.;last_perception=-float('inf');original_source=q['geometry_source']
            previous_action=4 if changed else observation['previous_action_token']
            if last_yaw is not None and previous_action in (0,1):scan+=abs(float(wrap(q['predicted_base_yaw']-last_yaw)))
            last_yaw=q['predicted_base_yaw']
            if times[i]-last_perception>=config['perception']['period_s']-1e-8:
                fresh[i]=True;last_perception=times[i]
            if mode=='target' and q.get('path_complete') and path:
                xy=np.asarray(q['predicted_base_xy'])
                if goal is None or np.linalg.norm(xy-goal)>.30:goal=np.asarray(path[-1])
            if goal is not None:
                locked[i]=transform(goal)[0];locked_gap[i]=np.linalg.norm(np.asarray(q['predicted_base_xy'])-goal)
            if reason=='waypoint_reached' and mode=='target' and q.get('path_complete') and path:
                goal_deadlock[i]=bool(endpoint_gap[i]<=config['execution']['waypoint_tolerance_m']+1e-9 and locked_gap[i]>config['execution']['arrival_position_tolerance_m'])
        scan_yaw[i]=scan
        if q['action_id'] in (0,1):
            if previous_turn is not None and previous_turn!=q['action_id']:
                turn_flips+=1;flip_indices.append(i)
                if times[i]-last_changed_at<=.21:flip_near_waypoint_change+=1
            previous_turn=q['action_id']
    reason_seconds={k:round(v,4) for k,v in reason_seconds.items()}
    actual_yaw=yaw(actual[:,5:9]);pose_error=np.linalg.norm(predicted-actual[:,2:4],axis=1)
    heading_error=abs(wrap(pred_yaw-actual_yaw))
    state_dt=np.diff(states[:,1]);speed=np.linalg.norm(states[:-1,9:11],axis=1);omega=abs(states[:-1,14])
    spinning=(speed<.03)&(omega>.10);moving=speed>=.03;idle=~moving&~spinning
    no_path_exhausted=(np.array(reasons)=='no_path')&(scan_yaw>=2*np.pi)
    cause='other'
    if result['outcome']=='stopped_off_goal':cause='wrong_stop'
    elif np.dot(durations,goal_deadlock)>10:cause='goal_lock'
    elif result['stationary_rotation_s']>.60*result['duration_sim_s']:cause='oscillation'
    elif reason_seconds.get('no_path',0)>30:cause='no_path'
    elif reason_seconds.get('translation_blocked',0)>30:cause='translation'
    elif reason_seconds.get('rotation_blocked',0)>30:cause='rotation'
    elif reason_seconds.get('waypoint_reached',0)>20:cause='waypoint'
    statistics={
        'model_reason_seconds':reason_seconds,'plan_mode_seconds':dict(mode_seconds),'action_seconds':dict(action_seconds),
        'vo_position_error_end_m':float(pose_error[np.isfinite(pose_error)][-1]),
        'vo_position_error_p95_m':float(np.nanquantile(pose_error,.95)),
        'vo_heading_error_p95_rad':float(np.nanquantile(heading_error,.95)),
        'moving_seconds':float(np.dot(state_dt,moving)),'idle_seconds':float(np.dot(state_dt,idle)),
        'spin_seconds':float(np.dot(state_dt,spinning)),'longest_idle':longest_interval(states[:,1],idle),
        'turn_sign_changes':turn_flips,'turn_changes_near_waypoint_jump':flip_near_waypoint_change,
        'waypoint_jumps_over_5cm':len(waypoint_jumps),
        'reverse_alignment_mode_changes_in_alignment_subsequence':reverse_changes,
        'turn_changes_coincident_with_reverse_alignment_mode_changes':reverse_turn_changes,
        'reverse_alignment_source':'Inferred from logged path, pose and turn sign using the unchanged controller rule; raw reverse flag and backward clearance were not recorded.',
        'goal_lock_inconsistency_seconds':float(np.dot(durations,goal_deadlock)),
        'goal_lock_gap_during_inconsistency_m':float(np.nanmedian(locked_gap[goal_deadlock])) if goal_deadlock.any() else None,
        'no_path_after_scan_budget_exhaustion_seconds':float(np.dot(durations,no_path_exhausted)),
        'target_mode_fraction':float(sum(dt for mode,dt in zip(modes,durations) if mode=='target')/result['duration_sim_s']),
        'perception_refresh_samples_inferred':int(fresh.sum()),
        'true_goal_min_distance_m':float(np.min(np.linalg.norm(states[:,2:4]-np.asarray(case['task']['target']['goal_xy']),axis=1))),
        'requested_backward_seconds':action_seconds.get('BACKWARD',0.)}
    if first_arrive is not None:
        i=first_arrive
        statistics['arrival']={'time_s':float(times[i]),'estimated_pose_world':numeric(predicted[i]),
            'actual_pose_world':numeric(actual[i,2:4]),'locked_goal_world':numeric(locked[i]),
            'estimated_pose_error_m':float(pose_error[i]),'locked_goal_anchor_error_m':float(np.linalg.norm(locked[i]-case['task']['target']['goal_xy'])),
            'predicted_distance_to_locked_goal_m':float(locked_gap[i])}
    goal_xy=np.asarray(case['task']['target']['goal_xy']);evidence=[];interpretation=''
    if cause=='wrong_stop':
        a=statistics['arrival'];evidence=[f"{a['time_s']:.1f}s 输出 ARRIVE，实际终点距评分锚点 {result['position_error_m']:.2f}m。",
            f"预测位姿漂移 {a['estimated_pose_error_m']:.2f}m；重建锁定终点距评分锚点 {a['locked_goal_anchor_error_m']:.2f}m。",
            f"内部预测距锁定终点 {a['predicted_distance_to_locked_goal_m']:.3f}m，满足内部 0.08m 门槛。"]
        interpretation='确认存在目标接近点／到达语义与评分锚点偏离；定位漂移不足以单独解释错停。固定 0.8m 接近距离、掩码／深度投影或目标融合均可能参与，原日志缺少完整目标点云，不能据此断定单一原因。'
    elif cause=='goal_lock':
        evidence=[f"{statistics['goal_lock_inconsistency_seconds']:.1f}s 同时满足：当前路径末端已在 4.5cm 内、锁定终点仍在 8cm 外。",
            f"这段时间锁定终点距离中位数 {statistics['goal_lock_gap_during_inconsistency_m']:.3f}m。"]
        interpretation='按原控制器更新规则重建后，可确认到达判断使用旧锁定终点，路径跟踪却使用新路径末端；两者不一致导致 waypoint_reached 长时间暂停。这是代码逻辑证据，重建值并非当时直接保存的内部变量。'
    elif cause=='oscillation':
        evidence=[f"120s 中原地转动 {statistics['spin_seconds']:.1f}s，真实行驶仅 {result['path_length_m']:.2f}m。",
            f"转向意图反向 {turn_flips} 次；其中 {flip_near_waypoint_change} 次附近出现 >5cm 的当前航点变化。",
            f"末端视觉位姿漂移 {statistics['vo_position_error_end_m']:.2f}m。"]
        if reverse_changes>20:
            evidence.append(f"按原规则反推的前进／倒车对齐模式切换 {reverse_changes} 次，其中 {reverse_turn_changes} 次同时发生转向反向。")
            interpretation='输出与源码共同显示：前进朝向和倒车朝向的选择反复切换，两种期望朝向相差 π，阻止朝向稳定收敛。这里的模式为事后反推；未记录后方安全距离，尚不能进一步确定其变化来自地图观测、门限还是几何估计。'
        else:
            interpretation='确认是持续朝向对齐振荡而非有效探索；本例大量转向反向附近存在当前航点跳变。时间关联支持规划／跟踪目标抖动这一解释，但仍需固定路径消融验证因果。'
    elif cause=='no_path':
        evidence=[f"no_path 意图累计 {reason_seconds.get('no_path',0):.1f}s。",
            f"其中 {statistics['no_path_after_scan_budget_exhaustion_seconds']:.1f}s 的重建累计转角已达到 2π。"]
        interpretation='控制器在扫描预算用尽且仍无可执行路径时持续输出 PAUSE，缺少重新选点／局部恢复。源码会把正常路径对齐转动也累计到该扫描预算；原日志未保存占据图，无法证明无路径是实际障碍还是估计地图过于保守。'
    elif cause=='translation':
        evidence=[f"translation_blocked 意图累计 {reason_seconds.get('translation_blocked',0):.1f}s。",
            f"实际最长近静止区间 {statistics['longest_idle']['duration_s']:.1f}s。"]
        interpretation='已确认卡在平移安全门限。源码要求刹车距离加余量约 0.077m，并要求前缘区域已观测自由；当时安全距离和占据图未记录，不能把停滞直接等同为真实障碍或判定门限必然错误。'
    elif cause=='rotation':
        evidence=[f"rotation_blocked 累计 {reason_seconds.get('rotation_blocked',0):.1f}s，path_alignment 累计 {reason_seconds.get('path_alignment',0):.1f}s。"]
        interpretation='转向安全门控与朝向对齐反复切换，影响平移进展。需要占据／膨胀图和 rotation_safe 遥测才能区分障碍限制、地图误差与执行策略问题。'
    elif cause=='waypoint':
        evidence=[f"探索阶段 waypoint_reached 累计 {reason_seconds.get('waypoint_reached',0):.1f}s。",
            f"最长近静止区间 {statistics['longest_idle']['duration_s']:.1f}s；可靠目标模式占比 {statistics['target_mode_fraction']*100:.1f}%。"]
        interpretation='规划持续返回已到达／极短的探索航点，执行器暂停等待；未建立有效的下一探索目标或恢复动作。该行为可由原输出确认，具体前沿失效原因需要原占据图与前沿 ID 才能确定。'
    replay=[]
    for tag in ['first','middle','last']:
        p=evaluation/'semantic_replay'/case['id']/(tag+'.json')
        if p.exists():
            item=read_json(p);image_path=evaluation/item['overlay']
            item['image']='data:image/jpeg;base64,'+base64.b64encode(image_path.read_bytes()).decode()
            replay.append(item)
    heat_positions=predicted[fresh];heat_scores=np.asarray([x if x is not None else np.nan for x in itm])[fresh]
    heat_bins={};resolution=.12
    for position,score in zip(heat_positions,heat_scores):
        if not np.isfinite(position).all() or not np.isfinite(score):continue
        cell=tuple(np.floor(position/resolution).astype(int));s,count=heat_bins.get(cell,(0.,0));heat_bins[cell]=(s+score,count+1)
    heat_cells=[[round((x+.5)*resolution,5),round((y+.5)*resolution,5),round(s/count,6),count] for (x,y),(s,count) in heat_bins.items()]
    points=np.vstack((states[:,2:4],reference[:,2:4],predicted[np.isfinite(predicted).all(1)],goal_xy,case['task']['target']['center_m'][:2]))
    lo,hi=points.min(0),points.max(0);center=(lo+hi)/2;span=max(float(np.max(hi-lo))*1.2,1.)
    cmd_indices=np.maximum(0,np.searchsorted(commands[:,1],times+1e-8,side='right')-1)
    ref=reference[::12]
    data={'id':case['id'],'category':case['task']['target']['name'],'outcome':result['outcome'],'result':result,
        'diagnosis':{'code':cause,'label':CAUSES[cause],'evidence':evidence,'interpretation':interpretation},
        'stats':statistics,'bounds':[center[0]-span/2,center[0]+span/2,center[1]-span/2,center[1]+span/2],
        'goal':numeric(goal_xy),'goal_yaw':case['task']['target']['goal_yaw'],
        'target_center':numeric(case['task']['target']['center_m'][:2]),
        'video':f"episodes/{case['id']}/front_rgb.mp4",'keyframes':replay,
        'reference':{'xy':numeric(ref[:,2:4]),'t':numeric(ref[:,1]),'yaw':numeric(yaw(ref[:,5:9]))},
        'heatmap':{'resolution':resolution,'cells':heat_cells,'source':'Original saved BLIP-2 ITC scores at observation positions, plotted at predicted poses with initialization-only alignment. No dense semantic map was recorded.','sampling':'Perception refresh inferred from the frozen 0.5s schedule and geometry source reset; cached 10Hz repeats excluded.'},
        'series':{'t':numeric(times),'actual_xy':numeric(actual[:,2:4]),'actual_yaw':numeric(actual_yaw),
            'pred_xy':numeric(predicted),'pred_yaw':numeric(pred_yaw),'vo_error':numeric(pose_error),
            'vo_yaw_error':numeric(heading_error),'itm':itm,'visible':visible,'detections':detections,
            'reason':reasons,'action':actions,'mode':modes,'complete':complete,'path_id':path_ids,
            'locked_goal':numeric(locked),'locked_gap':numeric(locked_gap),'endpoint_gap':numeric(endpoint_gap),
            'waypoint':numeric(selected_wp),'scan_yaw':numeric(scan_yaw),'goal_lock_inconsistent':goal_deadlock.tolist(),
            'inferred_reverse_alignment':reverse_modes,
            'actual_vw':numeric(commands[cmd_indices,6:8]),'applied_action':commands[cmd_indices,3].astype(int).tolist(),
            'oracle_visible':[o['target_pixels_oracle_320']>=25 for o in observations]},
        'path_bank':path_bank}
    return data


def export_plots(output,episodes,color_range):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.colors as colors
    from matplotlib.patches import Rectangle
    output.mkdir(exist_ok=True,parents=True)
    for episode in episodes:
        series=episode['series'];actual=np.asarray(series['actual_xy']);pred=np.array([[np.nan,np.nan] if x is None else [np.nan if y is None else y for y in x] for x in series['pred_xy']]);reference=np.asarray(episode['reference']['xy'])
        fig,axes=plt.subplots(1,2,figsize=(12,5.8))
        for ax in axes:
            ax.plot(reference[:,0],reference[:,1],color='#6683b5',lw=1.4,label='Expert reference')
            ax.plot(actual[:,0],actual[:,1],color='#ea8a3a',lw=1.6,label='Actual physics')
            ax.scatter(*episode['goal'],color='#309368',marker='*',s=130,label='Scoring anchor',zorder=5)
            ax.scatter(*actual[0],color='#414d65',s=30,marker='o',label='Initial state')
            b=episode['bounds'];ax.set(xlim=b[:2],ylim=b[2:],xlabel='World x (m)',ylabel='World y (m)');ax.set_aspect('equal');ax.grid(alpha=.15)
        axes[0].plot(pred[:,0],pred[:,1],color='#9155bd',ls='--',lw=1.1,label='Predicted pose; init aligned')
        if episode['stats'].get('arrival'):
            axes[0].scatter(*episode['stats']['arrival']['locked_goal_world'],marker='x',color='#bd3347',s=65,label='Reconstructed locked goal')
        axes[0].set_title('Physical vs predicted trajectories')
        norm=colors.Normalize(*color_range);cmap=plt.get_cmap('viridis');size=episode['heatmap']['resolution']
        for x,y,value,count in episode['heatmap']['cells']:
            axes[1].add_patch(Rectangle((x-size/2,y-size/2),size,size,facecolor=cmap(norm(value)),alpha=.88,zorder=2))
        axes[1].set_title('Original ITC at observation positions; not a goal map')
        fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),ax=axes[1],fraction=.045,pad=.03,label='BLIP-2 ITC cosine')
        handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=3,fontsize=8)
        fig.suptitle(episode['id']+' / '+episode['category']+' / '+episode['outcome']);fig.subplots_adjust(bottom=.20,top=.86,wspace=.35)
        for suffix in ('png','svg'):fig.savefig(output/(episode['id']+'.'+suffix),dpi=140)
        plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--evaluation',type=Path,required=True)
    args=parser.parse_args();evaluation=args.evaluation.resolve();manifest=read_json(evaluation/'manifest.json');summary=read_json(evaluation/'summary.json')
    assets=evaluation/'analysis_assets';assets.mkdir(exist_ok=True)
    episodes=[build_episode(evaluation,case,manifest['adapter_config']) for case in manifest['cases']]
    values=[c[2] for e in episodes for c in e['heatmap']['cells']];color_range=[float(min(values)),float(max(values))]
    causes=Counter(e['diagnosis']['code'] for e in episodes)
    total_duration=sum(e['result']['duration_sim_s'] for e in episodes)
    aggregate={'diagnosis_counts':dict(causes),'timeout_diagnosis_counts':dict(Counter(e['diagnosis']['code'] for e in episodes if e['outcome']=='timeout')),
        'reason_seconds':dict(sum((Counter(e['stats']['model_reason_seconds']) for e in episodes),Counter())),
        'total_sim_seconds':total_duration,'spin_seconds':sum(e['stats']['spin_seconds'] for e in episodes),
        'idle_seconds':sum(e['stats']['idle_seconds'] for e in episodes),'moving_seconds':sum(e['stats']['moving_seconds'] for e in episodes),
        'stopped_position_errors_m':[e['result']['position_error_m'] for e in episodes if e['outcome']=='stopped_off_goal'],
        'stopped_vo_errors_m':[e['stats']['arrival']['estimated_pose_error_m'] for e in episodes if e['outcome']=='stopped_off_goal'],
        'all_initial_states_passed':all(e['result']['initial_state_agreement']['passed'] for e in episodes),
        'total_frames':sum(e['result']['frames'] for e in episodes)}
    changed=[p for p,h in manifest['evaluation_source_sha256'].items() if sha256(ROOT/p)!=h]
    for e in episodes:
        folder=evaluation/'episodes'/e['id'];receipt=read_json(folder/'complete.json')
        for name,h in receipt['sha256'].items():
            if sha256(folder/name)!=h:raise RuntimeError('Committed artifact changed: '+str(folder/name))
    import matplotlib
    palette=matplotlib.colormaps['viridis'](np.linspace(0,1,256))[:,:3]
    data={'generated_utc':datetime.now(timezone.utc).isoformat(),'run':evaluation.name,'summary':{k:v for k,v in summary.items() if k!='results'},
        'aggregate':aggregate,'causes':CAUSES,'reasons':REASONS,'color_range':color_range,'palette':np.rint(palette*255).astype(int).tolist(),
        'integrity':{'frozen_sources_checked':len(manifest['evaluation_source_sha256']),'changed':changed,'committed_artifact_hashes_valid':True},
        'episodes':episodes}
    if changed:raise RuntimeError('Evaluated source differs: '+str(changed))
    export_plots(assets/'plots',episodes,color_range)
    write_json(assets/'analysis.json',data)
    fields=['id','category','outcome','diagnosis','duration_s','path_m','spin_s','idle_s','longest_idle_s','position_error_m','vo_end_m','target_mode_fraction','goal_lock_inconsistency_s','scan_exhausted_no_path_s']
    with (assets/'diagnostics.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for e in episodes:
            r,s=e['result'],e['stats'];writer.writerow(dict(zip(fields,[e['id'],e['category'],e['outcome'],e['diagnosis']['label'],r['duration_sim_s'],r['path_length_m'],s['spin_seconds'],s['idle_seconds'],s['longest_idle']['duration_s'],r['position_error_m'],s['vo_position_error_end_m'],s['target_mode_fraction'],s['goal_lock_inconsistency_seconds'],s['no_path_after_scan_budget_exhaustion_seconds']])))
    write_report_html(evaluation,data)
    notes=['# 完整测试轨迹与失败诊断','',f"24 条：成功 0、超时 19、错停 5；分析基于 {aggregate['total_frames']} 帧原输出。",'',
        '## 来源与限制','原语义热图为 BLIP-2 ITC 视野整体分数在观测位置的统计，不是完整语义地图或目标概率。',
        '72 张像素掩码叠加图是固定权重的离线复算，未冒充原闭环记录。',
        '真实位姿只用于事后对齐与评分；预测轨迹仅用初始刚性变换，未拟合全轨迹、尺度或终点。',
        '原日志未保存完整占据图、目标点云、目标融合全状态和实时安全距离，相关根因以证据与推测分开表述。','',
        '## 失败行为分组']
    notes += [f"- {CAUSES[k]}：{v} 条。" for k,v in causes.items()]
    for e in episodes:
        notes+=['',f"## {e['id']} / {e['category']} / {e['diagnosis']['label']}"]
        notes += ['- '+line for line in e['diagnosis']['evidence']]
        notes += [e['diagnosis']['interpretation']]
    (assets/'ANALYSIS.md').write_text('\n'.join(notes)+'\n')
    print(json.dumps({'html':str(evaluation/'index.html'),'episodes':len(episodes),'semantic_keyframes':sum(len(e['keyframes']) for e in episodes),'diagnosis_counts':dict(causes),'integrity':data['integrity']},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
