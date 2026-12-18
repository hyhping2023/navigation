"""Offline continuous-transit review with full native media and causal maps."""
import argparse
import base64
import gzip
import hashlib
import html
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'depth_method/scripts'),str(ROOT/'depth_method'),str(ROOT/'our_method')]
from report_depth_v2_native import build as native_report
from build_depth_v2_full36_embedded import measured_clouds,presentation_clock,sha
from report_depth_v2_surface_slices import presentation_fixes
from experiment_depth_v2_surface_slices import filtered_depth
from rgbd_v2.plane_navigation import TwoPlaneMap


def read(p):return json.loads(p.read_text())


def terminal_diagnostic(folder):
    """Post-execution, current-robot-relative evaluation; never policy input."""
    rows=[json.loads(line) for line in (folder/'decisions.jsonl').open()]
    row=rows[-1];goal=row.get('measured_goal_se2')
    if goal is None:return dict(available=False)
    pose=np.asarray(row['estimated_pose_se2']);goal=np.asarray(goal)
    states=np.load(folder/'states_eval_only.npy',allow_pickle=False)
    state=states[int(np.argmin(abs(states[:,0]-row['observation_time_s'])))];yaw=state[4]
    delta_yaw=yaw-pose[2];c,s=np.cos(delta_yaw),np.sin(delta_yaw)
    relative=np.array([[c,-s],[s,c]])@(goal[:2]-pose[:2])
    score=read(folder/'scoring_eval_only.json');reference=np.asarray(score['reference_xy'])
    tangent=np.array([-np.sin(score['reference_yaw']),np.cos(score['reference_yaw'])])
    implied=state[1:3]+relative
    target_offset=float((implied-reference)@tangent)
    robot_to_goal=float(-relative@tangent)
    forward=np.array([np.cos(goal[2]),np.sin(goal[2])]);left=np.array([-forward[1],forward[0]])
    development=read(folder/'derived_config.json')['development']
    config=dict(development['close_approach'])
    precision=development.get('stage2_navigation',{}).get('depth_v2',{}).get('staged_approach',{}).get('close_precision',{})
    if precision.get('enabled',False) and row.get('goal_category') in precision['categories']:
        config['lateral_tolerance_m']=precision['lateral_tolerance_m']
    return dict(available=True,only_used_after_policy_execution=True,
        registration='terminal robot relative transform, not global SLAM correction or target ground truth',
        state_time_difference_s=float(abs(state[0]-row['observation_time_s'])),
        target_relative_tangent_offset_m=target_offset,robot_to_measured_goal_tangent_m=robot_to_goal,
        sum_terminal_tangent_error_m=target_offset+robot_to_goal,
        original_scored_lateral_error_m=score['GT_lateral_error_m'],
        measured_goal_lateral_remaining_m=float((goal[:2]-pose[:2])@left),
        measured_goal_longitudinal_remaining_m=float((goal[:2]-pose[:2])@forward),
        unchanged_internal_lateral_tolerance_m=config['lateral_tolerance_m'],
        target_source_age_s=row['observation_time_s']-row['measured_target']['time_s'])


def motion_metrics(folder):
    rows=[json.loads(line) for line in (folder/'decisions.jsonl').open()]
    seconds=dict(forward=0.,turn=0.,zero=0.,small_turn=0.)
    segments=[];duration=0.;previous=None;active=set();statuses={};refs=set();commit_sources=[]
    for i,row in enumerate(rows):
        dt=rows[i+1]['observation_time_s']-row['observation_time_s'] if i+1<len(rows) else 0.
        if row['stage']!=2:
            if duration:segments.append(duration);duration=0.
            previous=None;continue
        v,w=row['receiver_applied_vw']
        kind='forward' if v>1e-9 else 'turn' if abs(w)>1e-9 else 'zero'
        seconds[kind]+=dt
        if kind=='turn' and abs(w)<=.08:seconds['small_turn']+=dt
        if kind=='forward':duration+=dt
        elif previous=='forward':segments.append(duration);duration=0.
        previous=kind
        transit=row.get('depth_v2',{}).get('continuous_transit',{})
        if transit.get('active') and transit['identifier'] not in active:
            active.add(transit['identifier'])
            commit_sources.append(dict(identifier=transit['identifier'],time_s=row['observation_time_s'],
                route_reason=(row.get('stage2_route') or {}).get('reason'),
                committed_distance_m=transit['committed_distance_m']))
        status=transit.get('status','disabled');statuses[status]=statuses.get(status,0)+1
        route=row['stage2_route']
        if route and route.get('planning_reference_time_s') is not None:refs.add(route['planning_reference_time_s'])
    if duration:segments.append(duration)
    result=read(folder/'result.json');score=read(folder/'scoring_eval_only.json')
    return dict(outcome=result['outcome'],strict=score['strict_success'],practical=score['practical_success'],
        collisions=int(bool(result['contacts']) or result['outcome']=='collision'),sim_seconds=result['sim_seconds'],
        wall_seconds=result['wall_seconds'],frames=result['frames'],semantic_calls=result['semantic_calls'],
        stage2_seconds=seconds,forward_segments=len(segments),
        forward_segment_median_s=float(np.median(segments)) if segments else 0.,
        forward_segment_max_s=max(segments,default=0.),committed_subgoals=len(active),
        committed_subgoal_sources=commit_sources,
        transit_status_frames=statuses,distinct_planning_reference_times=len(refs),
        decisions_sha256=sha(folder/'decisions.jsonl'),terminal_diagnostic=terminal_diagnostic(folder))


def summary_section(root,cases):
    baseline=ROOT/'depth_method/outputs/depth_v2_surface_slices_20261103_v1/run_v1/native'
    comparisons=[];lines=[];terminal_lines=[]
    for case in cases:
        s=case['summary'];old=motion_metrics(baseline/s['case']);new=motion_metrics(root/s['run']/'native'/s['case'])
        comparisons.append(dict(run=s['run'],case=s['case'],old=old,new=new))
        diagnostic=new['terminal_diagnostic']
        if diagnostic['available']:
            values=[s['case'],s['run'],
                f"{diagnostic['measured_goal_lateral_remaining_m']*100:.2f}",
                f"{diagnostic['target_relative_tangent_offset_m']*100:.2f}",
                f"{diagnostic['original_scored_lateral_error_m']*100:.2f}"]
            terminal_lines.append('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in values)+'</tr>')
        for label,r in [('旧表面切片版',old),(s['revision']+' ('+s['run']+')',new)]:
            values=[s['case'],label,r['outcome'],'通过' if r['strict'] else '未通过','通过' if r['practical'] else '未通过',
                f"{r['sim_seconds']:.1f}",r['collisions'],f"{r['stage2_seconds']['forward']:.1f}",
                f"{r['stage2_seconds']['turn']:.1f}",r['forward_segments'],
                f"{r['forward_segment_median_s']:.2f}",f"{r['forward_segment_max_s']:.2f}",r['semantic_calls']]
            lines.append('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in values)+'</tr>')
    (root/'motion_comparison.json').write_text(json.dumps(dict(scope='known_start_development_not_paired_sensor_inputs',
        same_initial_conditions=True,original_scores_retained=True,comparisons=comparisons),ensure_ascii=False,indent=2)+'\n')
    headers=['用例','修订','终态','严格','实用','结束 s','碰撞','前进 s','转向 s','前进段数','段中位 s','最长段 s','SAM 次数']
    return '''<section class="card"><h2>调整方案：锁定子目标，连续执行，到点观察</h2>
<p>当前连续表面切片地图保持。只从已规划直线路段取最长0.6米的固定子目标，普通新帧不重新选路；0.3米前视修正行进方向。小于约6.9°的初始偏角先尝试认证前进弧线，较大偏角仍先转向。</p>
<p>每个实际动作继续检查当前定位支持、双层车体扫掠、原生租约及所有提前制动。新障碍、定位失败、图修正、目标明显变化或偏离路线会中断。路线记忆不授予未来开环执行权限。</p>
<p>到子目标后停稳，至少3个不同来源且跨度0.2秒，再交给任务层。行进时SAM最长2秒一次，目标近0.35米内恢复原频率，到点请求新观测。原始深度、定位与局部地图仍持续更新；没有将每帧观测丢弃，也没有延长旧证据时间。</p>
<p>阶段二0.12m/s、阶段三0.03m/s／0.20rad/s、原12厘米评分、无倒车、固定起点证书及130／650毫米切面保持。当前仍为同步仿真，尚未拆出独立实时行驶进程或全局重建后台线程。</p>
<p>本轮两个旧起点在v1、v2各运行一次，共4段原生视频。v2增加受阻前已认证直线前缀的连续执行，两份冻结修订分别评分；上方成功统计仅对应最新v2。不是4个独立留出任务。</p>
<h2>同旧初态的原生开发对照</h2><div style="overflow:auto"><table style="min-width:1000px;text-align:left;border-spacing:10px"><thead><tr>'''+''.join('<th>'+h+'</th>' for h in headers)+'''</tr></thead><tbody>'''+''.join(lines)+'''</tbody></table></div>
<p>时长按相邻观测时间积分接收端速度指令；“前进段”指连续前进指令区间，并非独立电机停稳计数。新旧轨迹和观测不同，各例一次，不是稳定性能或留出集成绩。全部失败、原评分和不同修订分别保留。</p>
<h2>末端误差：事后诊断，不改变评分</h2><div style="overflow:auto"><table style="border-spacing:10px"><thead><tr><th>用例</th><th>修订</th><th>测得目标剩余横向 cm</th><th>目标相对估计切向偏差 cm</th><th>原评分横向误差 cm</th></tr></thead><tbody>'''+''.join(terminal_lines)+'''</tbody></table></div>
<p>原内部到达横向容差为8厘米，与目标相对几何估计偏差叠加后，可能通过内部停车确认而未过外部严格评分。表中目标偏差仅在执行结束后，用最后机器人位姿对齐当前相对目标估计；包含语义几何及相对定位误差，不能据此单独归因于SAM，也未将评估真值送回控制器。</p></section>
<section class="card"><h2>本例阶段二执行时间线</h2><canvas id="motionTimeline" style="width:100%;height:160px"></canvas><pre id="transitState" style="white-space:pre-wrap"></pre><p>绿：前进；橙：原地转向；灰：零速度指令；蓝线：当前查看时刻。点击时间线可同步视频和地图。</p></section>'''


def build(root):
    native_report(root)
    original=(root/'Two_Plane_SAM3_Native_Report.html').read_text()
    cases,_=json.JSONDecoder().raw_decode(original.split('<script>const DATA=',1)[1])
    if any('error' in c for c in cases):raise ValueError('Infrastructure failure requires explicit report handling')
    template=(ROOT/'depth_method/report_assets/full36_embedded.html').read_text()
    latest_run=max((c['summary']['run'] for c in cases),key=lambda s:int(s.removeprefix('run_v')))
    template=template.replace('36 / 36','—').replace('12 / 36','—').replace('2 / 36','—')
    template=template.replace('原评分严格通过','最新v2 · 原严格评分').replace('原评分实用通过','最新v2 · 原实用评分').replace('独立碰撞评估命中','最新v2 · 独立碰撞评估')
    old_counts="const count=MANIFEST.length;$('total').textContent=count+' / '+count;$('strict').textContent=MANIFEST.filter(m=>m.strict).length+' / '+count;$('practical').textContent=MANIFEST.filter(m=>m.practical).length+' / '+count;$('collisions').textContent=MANIFEST.filter(m=>m.collision).length+' / '+count;"
    new_counts="const transitAllCount=MANIFEST.length,transitLatestCases=MANIFEST.filter(m=>m.run==="+json.dumps(latest_run)+"),transitLatestCount=transitLatestCases.length;$('total').textContent=transitAllCount+' / '+transitAllCount;$('strict').textContent=transitLatestCases.filter(m=>m.strict).length+' / '+transitLatestCount;$('practical').textContent=transitLatestCases.filter(m=>m.practical).length+' / '+transitLatestCount;$('collisions').textContent=transitLatestCases.filter(m=>m.collision).length+' / '+transitLatestCount;"
    assert old_counts in template
    template=template.replace(old_counts,new_counts)
    for old,new in [('深度 V2 · 36 例视频与切片点云','深度 V2 · 连续子目标执行'),
        ('36 例导航 · 视频与双高度切片点云','连续子目标执行 · 视频、点云与速度时间线'),
        ('DEPTH V2 / ORIGINAL 36 CASES / OFFLINE REVIEW','DEPTH V2 / COMMITTED TRANSIT / NATIVE REVIEW'),
        ('独立候选 rgbd-v2-two-plane-native-dev-v6','连续子目标独立实验：v1 与补齐受阻前缀的 v2'),
        ('Isaac 仿真数据 · 无新增导航执行。','Isaac 仿真数据 · 本轮原生结果；报告导出本身不增加导航执行。'),
        ('<option value="door_cold_start">门口 · 12 例</option><option value="station_transfer_continuous_session">连续转移 · 12 例</option><option value="desk_random_cold_start">课桌 · 6 例</option><option value="workarea_random_cold_start">操作区 · 6 例</option>',
         '<option value="door_cold_start">门口旧起点</option><option value="workarea_random_cold_start">操作区旧起点</option>')]:template=template.replace(old,new)
    template=template.replace('<section class="card"><div class="toolbar"><label>分组 ',summary_section(root,cases)+'<section class="card"><div class="toolbar"><label>分组 ')
    template=template.replace('<label><input id="rays"','<label><input id="surfaceCuts" type="checkbox" checked>点云来源帧的障碍切线</label><label><input id="rays"')
    overlay="""if($('surfaceCuts').checked&&latestCloud?.cuts){const g=data.clouds.graphs[String(snapshot.sequence)],p=sourcePose(latestCloud,g),c=Math.cos(p[2]),s=Math.sin(p[2]);latestCloud.cuts.forEach((layer,k)=>{const z=k?.65:.13;for(const seg of layer)path(seg.map(q=>[p[0]+c*q[0]-s*q[1],p[1]+s*q[0]+c*q[1],z]),k?'#ffb1e8':'#ffe17a',2)})}
 """
    template=template.replace('const c=Math.cos(q[2]),s=Math.sin(q[2]),bodypoint',overlay+'const c=Math.cos(q[2]),s=Math.sin(q[2]),bodypoint')
    template=template.replace("['cloudMode','planes','planeMap','rays','heightColor']","['cloudMode','planes','planeMap','rays','heightColor','surfaceCuts']")
    template=template.replace('以上均仅影响显示。','以上均仅影响显示。黄色／粉色短线为该来源帧连续表面的插值交线，不是新增测量点。')
    extra='''<script>function drawTransit(){const r=window.__embeddedReview;if(!r?.data?.transit_trace)return;const c=document.getElementById('motionTimeline'),rect=c.getBoundingClientRect(),w=rect.width,h=rect.height,dpr=devicePixelRatio||1;c.width=w*dpr;c.height=h*dpr;const x=c.getContext('2d');x.scale(dpr,dpr);const rows=r.data.transit_trace,end=r.data.summary.sim_seconds;x.fillStyle='#eef2f5';x.fillRect(0,0,w,h);let last=null;for(let i=0;i<rows.length;i++){const a=rows[i],next=rows[i+1]?.time_s??end;if(a.stage===2){x.fillStyle=a.applied[0]>1e-9?'#62c79b':Math.abs(a.applied[1])>1e-9?'#e9ad55':'#aebcc8';x.fillRect(a.time_s/end*w,30,Math.max(1,(next-a.time_s)/end*w),70)}if(a.time_s<=r.now+1e-8)last=a}x.strokeStyle='#1875b1';x.lineWidth=2;x.beginPath();x.moveTo(r.now/end*w,15);x.lineTo(r.now/end*w,120);x.stroke();x.fillStyle='#324b5b';x.fillText('0 s',0,145);x.fillText(end.toFixed(1)+' s',w-60,145);document.getElementById('transitState').textContent=JSON.stringify(last,null,2)}document.getElementById('motionTimeline').onclick=e=>{const r=window.__embeddedReview,b=e.currentTarget.getBoundingClientRect();r.seek((e.clientX-b.left)/b.width*r.data.summary.sim_seconds);drawTransit()};setInterval(drawTransit,300);window.__transitReview={draw:drawTransit};</script>'''
    template=template.replace('</body>',extra+'</body>')
    template=presentation_fixes(template)
    before,after=template.split('__PAYLOADS__');manifest=[];receipts=[];output=root/'Continuous_Transit_Report.html'
    with output.with_suffix('.partial').open('w') as stream:
        stream.write(before)
        for i,data in enumerate(cases):
            s=data['summary'];folder=root/s['run']/'native'/s['case'];video=data.pop('video').split(',',1)[1]
            clouds,receipt=measured_clouds(folder,data['snapshots']);config=read(folder/'derived_config.json');grid=TwoPlaneMap(config)
            for frame in clouds['frames']:
                depth=filtered_depth(folder/'depth_f32'/f"{frame['sequence']:06d}.npy",config)
                depth[~np.isfinite(depth)|(depth<config['camera']['depth_min_m'])|(depth>config['camera']['depth_max_m'])]=0
                grid._local_intersections(depth,frame['sequence'],frame['time_s'])
                frame['cuts']=[np.round(v,4).tolist() for v in grid._surface_last_segments]
            rows=[json.loads(l) for l in (folder/'decisions.jsonl').open()]
            data['transit_trace']=[dict(time_s=r['observation_time_s'],stage=r['stage'],status=r['status'],
                applied=r['receiver_applied_vw'],requested=r['command_vw'],
                transit=r.get('depth_v2',{}).get('continuous_transit')) for r in rows]
            data['clouds']=clouds;s['final_scoring_eval_only']=read(folder/'scoring_eval_only.json');data=presentation_clock(data,folder)
            packed=gzip.compress(json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode(),mtime=0)
            stream.write(f'<script type="application/octet-stream" id="payload-{i}">'+base64.b64encode(packed).decode()+'</script>\n')
            stream.write(f'<script type="application/octet-stream" id="video-{i}">'+video+'</script>\n')
            manifest.append(dict(index=i,name=s['case']+' · '+s['run'],run=s['run'],revision=s['revision'],strict=s['strict'],practical=s['practical'],collision=s['contacts'],outcome=s['outcome'],sim_seconds=s['sim_seconds'],frames=s['frames']))
            receipts.append(dict(case=s['case'],run=s['run'],video_sha256=hashlib.sha256(base64.b64decode(video)).hexdigest(),**receipt))
        stream.write(after.replace('__MANIFEST__',json.dumps(manifest,ensure_ascii=False)))
    output.with_suffix('.partial').replace(output)
    (root/'embedded_report_receipt.json').write_text(json.dumps(dict(output=str(output),sha256=sha(output),
        bytes=output.stat().st_size,cases=manifest,sources=receipts,cloud_sampling_affects_planner=False,
        external_assets_required=False),ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(output=str(output),cases=len(cases),bytes=output.stat().st_size)),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True)
    build(parser.parse_args().root.resolve())
