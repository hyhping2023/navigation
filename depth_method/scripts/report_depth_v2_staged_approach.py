"""Actual ray-column native runs, with measured obstacle points and RGB alignment."""
import argparse,base64,gzip,html,json,os
from pathlib import Path
from report_depth_v2_full_height import ROOT,case_data,template_for_single_map,read,write,sha
from report_depth_v2_continuous_transit import motion_metrics
from add_ray_obstacle_overlay import label_cloud,enhance
from fix_cloud_view_orientation import embed_camera,replace_once


def ray_template(t):
    old="path([origin,end],'#8cb6ca44',1);for(const z of[])"
    new="""path([origin,end],'#8cb6ca44',1);const dz=end[2]-origin[2];let low=0,high=1;if(Math.abs(dz)>1e-14){const aa=(.04132135957479477-origin[2])/dz,bb=(1.035-origin[2])/dz;low=Math.max(0,Math.min(aa,bb));high=Math.min(1,Math.max(aa,bb))}else if(origin[2]<.04132135957479477||origin[2]>1.035)high=-1;if(high>low){const p=t=>origin.map((x,k)=>x+t*(end[k]-x));path([p(low),p(high)],'#63f3b9bb',1.5)}const ev=project(end);ctx.fillStyle=end[2]>=.04132135957479477&&end[2]<=1.035?'#ff6868':'#97a3ad';ctx.fillRect(ev[0]-2,ev[1]-2,4,4);for(const z of[])"""
    return replace_once(t,old,new)


def camera_template(t):
    # The shared template already contains the corrected orbit projection.
    assert 'h*.65-(v*st+p[2]*ct)*scale,v*ct-p[2]*st' in t
    pairs=[
        ("$('topView').onclick=()=>{az=0;tilt=Math.PI/2;drawCloud()}",
         "$('topView').onclick=()=>{leaveCameraView();az=0;tilt=Math.PI/2;drawCloud()}"),
        ("$('resetView').onclick=()=>{az=-.8;","$('resetView').onclick=()=>{leaveCameraView();az=-.8;"),
        ('<button id="resetView">复位视角</button>',
         '<label><input id="cameraView" type="checkbox">RGB相机同视角</label><label><input id="cameraBackground" type="checkbox" checked>叠加同帧RGB</label><button id="resetView">自由视角</button>'),
        ('<button id="topView">俯视</button>','<button id="topView">俯视（与2D图同向）</button>'),
        ('stats.cloudDraws++;',"stats.cloudDraws++;if($('cameraView').checked){drawCameraCloud(ctx,w,h);return}stats.cameraView=false;"),
        ('const path=(points,color,width=1,dash=[])=>','window.__cloudProjection=project;const path=(points,color,width=1,dash=[])=>'),
        ('for(let v=-3;v<=3;v+=.5)',"for(const [p,label,color]of[[[cx+.6,cy,0],'地图 +X','#ffbb83'],[[cx,cy+.6,0],'地图 +Y','#8fe6b7'],[[cx,cy,.6],'高度 +Z','#8fcbff']]){path([[cx,cy,0],p],color,2);const v=project(p);ctx.fillStyle=color;ctx.fillText(label,v[0]+4,v[1]-4)}for(let v=-3;v<=3;v+=.5)"),
        ("$('group').onchange=",(ROOT/'depth_method/report_assets/cloud_camera_view.js').read_text()+"\n$('group').onchange=")]
    for a,b in pairs:t=replace_once(t,a,b)
    t=t.replace("$('cloudStamp').textContent='RGB与点云同源 #'","$('cloudStamp').textContent=(f.tracked===false?'定位未建立：橙色为机体坐标候选终点，未融合地图。 ':'')+'RGB与点云同源 #'")
    return t


TIMELINE='''<script>
function drawMotion(){const r=window.__embeddedReview;if(!r?.data?.transit_trace)return;
const c=document.getElementById('motionTimeline'),b=c.getBoundingClientRect(),w=b.width,h=b.height,dpr=devicePixelRatio||1;c.width=w*dpr;c.height=h*dpr;const x=c.getContext('2d');x.scale(dpr,dpr);const rows=r.data.transit_trace,end=r.data.summary.sim_seconds;x.fillStyle='#eef2f5';x.fillRect(0,0,w,h);let last=null;
for(let i=0;i<rows.length;i++){const a=rows[i],next=rows[i+1]?.time_s??end;x.fillStyle=a.applied[0]>1e-9?'#62c79b':Math.abs(a.applied[1])>1e-9?'#e9ad55':'#aebcc8';x.fillRect(a.time_s/end*w,25,Math.max(1,(next-a.time_s)/end*w),55);if(a.time_s<=r.now+1e-8)last=a}
x.strokeStyle='#1875b1';x.beginPath();x.moveTo(r.now/end*w,10);x.lineTo(r.now/end*w,95);x.stroke();x.fillStyle='#324b5b';x.fillText('0 s',0,115);x.fillText(end.toFixed(1)+' s',w-60,115);document.getElementById('transitState').textContent=JSON.stringify(last,null,2)}
document.getElementById('motionTimeline').onclick=e=>{const r=window.__embeddedReview,b=e.currentTarget.getBoundingClientRect();r.seek((e.clientX-b.left)/b.width*r.data.summary.sim_seconds);drawMotion()};setInterval(drawMotion,300);window.__transitReview={draw:drawMotion};</script>'''


def build(root,run_name='run_v1'):
    run=root/run_name;completion=read(run/'completion_receipt.json');validation=read(run/'validation_final.json')
    assert completion['revision'] in ('rgbd-v2-staged-approach-dev-v1','rgbd-v2-staged-approach-dev-v2','rgbd-v2-staged-recovery-dev-v1','rgbd-v2-staged-recovery-dev-v2','rgbd-v2-staged-recovery-dev-v3','rgbd-v2-staged-recovery-dev-v4','rgbd-v2-staged-recovery-dev-v5','rgbd-v2-staged-recovery-dev-v6','rgbd-v2-staged-recovery-dev-v7','rgbd-v2-staged-recovery-dev-v8','rgbd-v2-staged-recovery-dev-v9','rgbd-v2-staged-recovery-dev-v10','rgbd-v2-staged-recovery-dev-v11','rgbd-v2-staged-recovery-dev-v12','rgbd-v2-staged-recovery-dev-v13','rgbd-v2-staged-recovery-dev-v14','rgbd-v2-staged-recovery-dev-v15','rgbd-v2-staged-recovery-dev-v16','rgbd-v2-staged-recovery-dev-v17','rgbd-v2-staged-recovery-dev-v18')
    datasets=[];receipts=[];manifest=[];comparisons=[]
    baseline=ROOT/('depth_method/outputs/depth_v2_staged_batch_20261105_v1/run_v1/native' if completion['revision'].startswith('rgbd-v2-staged-recovery-') else 'depth_method/outputs/depth_v2_ray_sync_20261104_v1/run_v1/native')
    if completion['revision']=='rgbd-v2-staged-recovery-dev-v2':
        baseline=ROOT/'depth_method/outputs/depth_v2_recovery_20261105_v1/run_v2/native'
    elif completion['revision']=='rgbd-v2-staged-recovery-dev-v3':
        baseline=ROOT/'depth_method/outputs/depth_v2_sink_recovery_20261105_v2/run_v3/native'
    elif completion['revision']=='rgbd-v2-staged-recovery-dev-v4':
        baseline=ROOT/'depth_method/outputs/depth_v2_sink_outer_20261105_v3/run_v2/native'
    elif completion['revision']=='rgbd-v2-staged-recovery-dev-v5':
        baseline=ROOT/'depth_method/outputs/depth_v2_sink_identity_20261105_v4/run_v4/native'
    elif completion['revision']=='rgbd-v2-staged-recovery-dev-v6':
        baseline=ROOT/'depth_method/outputs/depth_v2_sink_precision_20261105_v5/run_v2/native'
    elif completion['revision']=='rgbd-v2-staged-recovery-dev-v7':
        baseline=ROOT/'depth_method/outputs/depth_v2_sink_precision_20261105_v6/run_v1/native'
    elif completion['revision']=='rgbd-v2-staged-recovery-dev-v8':
        baseline=ROOT/'depth_method/outputs/depth_v2_sink_precision_20261105_v7/run_v2/native'
    elif completion['revision']=='rgbd-v2-staged-recovery-dev-v9':
        baseline=ROOT/'depth_method/outputs/depth_v2_sink_precision_20261105_v8/run_v1/native'
    elif completion['revision']=='rgbd-v2-staged-recovery-dev-v10':
        baseline=ROOT/'depth_method/outputs/depth_v2_sink_precision_20261106_v9/run_v3/native'
    elif completion['revision']=='rgbd-v2-staged-recovery-dev-v11':
        baseline=ROOT/'depth_method/outputs/depth_v2_sink_precision_20261106_v9/run_v3/native'
    elif completion['revision']=='rgbd-v2-staged-recovery-dev-v12':
        baseline=ROOT/'depth_method/outputs/depth_v2_sink_precision_20261106_v11/run_v2/native'
    elif completion['revision']=='rgbd-v2-staged-recovery-dev-v14':
        baseline=ROOT/'depth_method/outputs/depth_v2_sink_precision_20261106_v13/run_v2/native'
    elif completion['revision']=='rgbd-v2-staged-recovery-dev-v13':
        baseline=ROOT/'depth_method/outputs/depth_v2_sink_precision_20261106_v12/run_v2/native'
    for i,audit in enumerate(completion['cases']):
        data,movie,receipt=case_data(run,audit['case'],audit);s=data['summary'];folder=run/'native'/s['case']
        assert s['revision']==completion['revision']
        s.update(native_source_case=str(folder),full_volume_free_proof=False)
        receipt['obstacle_labels']=label_cloud(data,folder);receipt['same_frame_camera']=embed_camera(data,folder)
        rows=[json.loads(l) for l in (folder/'decisions.jsonl').open()]
        by_sequence={r['observation_sequence']:r for r in rows}
        for snapshot in data['snapshots']:
            r=by_sequence[snapshot['sequence']]
            staging=r.get('depth_v2',{}).get('staged_approach',{}).get('staging_goal_se2')
            if r['stage']==2 and staging is not None and snapshot.get('task') is not None:
                snapshot['task']['staging_pose_se2']=staging
        data['transit_trace']=[dict(time_s=r['observation_time_s'],stage=r['stage'],status=r['status'],
            applied=r['receiver_applied_vw'],requested=r['command_vw'],checker_reason=r.get('checker_reason'),
            localization=r.get('stage2_localization_view_prediction'),
            current_frame_localization=r.get('stage2_current_frame_view_prediction'),
            route_reason=(r.get('stage2_route') or {}).get('reason'),
            task=r.get('task_navigation'),goal_category=r.get('goal_category'),leg=r.get('leg'),
            transit=r.get('depth_v2',{}).get('continuous_transit'),staged=r.get('depth_v2',{}).get('staged_approach'),blocker=r.get('blocking_volume'),target_association=r.get('stage2_target_association'),semantic_search=r.get('stage2_semantic_search'),close_view_extent=r.get('depth_v2',{}).get('close_view_extent'),current_support_geometry=r.get('current_support_geometry'),docking_candidate_assessment=r.get('docking_candidate_assessment'),task_intent=r.get('depth_v2',{}).get('task_intent'),precision_goal_reference=r.get('depth_v2',{}).get('precision_goal_reference')) for r in rows]
        for item in data['transit_trace']:
            if item['stage']==3 and item['staged']:
                item['staged']=dict(item['staged'],staging_gap_and_heading_fields_scope='recorded_at_stage2_handover_not_current_clearance')
        events=[]
        for row in data['transit_trace']:
            previous=events[-1] if events else None
            kind='forward' if row['applied'][0]>1e-9 else 'turn' if abs(row['applied'][1])>1e-9 else 'zero'
            key=(row['stage'],row['status'],kind,row['checker_reason'],row['route_reason'])
            if previous is None or tuple(previous['key'])!=key:events.append(dict(start_s=row['time_s'],end_s=row['time_s'],key=key))
            else:previous['end_s']=row['time_s']
        write(root/(s['case']+'_stop_timeline.json'),events)
        data['stop_events']=events;data['motion_metrics']=motion_metrics(folder)
        datasets.append((data,movie));receipts.append(receipt)
        manifest.append(dict(index=i,name=s['case'],strict=s['strict'],practical=s['practical'],collision=s['contacts'],outcome=s['outcome'],sim_seconds=s['sim_seconds'],frames=s['frames']))
        comparisons.append(dict(case=s['case'],
            old=motion_metrics(baseline/s['case']) if (baseline/s['case']/'result.json').exists() else None,
            new=data['motion_metrics'],summary=s))
    body=[]
    for c in comparisons:
        for label,r in [('旧候选实测',c['old']),('本轮候选实测',c['new'])]:
            if r is None:continue
            vals=[c['case'],label,r['outcome'],r['strict'],r['practical'],r['collisions'],f"{r['sim_seconds']:.1f}",r['committed_subgoals'],r['forward_segments'],f"{r['forward_segment_median_s']:.2f}"]
            body.append('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in vals)+'</tr>')
    summary='''<section class="card"><h2>目标锁定与预停靠交接</h2><p>目标身份确认独立于停靠位占据检查。阶段二沿当前认证路线快速到达前缘约50厘米预停靠位；交接须停稳并通过实际转向扫掠。阶段三先采集至少3个不同深度来源、跨度0.3秒，再以原0.03米/秒和0.2弧度/秒上限做精调。冰箱接近使用实测突出支撑外沿；其余目标保留原有限支撑面关联。近场观测持续更新同一5厘米完整高度射线图，没有声称新增更细分辨率地图。</p><h2>本轮真实闭环结果</h2><p>完整高度41.321～1035毫米，每个5厘米XY格构成一个长方体：有效深度射线与其正长度相交，且终点在格外，提供自由证据；高度区间内任何有效在期障碍终点否决该列。下界以下的地板不抬高，上界以上的点不投影，终点后方不延伸自由。绿色是当前射线规划规则，不能解释为整列体积已完全测空。</p><p>保留完整矩形、4厘米水平余量、当前定位支持、全部提前制动、最长0.6米连续子目标、无倒车和原12厘米评分。固定起点证书由设置端重验，不随机器人移动。每个列出的案例各一次120秒总预算，连续转移包含前置任务；使用真实SAM3.1，Isaac同步推理暂停物理。本轮不是实机或实时控制验收。</p><p>工程测试：'''+str(completion['engineering_passed'])+'/'+str(completion['engineering_tests'])+' 通过，失败 '+str(completion['engineering_failed'])+' 项；本轮仅按明确授权通过同步功能启动门，实时验收仍未通过。来源核验：'+str(validation['passed'])+'；全部非零指令及提前制动因果回放：'+str(completion['all_safety_replays_passed'])+'''。控制时序的独立诊断见<a href="../depth_v2_ray_native_20261104_v1/Timing_Diagnosis.html">此前时序失败与诊断</a>，不与同步仿真成绩混算。</p><div style="overflow:auto"><table style="border-spacing:12px"><thead><tr><th>用例</th><th>候选</th><th>终态</th><th>严格</th><th>实用</th><th>碰撞</th><th>仿真秒</th><th>子目标数</th><th>前进段数</th><th>段中位秒</th></tr></thead><tbody>'''+''.join(body)+'''</tbody></table></div><p>新旧轨迹与观测不同，仅作已知开发起点对照；原失败及评分均保留。</p></section><section class="card"><h2>实际执行与停车原因</h2><canvas id="motionTimeline" style="width:100%;height:130px"></canvas><pre id="transitState" style="max-height:320px;overflow:auto;white-space:pre-wrap"></pre><p>绿：前进；橙：转向；灰：零速度。点击时间线同步视频、点云及地图。状态字段来自当时决策日志；不把零速度自动认定为故障。</p></section>'''
    timing=ROOT/'depth_method/outputs/depth_v2_ray_native_20261104_v1/Timing_Diagnosis.html'
    summary=summary.replace('../depth_v2_ray_native_20261104_v1/Timing_Diagnosis.html',os.path.relpath(timing,root))
    if completion['revision'].endswith('-v2'):
        summary=summary.replace('<h2>本轮真实闭环结果</h2>',
            '<p>v2修订：同一外沿须由至少3次一致实测确认，参考最多保留15秒，并继续受原2.5厘米相对位姿误差预算约束。短暂遮挡不会立刻把外沿替换为更靠里的门板；保留原来源时刻，不续期语义确认、不写入自由地图，每条动作仍检查当前地图。</p><h2>本轮真实闭环结果</h2>')
    t=template_for_single_map()
    if completion['revision'] in ('rgbd-v2-staged-recovery-dev-v4','rgbd-v2-staged-recovery-dev-v5','rgbd-v2-staged-recovery-dev-v6','rgbd-v2-staged-recovery-dev-v7','rgbd-v2-staged-recovery-dev-v8','rgbd-v2-staged-recovery-dev-v9','rgbd-v2-staged-recovery-dev-v10','rgbd-v2-staged-recovery-dev-v11','rgbd-v2-staged-recovery-dev-v12','rgbd-v2-staged-recovery-dev-v13','rgbd-v2-staged-recovery-dev-v14','rgbd-v2-staged-recovery-dev-v15','rgbd-v2-staged-recovery-dev-v16','rgbd-v2-staged-recovery-dev-v17','rgbd-v2-staged-recovery-dev-v18'):
        summary=summary.replace('冰箱接近使用实测突出支撑外沿；其余目标保留原有限支撑面关联。',
            '冰箱与水槽接近使用实测突出支撑外沿；语义过期时使用原有界转向补看。')
        t=t.replace('橙色：当前任务目标；青色：支撑面。',
            '橙色：当前任务目标；青色：支撑面；紫色：独立水龙头观测，仅供已知水槽关联，不是新目标。')
        t=t.replace("sem.counts.surface_masks:'当前时刻尚未运行 SAM3'",
            "sem.counts.surface_masks+' / 独立部件 '+(sem.counts.identity_landmarks||0):'当前时刻尚未运行 SAM3'")
    if completion['revision']=='rgbd-v2-staged-recovery-dev-v5':
        summary+='<section class="card"><h2>v5近场几何修正</h2><p>稳定外沿不被单帧变化覆盖，新外沿须至少3次一致观测。左右边界完整可见的近距离水槽深度，经3个来源、至少0.3秒确认后修正切向停靠中心，最多10厘米；保留各自锚点、原来源时刻、15秒及2.5厘米位姿预算。局部控制横向容差2.5厘米、朝向0.006弧度，原评分与速度上限不变；几何修正不更新语义身份或自由地图。</p></section>'
    if completion['revision']=='rgbd-v2-staged-recovery-dev-v6':
        summary+='<section class="card"><h2>v6连续任务交接</h2><p>继承v5稳定外沿与三来源近场中心。只传入任务指令中的下一类别，前置停靠使用原有17厘米候选，纵向容差8毫米；后续最终目标恢复原停距。各类别精调参数在任务切换时恢复并重新应用，原速度、评分、地图和全部运动门保持。停靠余量是目标选择，后续转向仍须实时通过当前地图认证，不代表预先获得转向权限。</p></section>'
    if completion['revision']=='rgbd-v2-staged-recovery-dev-v7':
        summary+='<section class="card"><h2>v7转出空间随地图认证</h2><p>前置任务在0.12～0.27米有界停距中，选择当前完整高度地图允许至少一个90度转向的最近居中候选。最多15个候选，转向中点先筛选，完整扫掠认证；普通终点空闲不等于可转出。此为同图目标提案，后续每条实际指令仍执行原定位、租约和全部提前制动，地图规则与评分保持。</p></section>'
    if completion['revision']=='rgbd-v2-staged-recovery-dev-v8':
        summary+='<section class="card"><h2>v8先确认中心，再精调接近</h2><p>水槽进入精调后先取得三个合格近场中心来源。必要时只沿认证前缀低速观察接近到约40厘米；中心确认后才进入最终接近。已知中心过期时停下重测，原外沿可独立关联新测量，禁止回退到较差的旧中心继续走。精调朝向误差不超过0.08弧度才前进，期望纠偏角最多0.65弧度；实际角速度、线速度与全部原生运动门不变。前置目标继续按当前地图完整转向扫掠选择停靠点。</p></section>'
    if completion['revision']=='rgbd-v2-staged-recovery-dev-v9':
        summary+='<section class="card"><h2>v9同帧部件与身份续接</h2><p>水槽每次同一图像嵌入同时运行原盆体与水龙头提示，唯一可配对结果优先并仍经当前深度关联；没有配对时保留原主目标。此前已确认水槽的当前水龙头可与三来源合格外沿关联，最多沿原15秒/2.5厘米预算保留；只续接身份，不续期外沿、精确中心或自由图。新中心仍需当前0.6秒外沿和三个实际盆体来源，阶段三速度、45秒截止、无倒车和全部运动门保持。</p></section>'
    if completion['revision'] in ('rgbd-v2-staged-recovery-dev-v10','rgbd-v2-staged-recovery-dev-v11','rgbd-v2-staged-recovery-dev-v12','rgbd-v2-staged-recovery-dev-v13','rgbd-v2-staged-recovery-dev-v14','rgbd-v2-staged-recovery-dev-v15','rgbd-v2-staged-recovery-dev-v16','rgbd-v2-staged-recovery-dev-v17','rgbd-v2-staged-recovery-dev-v18'):
        summary+='<section class="card"><h2>v10合格停靠参考</h2><p>首次近场目标仍需原15秒内的三来源中心及合格外沿。选定的目标随SLAM锚点修正，在原2.5厘米位姿预算内最多保留原测量45秒，匹配原45秒精调窗口；不刷新测量时间或自由空间。小幅拟合变化不再逐帧改变停靠点与朝向；新障碍、未知、明显几何变化或预算超限立即否决并停稳重选。前置停靠完成前额外检查实际到达姿态的90度转向，原速度、评分、无倒车和每条原生运动门保持。旧15秒修订独立保留，属于新的保留期实验。</p></section>'
    t=t.replace('深度 V2 · 完整高度单图闭环','深度 V2 · 目标锁定与分阶段接近')
    t=t.replace('DEPTH V2 / FULL HEIGHT / TWO NATIVE REGRESSIONS',f'DEPTH V2 / STAGED APPROACH / {len(manifest)} NATIVE RUNS')
    t=t.replace('本轮两次新Isaac仿真',f'本页{len(manifest)}次新Isaac仿真')
    groups=[('door_cold_start','门口'),('station_transfer_continuous_session','连续转移'),
            ('desk_random_cold_start','桌区'),('workarea_random_cold_start','操作区')]
    options=''.join(f'<option value="{prefix}">{label} · {sum(m["name"].startswith(prefix) for m in manifest)} 例</option>'
                   for prefix,label in groups if any(m['name'].startswith(prefix) for m in manifest))
    t=t.replace('<option value="door_cold_start">门口05</option><option value="station_transfer_continuous_session">连续转移01</option>',options)
    t=t.replace('完整高度单图 · 两个旧失败案例复测',f'目标锁定修复与分阶段接近 · {len(manifest)}例同步验证')
    t=t.replace('rgbd-v2-full-height-single-map-dev-v1',completion['revision'])
    t=t.replace('绿色：完整高度已证自由','绿色：实测射线穿过且无在期障碍终点')
    t=t.replace('一条射线穿过不等于整列自由。单图来自完整像素计算，点云显示抽样不影响规划。','实测射线正长度穿过提供自由证据，区间内障碍终点优先否决；不是整列体积全空证明。单图来自完整像素计算，点云显示抽样不影响全像素规划。')
    t=camera_template(enhance(ray_template(t)))
    t=t.replace('task.object_center_xyz,task.docking_pose_se2,task.planning_waypoint_se2',
                'task.object_center_xyz,task.docking_pose_se2,task.staging_pose_se2,task.planning_waypoint_se2')
    t=t.replace("[task.planning_waypoint_se2,'W 子目标',",
                "[task.staging_pose_se2,'S 预停靠','#f06c9b'],[task.planning_waypoint_se2,'W 子目标',")
    t=t.replace('ctx.arc(px(p),py(p),4,0,7)',"ctx.arc(px(p),py(p),label[0]==='S'?8:4,0,7)")
    t=t.replace('ctx.fillText(label,px(p)+7,py(p)-6)',"ctx.fillText(label,px(p)+7,py(p)-(label[0]==='S'?20:6))")
    t=t.replace('ctx.arc(v[0],v[1],4,0,7)',"ctx.arc(v[0],v[1],label[0]==='S'?8:4,0,7)")
    t=t.replace('ctx.fillText(label,v[0]+7,v[1]-5)',"ctx.fillText(label,v[0]+7,v[1]-(label[0]==='S'?20:5))")
    marker="if(task.staging_pose_se2){const p=task.staging_pose_se2;ctx.strokeStyle='#f06c9b';ctx.lineWidth=2;ctx.beginPath();ctx.arc(px(p),py(p),8,0,7);ctx.stroke();ctx.fillStyle='#f06c9b';ctx.font='12px system-ui';ctx.fillText('S 预停靠',px(p)+10,py(p)-20)}"
    t=replace_once(t,"ctx.restore();ctx.fillStyle='#344d60'","ctx.restore();"+marker+"ctx.fillStyle='#344d60'")
    t=t.replace('<p id="baseCount" class="muted"></p>',
                '<p id="baseCount" class="muted"></p><p>O：目标物；S：阶段二预停靠位；P：最终停靠位；W：当前执行子目标。S使用当帧已记录的估计，进入阶段三后不再显示。</p>')
    t=t.replace('<section class="card"><div class="toolbar"><label>分组 ',summary+'<section class="card"><div class="toolbar"><label>分组 ')
    note=root/'findings.html'
    if note.exists():
        findings=note.read_text()
        if '__TRANSFER_OVERVIEW__' in findings:
            overview=run/'native/station_transfer_continuous_session_01/terminal_external_eval_only.png'
            findings=findings.replace('__TRANSFER_OVERVIEW__','data:image/png;base64,'+base64.b64encode(overview.read_bytes()).decode())
            write(root/'terminal_overview_embedding.json',dict(source=str(overview),sha256=sha(overview),
                created_after_navigation_and_scoring=True,policy_input=False))
        t=t.replace(summary,summary+findings)
    t=t.replace('</body>',TIMELINE+'</body>');before,after=t.split('__PAYLOADS__')
    output=root/'Staged_Approach_Report.html'
    with output.with_suffix('.partial').open('w') as f:
        f.write(before)
        for i,(data,movie) in enumerate(datasets):
            packed=gzip.compress(json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode(),mtime=0)
            f.write(f'<script type="application/octet-stream" id="payload-{i}">'+base64.b64encode(packed).decode()+'</script>\n')
            f.write(f'<script type="application/octet-stream" id="video-{i}">'+movie+'</script>\n')
        f.write(after.replace('__MANIFEST__',json.dumps(manifest,ensure_ascii=False)))
    output.with_suffix('.partial').replace(output)
    write(root/'comparison.json',comparisons)
    write(root/'embedded_report_receipt.json',dict(output=str(output),sha256=sha(output),bytes=output.stat().st_size,cases=manifest,sources=receipts,external_assets_required=False,cloud_sampling_affects_planner=False))
    print(json.dumps(dict(report=str(output),cases=len(manifest),bytes=output.stat().st_size)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True,type=Path);p.add_argument('--run',default='run_v1');a=p.parse_args();build(a.root.resolve(),a.run)
