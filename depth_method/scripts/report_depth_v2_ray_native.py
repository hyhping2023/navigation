"""Actual ray-column native runs, with measured obstacle points and RGB alignment."""
import argparse,base64,gzip,html,json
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
    return t


TIMELINE='''<script>
function drawMotion(){const r=window.__embeddedReview;if(!r?.data?.transit_trace)return;
const c=document.getElementById('motionTimeline'),b=c.getBoundingClientRect(),w=b.width,h=b.height,dpr=devicePixelRatio||1;c.width=w*dpr;c.height=h*dpr;const x=c.getContext('2d');x.scale(dpr,dpr);const rows=r.data.transit_trace,end=r.data.summary.sim_seconds;x.fillStyle='#eef2f5';x.fillRect(0,0,w,h);let last=null;
for(let i=0;i<rows.length;i++){const a=rows[i],next=rows[i+1]?.time_s??end;x.fillStyle=a.applied[0]>1e-9?'#62c79b':Math.abs(a.applied[1])>1e-9?'#e9ad55':'#aebcc8';x.fillRect(a.time_s/end*w,25,Math.max(1,(next-a.time_s)/end*w),55);if(a.time_s<=r.now+1e-8)last=a}
x.strokeStyle='#1875b1';x.beginPath();x.moveTo(r.now/end*w,10);x.lineTo(r.now/end*w,95);x.stroke();x.fillStyle='#324b5b';x.fillText('0 s',0,115);x.fillText(end.toFixed(1)+' s',w-60,115);document.getElementById('transitState').textContent=JSON.stringify(last,null,2)}
document.getElementById('motionTimeline').onclick=e=>{const r=window.__embeddedReview,b=e.currentTarget.getBoundingClientRect();r.seek((e.clientX-b.left)/b.width*r.data.summary.sim_seconds);drawMotion()};setInterval(drawMotion,300);window.__transitReview={draw:drawMotion};</script>'''


def build(root,run_name='run_v1'):
    run=root/run_name;completion=read(run/'completion_receipt.json');validation=read(run/'validation_final.json')
    assert completion['revision']=='rgbd-v2-full-height-ray-map-dev-v2'
    datasets=[];receipts=[];manifest=[];comparisons=[]
    baseline=ROOT/'depth_method/outputs/depth_v2_full_height_20261104_v1/run_v1/native'
    for i,audit in enumerate(completion['cases']):
        data,movie,receipt=case_data(run,audit['case'],audit);s=data['summary'];folder=run/'native'/s['case']
        assert s['revision']=='rgbd-v2-full-height-ray-map-dev-v2'
        s.update(native_source_case=str(folder),full_volume_free_proof=False)
        receipt['obstacle_labels']=label_cloud(data,folder);receipt['same_frame_camera']=embed_camera(data,folder)
        rows=[json.loads(l) for l in (folder/'decisions.jsonl').open()]
        data['transit_trace']=[dict(time_s=r['observation_time_s'],stage=r['stage'],status=r['status'],
            applied=r['receiver_applied_vw'],requested=r['command_vw'],checker_reason=r.get('checker_reason'),
            localization=r.get('stage2_localization_view_prediction'),
            current_frame_localization=r.get('stage2_current_frame_view_prediction'),
            route_reason=(r.get('stage2_route') or {}).get('reason'),
            task=r.get('task_navigation'),goal_category=r.get('goal_category'),leg=r.get('leg'),
            transit=r.get('depth_v2',{}).get('continuous_transit'),blocker=r.get('blocking_volume')) for r in rows]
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
        comparisons.append(dict(case=s['case'],old=motion_metrics(baseline/s['case']),new=data['motion_metrics'],summary=s))
    body=[]
    for c in comparisons:
        for label,r in [('旧完整高度全证明',c['old']),('新完整高度射线图',c['new'])]:
            vals=[c['case'],label,r['outcome'],r['strict'],r['practical'],r['collisions'],f"{r['sim_seconds']:.1f}",r['committed_subgoals'],r['forward_segments'],f"{r['forward_segment_median_s']:.2f}"]
            body.append('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in vals)+'</tr>')
    summary='''<section class="card"><h2>本轮真实闭环结果</h2><p>完整高度41.321～1035毫米，每个5厘米XY格构成一个长方体：有效深度射线与其正长度相交，且终点在格外，提供自由证据；高度区间内任何有效在期障碍终点否决该列。下界以下的地板不抬高，上界以上的点不投影，终点后方不延伸自由。绿色是当前射线规划规则，不能解释为整列体积已完全测空。</p><p>保留完整矩形、4厘米水平余量、当前定位支持、全部提前制动、最长0.6米连续子目标、无倒车和原12厘米评分。固定起点证书由设置端重验，不随机器人移动。两例各一次120秒总预算，连续转移包含前置任务；使用真实SAM3.1，Isaac同步推理暂停物理。本轮不是实机或实时控制验收。</p><p>工程测试：'''+str(completion['engineering_passed'])+'/'+str(completion['engineering_tests'])+' 通过，失败 '+str(completion['engineering_failed'])+' 项；本轮仅按明确授权通过同步功能启动门，实时验收仍未通过。来源核验：'+str(validation['passed'])+'；全部非零指令及提前制动因果回放：'+str(completion['all_safety_replays_passed'])+'''。控制时序的独立诊断见<a href="../depth_v2_ray_native_20261104_v1/Timing_Diagnosis.html">此前时序失败与诊断</a>，不与同步仿真成绩混算。</p><div style="overflow:auto"><table style="border-spacing:12px"><thead><tr><th>用例</th><th>候选</th><th>终态</th><th>严格</th><th>实用</th><th>碰撞</th><th>仿真秒</th><th>子目标数</th><th>前进段数</th><th>段中位秒</th></tr></thead><tbody>'''+''.join(body)+'''</tbody></table></div><p>新旧轨迹与观测不同，仅作已知开发起点对照；原失败及评分均保留。</p></section><section class="card"><h2>实际执行与停车原因</h2><canvas id="motionTimeline" style="width:100%;height:130px"></canvas><pre id="transitState" style="max-height:320px;overflow:auto;white-space:pre-wrap"></pre><p>绿：前进；橙：转向；灰：零速度。点击时间线同步视频、点云及地图。状态字段来自当时决策日志；不把零速度自动认定为故障。</p></section>'''
    t=template_for_single_map()
    t=t.replace('完整高度单图 · 两个旧失败案例复测','完整高度射线单图 · 两例同步导航功能验证')
    t=t.replace('rgbd-v2-full-height-single-map-dev-v1','rgbd-v2-full-height-ray-map-dev-v2')
    t=t.replace('绿色：完整高度已证自由','绿色：实测射线穿过且无在期障碍终点')
    t=t.replace('一条射线穿过不等于整列自由。单图来自完整像素计算，点云显示抽样不影响规划。','实测射线正长度穿过提供自由证据，区间内障碍终点优先否决；不是整列体积全空证明。单图来自完整像素计算，点云显示抽样不影响全像素规划。')
    t=camera_template(enhance(ray_template(t)))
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
    output=root/'Ray_Native_Navigation_Report.html'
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
