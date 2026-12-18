"""Build the self-contained Nav3D development report from completed raw evidence."""
import argparse
import base64
import hashlib
import html
import json
from pathlib import Path
import subprocess
import sys
import shutil


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--round',type=Path,required=True)
    args = parser.parse_args()
    root = args.round.resolve()
    experiment = read(root/'experiment.json')
    completion = read(root/'completion_receipt.json')
    out = root/'report'
    out.mkdir(exist_ok=True)
    if (out/'Femto_Nav3D_Report.html').exists():
        raise FileExistsError('Completed reports are immutable; use a new output directory')
    data = []
    cards = []
    inventory = {}
    script = Path(__file__).resolve().parent/'render_nav3d_case.py'
    for name in experiment['cases']:
        folder = root/'native'/name
        if not (folder/'result.json').exists():
            cards.append('<article><h2>'+html.escape(name)+'</h2><p>未完成原生执行，失败日志保留。</p></article>')
            continue
        media_folder = out/'cases'/name
        if not (media_folder/'media.json').exists():
            subprocess.run([sys.executable,str(script),'--case',str(folder),'--output',str(media_folder)],check=True)
        media = read(media_folder/'media.json')
        result = read(folder/'result.json')
        last = result['last_decision']
        case_audit = next(c for c in completion['cases'] if c['case']==name)
        with (folder/'decisions.jsonl').open() as lines:
            decisions = [json.loads(line) for line in lines]
        media.update(slam=last['slam'],last_candidate=last['docking_candidate_assessment'],
            final_blocker=last['blocking_volume'],
            observation_search=last.get('stage2_observation_search'),
            stage2_nonzero_commands=case_audit['stage2_nonzero_commands'],
            map_rebuilds=case_audit['map_rebuilds'],
            lease_replay_passed=case_audit['lease_replay']['passed'],
            lease_nonzero_commands=sum(case_audit['lease_replay'].get('nonzero_commands_by_stage',{}).values()),
            measured_view_gains=[d['measured_observation_effect'] for i,d in enumerate(decisions)
                if d['measured_observation_effect'] is not None and
                (i==0 or d['measured_observation_effect']!=decisions[i-1]['measured_observation_effect'])])
        media['completed_observation_views'] = sum(
            effect['status']=='nav3d_measured_observation_complete_replan' for effect in media['measured_view_gains'])
        data.append(media)
        video = media_folder/media['video']
        encoded = base64.b64encode(video.read_bytes()).decode()
        inventory[str(video.relative_to(out))] = hashlib.sha256(video.read_bytes()).hexdigest()
        cards.append('<article><h2>'+html.escape(name)+'</h2><p>'+html.escape(result['outcome'])+
            f"；严格{media['strict']}／实用{media['practical']}，阶段二非零指令{media['stage2_nonzero_commands']}条，"+
            f"观察启动{media['active_observation_views']}次／完成{media['completed_observation_views']}次，回环{media['slam']['accepted_loops']}次，重建{media['map_rebuilds']}次。"+
            '</p><video controls preload="metadata" src="data:video/mp4;base64,'+encoded+'"></video></article>')
    summary = {k:v for k,v in completion.items() if k!='cases'}
    options = ''.join(f'<option value="{i}">{html.escape(c["case"])}</option>' for i,c in enumerate(data))
    records = json.dumps(data,ensure_ascii=False).replace('</','<\\/')
    document = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Femto第二阶段：RGB-D图SLAM与分层三维导航</title><style>
*{box-sizing:border-box}body{max-width:1280px;margin:auto;padding:22px;background:#101b28;color:#e2edf8;font:16px/1.7 system-ui;overflow-wrap:anywhere}article,.panel{background:#1a2c3e;border:1px solid #365169;border-radius:12px;padding:20px;margin:20px 0}h1{font-size:30px;line-height:1.4}h2{font-size:21px}video,img{width:100%}a{color:#8acbff}.metrics{display:flex;flex-wrap:wrap;gap:12px}.metrics span{padding:10px 16px;background:#263e54;border-radius:8px}.grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}.grid>div{min-width:0}canvas{width:100%;touch-action:none;background:#0d1925}select{width:100%;padding:12px;font-size:16px;background:#28445d;color:white}pre{white-space:pre-wrap;font-size:13px}.small{color:#b4cadd;font-size:14px}@media(max-width:750px){.grid{grid-template-columns:1fr}body{padding:12px}}
</style><h1>Femto第二阶段：RGB-D图SLAM与分层三维导航</h1>
<p>独立开发修订 '''+html.escape(experiment['revision'])+' / '+html.escape(experiment.get('implementation_revision','原登记源码候选'))+'''。原生RGB-D、关键帧图、可重建三维证据地图、整车SE(2)状态格搜索、可达补看位置和近距候选已接通。</p>
<div class="metrics">'''+''.join('<span>'+label+'：'+str(value)+'</span>' for label,value in [
    ('实际完成案例',completion['executed']),('严格',str(completion['strict'])+'/'+str(completion['executed'])),('实用',str(completion['practical'])+'/'+str(completion['executed'])),
    ('碰撞',completion['collisions']),('工程检查',completion['engineering_tests']),
    ('安全重放全部通过',completion['all_safety_replays_passed'])])+'''</div>
<div class="panel"><p>本轮是旧案例的定向开发回归，案例、原始起点和时间上限以本目录experiment.json为准，各按本轮冻结代码执行一次。本报告只汇总本目录；此前失败、不同源码候选、准备过程与接收端集成错误均保留，不与本轮混合成功率。这不是独立留出集或原36任务全量重跑。</p>
<p>平面轮式运动仍搜索x、y、yaw，环境和碰撞检查保留三维高度；回环要求特征及实测深度双重验证。这是本仓库平面约束RGB-D图SLAM，没有运行RTAB-Map或任意六自由度SLAM。重复静态证据上限120 s，受原名义位姿预算约束；预算没有实机误差保证。</p>
<p>单台固定Femto名义代理、双臂保留、原0.50 m起点物理先验。未知不放行、预测不写自由、没有倒车授权或GT策略输入。优先12 cm、备选14.5／17 cm停距，继续使用原独立评分。同步推理暂停物理，墙钟实时性与真实Femto标定未验收。</p></div>
'''+''.join(cards)+'''<article><h2>最终相机地图与阻塞诊断</h2><select id="case">'''+options+'''</select>
<p id="detail"></p><div class="grid"><div><canvas id="map" width="900" height="700"></canvas><p class="small">二维图为高度合并显示：红色投影不等于分层整车必碰撞；绿色只表示显示列自由。T为物体估计，P为停靠候选，黄圆为原起点物理先验。</p></div><div><canvas id="cloud" width="900" height="700"></canvas><label>最低显示高度 <input id="height" type="range" min="0" max="1.15" step="0.025" value="0"><span id="heightText"></span></label><p class="small">三维实测占据体素。拖动旋转，按高度过滤；不补未知表面。</p></div></div>
<details><summary>最后的实际阻塞体积与观察效果</summary><pre id="raw"></pre></details></article>
<article><h2>证据与限制</h2><p>原始RGB、float32深度、真实当前帧SAM请求、图修订、接收端反馈、全部指令、地图、原评分和运行源码均在本轮native目录。安全重放按当时图修正重建三维地图，检查每条非零指令和全部提前制动分支；重放拒绝保留。零碰撞不能代替重放通过，也不能代替完整导航成功。</p>
<p>保存／重开的旧06同一帧工程检查完成几何重定位，首条指令为零；这不代表跨初态或跨光照重定位已验收。原36例、发布深度rgbd-v1和雷达v8final的评分保持。详细实现说明位于depth_method/docs/FEMTO_STAGE2_NAV3D.md。</p><pre id="summary"></pre></article>
<script>const DATA='''+records+''';const SUMMARY='''+json.dumps(summary,ensure_ascii=False)+''';
const $=q=>document.querySelector(q),map=$('#map'),cloud=$('#cloud');let selected=0,az=.65,tilt=.65,drag=null;
function bounds(m){let ps=[[0,0],...m.path,...(m.target?[m.target.center,m.target.parking]:[])],xs=ps.map(p=>p[0]),ys=ps.map(p=>p[1]);return{center:[(Math.min(...xs)+Math.max(...xs))/2,(Math.min(...ys)+Math.max(...ys))/2],size:Math.max(4,Math.max(...xs)-Math.min(...xs)+1.5,Math.max(...ys)-Math.min(...ys)+1.5)}}
function draw(){if(!DATA.length)return;const d=DATA[selected],m=d.estimated_map,e=bounds(m),s=650/e.size,c=map.getContext('2d');c.fillStyle='#0d1925';c.fillRect(0,0,900,700);const point=p=>[450+(p[0]-e.center[0])*s,350-(p[1]-e.center[1])*s];const bytes=atob(m.cells_b64),colors=['#152637','#415a6e','#409579','#dc7465'];for(let x=0;x<m.shape[0];x++)for(let y=0;y<m.shape[1];y++){let k=bytes.charCodeAt(x*m.shape[1]+y);if(!k)continue;const q=point([m.origin[0]+x*m.resolution,m.origin[1]+(y+1)*m.resolution]);c.fillStyle=colors[k];c.fillRect(...q,m.resolution*s+.5,m.resolution*s+.5)}
function line(ps,color){if(ps.length<2)return;c.strokeStyle=color;c.lineWidth=3;c.beginPath();ps.forEach((p,i)=>{const q=point(p);i?c.lineTo(...q):c.moveTo(...q)});c.stroke()}line(m.path,'#91deff');if(m.prior_anchor.length){const q=point(m.prior_anchor);c.strokeStyle='#f7c16c';c.setLineDash([8,7]);c.beginPath();c.arc(...q,.5*s,0,Math.PI*2);c.stroke();c.setLineDash([])}
if(m.target){const t=point(m.target.center),g=m.target.parking,q=point(g);c.font='23px sans-serif';c.fillStyle='#ff7dd5';c.fillText('T',t[0],t[1]);c.fillStyle=m.target.certification_state==='certified_endpoint'?'#7ae0a4':m.target.certification_state.startsWith('rejected')?'#ff7979':'#ffe38b';c.fillText('P',q[0],q[1]);line([g,[g[0]+.3*Math.cos(g[2]),g[1]+.3*Math.sin(g[2])]],c.fillStyle)}let q=point(m.pose);c.fillStyle='#44aaff';c.beginPath();c.arc(...q,7,0,Math.PI*2);c.fill();
const ctx=cloud.getContext('2d'),h=+$('#height').value;ctx.fillStyle='#0d1925';ctx.fillRect(0,0,900,700);for(const p of m.cloud.filter(p=>p[2]>=h)){const x=p[0]-e.center[0],y=p[1]-e.center[1],u=x*Math.cos(az)-y*Math.sin(az),v=x*Math.sin(az)+y*Math.cos(az);ctx.fillStyle=`hsl(${210-180*Math.min(1,p[2]/1.15)},70%,65%)`;ctx.fillRect(450+u*s,400+(v*Math.sin(tilt)-p[2]*Math.cos(tilt))*s,3,3)}$('#heightText').textContent=h.toFixed(3)+' m';$('#detail').textContent=d.case+'：'+d.outcome+'；P状态 '+d.last_candidate.status+'；安全重放 '+(d.lease_replay_passed?'通过':'有拒绝');$('#raw').textContent=JSON.stringify({blocker:d.final_blocker,observations:d.measured_view_gains,slam:d.slam},null,2)}
$('#case').onchange=()=>{selected=+$('#case').value;draw()};$('#height').oninput=draw;cloud.onpointerdown=e=>{cloud.setPointerCapture(e.pointerId);drag=[e.clientX,e.clientY]};cloud.onpointermove=e=>{if(!drag)return;az+=(e.clientX-drag[0])*.012;tilt=Math.max(.1,Math.min(1.5,tilt+(e.clientY-drag[1])*.008));drag=[e.clientX,e.clientY];draw()};cloud.onpointerup=()=>drag=null;cloud.onpointercancel=()=>drag=null;$('#summary').textContent=JSON.stringify(SUMMARY,null,2);window.nav3dQA={caseCount:DATA.length,summary:SUMMARY};draw();</script></html>'''
    report = out/'Femto_Nav3D_Report.html'
    report.write_text(document)
    (out/'summary.json').write_text(json.dumps(dict(summary=summary,cases=data),ensure_ascii=False,indent=2)+'\n')
    inventory[report.name] = hashlib.sha256(report.read_bytes()).hexdigest()
    (out/'artifact_inventory.json').write_text(json.dumps(inventory,indent=2)+'\n')
    processing = out/'processing_source'
    processing.mkdir()
    sources = [Path(__file__),script,Path(__file__).with_name('nav3d_viewmaps.py'),
               Path(__file__).with_name('validate_nav3d_report_browser.js')]
    for source in sources:
        shutil.copy2(source,processing/source.name)
    (processing/'sha256.json').write_text(json.dumps({s.name:hashlib.sha256(s.read_bytes()).hexdigest()
                                                   for s in sources},indent=2)+'\n')
    print(json.dumps(dict(report=str(report),cases=len(data))),flush=True)


if __name__ == '__main__':
    main()
