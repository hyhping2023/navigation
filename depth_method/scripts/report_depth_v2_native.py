"""Complete native RGB videos, causal two-plane snapshots and live SAM evidence."""
import argparse
import base64
import hashlib
import html
import io
import json
from pathlib import Path
import sys
import tempfile
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'depth_method/scripts'),str(ROOT/'depth_method'),str(ROOT/'our_method')]
from report_depth_v2 import video
from report_depth_v2_task_navigation import png


def read(path):return json.loads(path.read_text())


def build(root):
    runs=sorted((p.parent for p in root.glob('run_v*/completion_receipt.json')),
                key=lambda p:int(p.name.removeprefix('run_v')),reverse=True)
    if not runs:raise ValueError('Completed and audited runs required')
    cases=[];videos=[];completions={run.name:read(run/'completion_receipt.json') for run in runs}
    rendered={};previous_summary={};previous_time=0.;reused=[]
    previous=root/'Two_Plane_SAM3_Native_Report.html'
    if previous.exists():
        source=previous.read_text();decoder=json.JSONDecoder()
        marker='<script>const DATA='
        if marker in source:
            tail=source.split(marker,1)[1];data,end=decoder.raw_decode(tail)
            previous_summary,_=decoder.raw_decode(tail[end+len(',SUMMARY='):])
            rendered={c['name']:c for c in data};previous_time=previous.stat().st_mtime_ns
    for run,name in [(run,name) for run in runs for name in read(run/'experiment.json')['cases']]:
        completion=completions[run.name]
        folder=run/'native'/name
        if not (folder/'result.json').exists():
            cases.append(dict(name=run.name+' · '+name,error=read(folder/'failure.json') if (folder/'failure.json').exists() else read(run/'native'/(name+'_scheduler_launch.json'))))
            continue
        result=read(folder/'result.json');score=read(folder/'scoring_eval_only.json')
        key=run.name+' · '+name;cached=rendered.get(key)
        audit=next(c for c in completion['cases'] if c['case']==name)
        if cached and 'summary' in cached:
            inputs=[folder/n for n in ['result.json','scoring_eval_only.json','decisions.jsonl','states_eval_only.npy']]
            inputs += [p for directory in ['rgb','maps','inference'] for p in (folder/directory).iterdir() if p.is_file()]
            old=cached['summary']
            matching=(old['frames']==result['frames'] and old['semantic_calls']==result['semantic_calls'] and
                old['outcome']==result['outcome'] and old['lease_replay']==audit['lease_replay'] and
                all(p.stat().st_mtime_ns<=previous_time for p in inputs))
            if matching:
                # Rendering reuse only; all native scores, provenance and
                # motion replays are independently retained and re-read.
                cases.append(cached)
                videos.extend(v for v in previous_summary['videos'] if v.get('run')==run.name and v['case']==name)
                reused.append(dict(name=key,input_count=len(inputs),
                    rendered_payload_sha256=hashlib.sha256(json.dumps(cached,sort_keys=True).encode()).hexdigest()))
                continue
        rows=[json.loads(s) for s in (folder/'decisions.jsonl').read_text().splitlines()]
        by_seq={r['observation_sequence']:r for r in rows};snapshots=[]
        # Every stored map (0.5 s) is causal; never paint the final map onto an
        # earlier trajectory. The slider and video use observation time.
        for path in sorted((folder/'maps').glob('*.npz')):
            with np.load(path) as z:
                seq=int(z['sequence']);r=by_seq[seq];layers=[]
                for layer in ['base','upper']:
                    state=np.where(z[layer+'_occupied'],2,np.where(z[layer+'_free'],1,0)).astype(np.uint8)
                    colors=np.array([[222,227,233],[106,211,171],[229,91,91]],np.uint8)
                    layers.append(png(colors[state].transpose(1,0,2)[::-1]))
                snapshots.append(dict(sequence=seq,time_s=float(z['time_s']),pose=z['pose'].tolist(),
                    origin=z['origin'].tolist(),resolution=float(z['resolution']),size=state.shape[0],layers=layers,
                    stage=r['stage'],status=r['status'],command=r['command_vw'],
                    task=r.get('task_navigation'),route=r.get('stage2_route'),semantic_calls=r['actual_semantic_calls']))
        semantics=[]
        for request in sorted((folder/'inference').glob('*.request.json')):
            req=read(request);stem=request.name.removesuffix('.request.json')
            pixels=np.array(Image.open(folder/'inference'/req['rgb_name']).convert('RGB'),dtype=float)
            with np.load(folder/'inference'/f'{stem}.response.npz') as z:
                counts={}
                for key,color in [('surface_masks',[20,190,210]),('masks',[255,160,30])]:
                    masks=z[key];counts[key]=len(masks)
                    if len(masks):
                        mask=np.any(masks,axis=0);pixels[mask]=pixels[mask]*.55+np.asarray(color)*.45
            image=Image.fromarray(np.uint8(pixels));image.thumbnail((640,360));buffer=io.BytesIO();image.save(buffer,format='JPEG',quality=75)
            semantics.append(dict(sequence=req['sequence'],time_s=req['time_s'],counts=counts,
                image='data:image/jpeg;base64,'+base64.b64encode(buffer.getvalue()).decode()))
        with tempfile.TemporaryDirectory(prefix='two-plane-native-video-') as temporary:
            path=Path(temporary)/'complete.mp4';uri,count=video(folder,path)
            videos.append(dict(run=run.name,case=name,frames=count,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        states=np.load(folder/'states_eval_only.npy');physical_nonzero=int((np.abs(states[:,5:7]).max(1)>1e-9).sum()) if len(states) else 0
        timings={}
        for key in ['mapping_s','semantics_s','planning_and_control_s','total_s']:
            times=[r['computation_timings_s'][key] for r in rows if key in r['computation_timings_s']]
            if times:timings[key]=dict(p50_ms=float(np.median(times)*1000),p95_ms=float(np.percentile(times,95)*1000),maximum_ms=float(max(times)*1000))
        trace=[dict(time_s=r['observation_time_s'],pose=r['estimated_pose_se2'],stage=r['stage']) for r in rows]
        first_target=next((r['observation_time_s'] for r in rows if r.get('target_identity_anchor')),None)
        first_stage3=next((r['observation_time_s'] for r in rows if r['stage']==3),None)
        audit=next(c for c in completion['cases'] if c['case']==name)
        summary=dict(run=run.name,revision=completion['revision'],case=name,outcome=result['outcome'],strict=score['strict_success'],practical=score['practical_success'],
            contacts=int(bool(result['contacts']) or result['outcome']=='collision'),contact_events=len(result['contacts']),sim_seconds=result['sim_seconds'],wall_seconds=result['wall_seconds'],
            frames=result['frames'],semantic_calls=result['semantic_calls'],stage2_s=result['panorama_handover_s'],
            first_confirmed_target_s=first_target,stage3_s=first_stage3,nonzero_actuator_ticks=physical_nonzero,
            maximum_center_distance_m=result['max_native_center_drift_m'],timings=timings,
            lease_replay=audit['lease_replay'],frozen_source_errors=audit['frozen_source_errors'])
        cases.append(dict(name=run.name+' · '+name,summary=summary,video=uri,snapshots=snapshots,trace=trace,semantics=semantics))
    summary=dict(scope='new_native_simulation_with_live_SAM3_1_and_wheel_actuation',cases=[c.get('summary',c) for c in cases],
        completion=completions,videos=videos,SAM_models={run.name:read(run/'native/semantic_worker_0_ready.json') for run in runs},
        real_robot_connected=False,synchronous_simulation=True,hardware_realtime_accepted=False,
        old_replay_results_reused_as_native=False)
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>双切面导航 · SAM3 新闭环</title>
<style>*{box-sizing:border-box}body{margin:0;background:#f2f5f7;color:#263b49;font:15px/1.7 system-ui,sans-serif}main{max-width:1280px;margin:auto;padding:24px}h1{font-size:28px;margin:6px 0}p{margin:6px 0}select,button{font:inherit;padding:8px 12px;border:1px solid #c9d4dd;background:white;border-radius:7px}.card{background:white;border:1px solid #dce3e9;border-radius:12px;padding:16px;margin:18px 0}.grid>*{min-width:0}.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}.stats{display:flex;flex-wrap:wrap;gap:16px;margin:18px 0}.stats div{flex:1;background:white;border:1px solid #dce3e9;border-radius:10px;padding:12px;min-width:150px}.stats b{display:block;font-size:22px;color:#235e7b}.stats small{color:#667d8c}video{width:100%;max-height:540px;background:#13212b}canvas{width:100%;height:400px;display:block}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}.note{padding:12px 16px;background:#e4edf4;border-left:3px solid #7c9cb1}input[type=range]{width:min(650px,55vw)}.toolbar label{max-width:100%}.toolbar select{max-width:100%}.toolbar{display:flex;flex-wrap:wrap;gap:14px;align-items:center}.eyebrow{color:#287e60;font-size:12px;letter-spacing:2px}@media(max-width:760px){main{padding:14px}.grid{grid-template-columns:1fr}canvas{height:330px}}</style>
<main><div class="eyebrow">DEPTH V2 / LIVE SEMANTICS / NATIVE LOOP</div><h1>SAM3 检测与双切面导航闭环</h1><p>当前 RGB → SAM3.1 目标与桌面掩码 → RGB-D 目标定位 → 双层 SE2 规划 → 三阶段控制 → 轮速执行 → 新观测。</p>
<div class="card toolbar"><label>case <select id="case"></select></label><span id="outcome"></span></div><div class="stats"><div><b id="phase"></b><small>运行覆盖阶段</small></div><div><b id="sam"></b><small>新 SAM3 推理调用</small></div><div><b id="move"></b><small>最大离起点距离</small></div><div><b id="score"></b><small>原评分：严格 / 实用</small></div></div>
<div class="note">本页为新的 Isaac 仿真闭环，真实加载 SAM3.1 权重并向仿真轮关节写入速度。同步推理会暂停物理时间；这不是实机部署或实时性验收。绿色直接用于双切面规划，名义切面以外的完整车体碰撞由独立仿真评估记录。</div>
<section class="card"><video id="video" controls preload="metadata"></video><div class="toolbar"><label>查看时刻 <input id="time" type="range" min="0" max="1" step="0.1" value="0"></label><span id="stamp"></span></div><p id="status"></p></section>
<section class="card"><b>当前时刻之前最近一次 SAM3 原图与掩码</b><p id="semanticStamp"></p><img id="semantic" style="width:100%;max-width:640px"><p>橙色：砧板；青色：支撑桌面。图像与掩码来自同一次新推理，保留其实际来源时刻。</p></section>
<div class="grid"><section class="card"><b>底座切面 · 130 mm</b><canvas id="base"></canvas></section><section class="card"><b>上身切面 · 650 mm</b><canvas id="upper"></canvas></section></div>
<p>绿色：自由格；红色：该高度障碍；灰色：未知。深蓝实线：截至当前的估计轨迹；亮蓝虚线：本帧规划；O：实测目标；D：停靠位；W：当前子目标。黄框为当前车体。</p><section class="card"><b>当前任务与执行</b><pre id="task"></pre></section>
<details class="card"><summary>逐例数值、真实模型与完整运动回放核验</summary><pre id="summary"></pre></details></main>
<script>const DATA=__DATA__,SUMMARY=__SUMMARY__,$=id=>document.getElementById(id);let active=0,snapshot=null,images=[];for(let i=0;i<DATA.length;i++){let o=document.createElement('option');o.value=i;o.textContent=DATA[i].name;$('case').append(o)}
function setCase(){active=+$('case').value;const d=DATA[active];if(d.error){$('outcome').textContent='启动失败，未执行导航';for(const id of ['phase','sam','move','score'])$(id).textContent='—';$('video').removeAttribute('src');$('video').load();$('task').textContent=JSON.stringify(d.error,null,2);$('status').textContent='端口等待失败，原始错误保留；该项不计导航执行。';$('stamp').textContent='无观测';$('semantic').style.display='none';$('semanticStamp').textContent='未执行';snapshot=null;for(const id of ['base','upper']){const c=$(id);c.getContext('2d').clearRect(0,0,c.width,c.height)}return}const s=d.summary;$('outcome').textContent=s.outcome+' · 碰撞 '+s.contacts;$('phase').textContent=s.stage3_s!==null?'阶段 1 → 2 → 3':s.stage2_s!==null?'阶段 1 → 2':'阶段 1';$('sam').textContent=s.semantic_calls;$('move').textContent=s.maximum_center_distance_m.toFixed(2)+' m';$('score').textContent=(s.strict?'通过':'未通过')+' / '+(s.practical?'通过':'未通过');$('video').src=d.video;$('time').max=s.sim_seconds;$('time').value=0;setTime(0);}
function setTime(t){const d=DATA[active];if(d.error)return;const candidates=d.snapshots.filter(x=>x.time_s<=t+1e-8);const next=candidates[candidates.length-1]||d.snapshots[0];if(next!==snapshot){snapshot=next;images=next.layers.map(src=>{const im=new Image;im.onload=draw;im.src=src;return im})}$('stamp').textContent=t.toFixed(1)+' s · 地图帧 '+snapshot.sequence;$('status').textContent='阶段 '+snapshot.stage+' · '+snapshot.status+' · 请求速度 '+JSON.stringify(snapshot.command)+' · 已调用 SAM3 '+snapshot.semantic_calls+' 次';$('task').textContent=JSON.stringify(snapshot.task,null,2);const sem=d.semantics.filter(x=>x.time_s<=t+1e-8).at(-1);$('semantic').style.display=sem?'block':'none';if(sem)$('semantic').src=sem.image;$('semanticStamp').textContent=sem?sem.time_s.toFixed(1)+' s · 目标 '+sem.counts.masks+' · 桌面 '+sem.counts.surface_masks:'尚未推理';draw();}
function draw(){if(!snapshot)return;const d=DATA[active],q=snapshot.pose,trace=d.trace.filter(r=>r.time_s<=snapshot.time_s),pts=trace.map(r=>r.pose),task=snapshot.task||{},all=[...pts,...[task.object_center_xyz,task.docking_pose_se2,task.planning_waypoint_se2].filter(Boolean)];const xs=all.map(p=>p[0]),ys=all.map(p=>p[1]),cx=(Math.min(...xs)+Math.max(...xs))/2,cy=(Math.min(...ys)+Math.max(...ys))/2,span=Math.max(4,Math.max(...xs)-Math.min(...xs)+1.6,Math.max(...ys)-Math.min(...ys)+1.6);
['base','upper'].forEach((id,k)=>{const c=$(id),rect=c.getBoundingClientRect(),w=rect.width,h=rect.height,ratio=devicePixelRatio||1,s=Math.min(w,h)/span;c.width=w*ratio;c.height=h*ratio;const ctx=c.getContext('2d');ctx.scale(ratio,ratio);const px=p=>w/2+(p[0]-cx)*s,py=p=>h/2-(p[1]-cy)*s;ctx.fillStyle='#edf1f4';ctx.fillRect(0,0,w,h);ctx.imageSmoothingEnabled=false;const extent=snapshot.size*snapshot.resolution;if(images[k]?.complete)ctx.drawImage(images[k],px(snapshot.origin),py([0,snapshot.origin[1]+extent]),extent*s,extent*s);
function line(path,color,dash=[]){if(!path.length)return;ctx.beginPath();path.forEach((p,i)=>i?ctx.lineTo(px(p),py(p)):ctx.moveTo(px(p),py(p)));ctx.setLineDash(dash);ctx.strokeStyle=color;ctx.lineWidth=2.5;ctx.stroke();ctx.setLineDash([])}line(pts,'#25568d');if(snapshot.route)line(snapshot.route.path,'#23a1d0',[5,4]);
for(const[p,text,color]of[[task.object_center_xyz,'O 目标','#c56223'],[task.docking_pose_se2,'D 停靠','#7850a0'],[task.planning_waypoint_se2,'W 子目标','#267653']]){if(!p)continue;ctx.fillStyle=color;ctx.beginPath();ctx.arc(px(p),py(p),5,0,7);ctx.fill();ctx.font='bold 12px system-ui';ctx.fillText(text,px(p)+8,py(p)-7);if(text[0]!=='O')line([p,[p[0]+.2*Math.cos(p[2]),p[1]+.2*Math.sin(p[2])]],color)}
const box=k?[-.03,.25,.475]:[-.0105,.576,.456];ctx.save();ctx.translate(px(q),py(q));ctx.rotate(-q[2]);ctx.strokeStyle='#a07624';ctx.fillStyle='#ffe4a077';ctx.fillRect((box[0]-box[1]/2)*s,-box[2]/2*s,box[1]*s,box[2]*s);ctx.strokeRect((box[0]-box[1]/2)*s,-box[2]/2*s,box[1]*s,box[2]*s);ctx.beginPath();ctx.moveTo(0,0);ctx.lineTo(.2*s,0);ctx.stroke();ctx.restore();ctx.fillStyle='#374f61';ctx.fillText('0.5 m',15,h-24);ctx.fillRect(15,h-18,.5*s,2);});}
$('case').onchange=setCase;$('time').oninput=()=>{const t=+$('time').value;$('video').currentTime=t;setTime(t)};$('video').ontimeupdate=()=>{const t=$('video').currentTime;$('time').value=t;setTime(t)};window.addEventListener('resize',draw);$('summary').textContent=JSON.stringify(SUMMARY,null,2);setCase();window.__nativeReview={data:DATA,summary:SUMMARY};</script></html>'''
    page=page.replace('__DATA__',json.dumps(cases,ensure_ascii=False,separators=(',',':'))).replace('__SUMMARY__',json.dumps(summary,ensure_ascii=False,separators=(',',':')))
    report=root/'Two_Plane_SAM3_Native_Report.html';report.write_text(page)
    (root/'delivery_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    (root/'render_reuse_receipt.json').write_text(json.dumps(dict(cases=reused,
        scope='presentation_only_no_navigation_authority',validation='unchanged_completed_input_mtimes_counts_and_independent_motion_receipt'),indent=2)+'\n')
    print(json.dumps(dict(report=str(report),cases=len(cases),video_frames=[v['frames'] for v in videos])),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);build(p.parse_args().root.resolve())
