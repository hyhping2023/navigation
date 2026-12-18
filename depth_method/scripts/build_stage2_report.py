"""Self-contained stage-2 regression report with causal recordings and maps."""
from pathlib import Path
import argparse, base64, collections, hashlib, html, json, math
import numpy as np

ROOT=Path(__file__).resolve().parents[2]


def read(path):return json.loads(path.read_text())


def main():
    p=argparse.ArgumentParser();p.add_argument('--round',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    experiment=read(ROOT/'depth_method/stage2_experiment.json');pre=ROOT/experiment['preflight']
    validation=read(pre/'validation_final.json');cases=[];videos=[];table=[]
    entries=[(name,a.round/name,a.output/'cases'/name,'v1')for name in experiment['cases']]
    extra=ROOT/'depth_method/outputs/femto_stage2_native_20261030_v2/workarea_random_cold_start_06'
    extra_media=a.output/'v2_cases/workarea_random_cold_start_06'
    extra_validation=ROOT/'depth_method/outputs/femto_stage2_20261030_preflight_v2/validation_final.json'
    if (extra/'result.json').exists() and (extra_media/'media.json').exists() and extra_validation.exists():
        entries.append(('workarea_random_cold_start_06',extra,extra_media,'v2追加'))
    for i,(name,folder,rendered,revision) in enumerate(entries):
        media=read(rendered/'media.json')
        result=read(folder/'result.json');score=read(folder/'scoring_eval_only.json')
        old=ROOT/'depth_method/outputs/femto_full36_native_20261029_v1'/name
        previous=read(old/'result.json');oldscore=read(old/'scoring_eval_only.json')
        decisions=[json.loads(x)for x in (folder/'decisions.jsonl').read_text().splitlines()]
        states=np.load(folder/'states_eval_only.npy');oldstates=np.load(old/'states_eval_only.npy')
        displacement=float(np.linalg.norm(np.asarray(score['GT_end_xy'])-states[0,1:3]))
        old_displacement=float(np.linalg.norm(np.asarray(oldscore['GT_end_xy'])-oldstates[0,1:3]))
        last=decisions[-1];leases=read(pre/'leases'/f'{name}.json')
        native_stage2=[d for d in decisions if d['stage']==2]
        status_counts=collections.Counter(d['status']for d in native_stage2)
        candidate_counts=collections.Counter(d['docking_candidate_assessment']['status']for d in native_stage2)
        finals=sorted((folder/'maps').glob('*.npz'))
        with np.load(finals[-1])as m:media['estimated_map']['guidance']=m['stage2_guidance_path'].tolist()
        requested=next(x['target']for x in read(pre/'setup_manifest.json')['cases']if x['id']==name)
        record=dict(media,current_goal_category=last['goal_category'],requested_goal_category=requested,report_label=name+' · '+revision,render_folder=str(rendered.resolve()),old_outcome=previous['outcome'],old_displacement_m=old_displacement,
                    displacement_m=displacement,last_candidate=last['docking_candidate_assessment'],
                    stage2_status_frames=dict(status_counts),stage2_candidate_frames=dict(candidate_counts),
                    active_view_turn_frames=status_counts['stage2_certified_active_view_turn'],
                    lease_replay_passed=leases['passed'],lease_nonzero_commands=sum(leases['nonzero_commands_by_stage'].values()))
        cases.append(record)
        encoded=base64.b64encode((rendered/media['video']).read_bytes()).decode()
        videos.append(f'<video id="video{i}" controls preload="metadata" style="display:none" src="data:video/mp4;base64,{encoded}"></video>')
        table.append('<tr><td>'+html.escape(record['report_label'])+'</td><td>'+f'{old_displacement:.3f} → {displacement:.3f} m'+'</td><td>'+str(media['active_observation_views'])+'</td><td>'+html.escape(result['outcome'])+'</td><td>'+str(score['strict_success'])+' / '+str(score['practical_success'])+'</td></tr>')
    primary=cases[:len(experiment['cases'])]
    summary=dict(scope='four_old_failure_targeted_development_not_full36_or_heldout',cases=len(primary),rendered_cases=len(cases),
        strict=sum(c['strict']for c in primary),practical=sum(c['practical']for c in primary),
        collision_cases=sum(bool(c['contacts'])or c['outcome']=='collision'for c in primary),
        semantic_calls=sum(c['model_calls']for c in primary),
        active_view_cases=sum(c['active_view_turn_frames']>0 for c in primary),
        safety_replay_passed=sum(c['lease_replay_passed']for c in primary),
        replay_nonzero_commands=sum(c['lease_nonzero_commands']for c in primary),
        engineering_tests=115,frozen_source_files=161,validation_passed=validation['passed'],
        unchanged_releases=['v8final','rgbd-v1'],SLAM_backend_replaced=False,
        primary_attempts=len(primary),additional_attempts=len(cases)-len(primary),distinct_initial_states=len(primary))
    if len(cases)>len(primary):
        c=cases[-1]
        summary['incremental_v2']=dict(strict=c['strict'],practical=c['practical'],displacement_m=c['displacement_m'],
            active_views=c['active_observation_views'],semantic_calls=c['model_calls'],
            lease_commands=c['lease_nonzero_commands'],lease_passed=c['lease_replay_passed'],
            validation_passed=read(extra_validation)['passed'],engineering_tests=123)
    (a.output/'summary.json').write_text(json.dumps(dict(summary=summary,cases=cases),ensure_ascii=False,indent=2)+'\n')
    options=''.join(f'<option value="{i}">{html.escape(c["report_label"])}</option>'for i,c in enumerate(cases))
    safe_data=json.dumps(cases,ensure_ascii=False).replace('</','<'+chr(92)+'/')
    body='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Femto RGB-D 阶段二优化与真实闭环复测</title><style>
*{box-sizing:border-box}body{max-width:1300px;margin:28px auto;padding:0 20px;background:#0c1522;color:#dbe7f4;font:16px/1.65 system-ui,sans-serif;overflow-wrap:anywhere}h1{font-size:30px}h2{font-size:22px;margin-top:30px}a{color:#8ec5ff}.panel{padding:18px;background:#172638;border-radius:12px;margin:16px 0}.notice{border-left:5px solid #f4b75b}.grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}.grid>div{min-width:0}.metrics{display:flex;gap:12px;flex-wrap:wrap}.metrics span{background:#243951;border-radius:8px;padding:10px 15px}table{width:100%;border-collapse:collapse;min-width:850px}td,th{border:1px solid #39506b;padding:9px;text-align:left;font-size:14px}.scroll{overflow-x:auto}select{width:100%;padding:12px;background:#233b56;color:white;font-size:16px}video{width:100%;max-height:80vh;background:black}canvas{width:100%;height:auto;touch-action:none;background:#101d2c;border-radius:10px}label{display:block}.small{font-size:14px;color:#aac1d8}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:13px}button{padding:8px 18px;background:#324d6c;color:white;border:0;border-radius:7px}@media(max-width:750px){.grid{grid-template-columns:1fr}body{padding:0 12px}h1{font-size:24px}}
</style><h1>Femto RGB-D：阶段二优化与真实闭环复测</h1>
<p class="small">2026-10-30 · 独立开发修订 rgbd-stage2-v1 · 原4个失败初态各执行一次，无自动重试</p>
<div class="panel notice"><b>本次改造：</b>停靠候选完整车体落位筛选、已知图路线提议、受阻后的主动观察与重规划。三阶段、单台固定相机、机械臂姿态及原固定0.50 m先验保留。当前前端仍是RGB-D里程计与局部体素地图，尚未接入带回环的完整3D SLAM后端。</div>
<div class="metrics">'''+''.join(f'<span>{label}：{value}</span>'for label,value in [('严格',f'{summary["strict"]}/4'),('实用',f'{summary["practical"]}/4'),('碰撞案例',summary['collision_cases']),('SAM调用',summary['semantic_calls']),('安全重放',f'{summary["safety_replay_passed"]}/4'),('工程检查','115通过')])+'''</div>
<h2>参考项目与采用的设计</h2><div class="panel">
<p><a href="https://github.com/introlab/rtabmap_ros">RTAB-Map</a>将RGB-D里程计、回环建图与导航接口分开；<a href="https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_nvblox">nvblox</a>从深度与位姿重建三维地图，并为Nav2提供二维代价图。本次保留三维证据认证，增加二维路线提议，没有运行这两个后端。</p>
<p><a href="https://docs.nav2.org/jazzy/getting_started/nav2_behavior_trees/trees/nav_to_pose_recovery/">Nav2行为树</a>区分规划、执行和失败恢复；<a href="https://github.com/ethz-asl/nbvplanner">NBVPlanner</a>按潜在信息收益选择下一观察视角。本次将接近失败接回制动、可认证转向、真实深度观测与重规划；预测可见性只排序，不写自由地图。没有引入倒车或清空已测障碍。</p></div>
<h2>逐例结果</h2><p class="small">位移是独立仿真终点距初始位置，不是到目标的剩余距离。位移变大或出现补看不代表任务成功。连续任务仍要求源点与最终目标均通过。</p>
<div class="scroll"><table><thead><tr><th>原案例</th><th>旧 → 新终点位移</th><th>新观察次数</th><th>新终止原因</th><th>严格／实用</th></tr></thead><tbody>'''+''.join(table)+'''</tbody></table></div>
<h2>完整录像与相机估计地图</h2><select id="case">'''+options+'''</select><div class="panel"><div id="detail"></div><p id="candidate" class="small"></p></div>'''+''.join(videos)+'''
<div class="grid"><div><h2>二维地图 <button id="reset">复位视图</button></h2><canvas id="map" width="960" height="720"></canvas><p class="small">拖动平移、滚轮缩放。T粉色：物体估计；P黄：待观测，红：拒绝，绿：落位已认证。紫线仅为路线提议；绿P不表示整条路线已认证。黄色圆是固定起点先验。</p></div>
<div><h2>三维实测占据体素</h2><canvas id="cloud" width="960" height="720"></canvas><label>最低显示高度 <input id="height" type="range" min="0" max="1.15" step="0.025" value="0"> <span id="heightText">0 m</span></label><p class="small">拖动旋转。仅展示相机实测体素，不生成未知表面或导入场景GT。</p></div></div>
<h2>执行与证据边界</h2><div class="panel"><ul><li>115项工程检查；161份执行前冻结源码，每例保存实际运行副本；单Femto名义双流，无雷达／IMU／轮速定位／GT策略输入。</li>
<li>每条非零动作继续接受完整3D扫掠、原生租约及全部提前制动检查；新运行保存实际float32深度用于因果重放。</li>
<li>此4例是已查看旧失败的定向开发回归，不是新留出集；不修改原36例严格0/36、实用0/36、零碰撞的记录。旧连续12另100条重放拒绝仍保留。</li>
<li>同步推理暂停物理，不代表实机墙钟实时控制；完整回环SLAM、真实Femto标定和连续功能点切换仍需单独验收。</li></ul>
<details><summary>本轮验证与逐例原始计数</summary><pre id="raw"></pre></details></div>
<script>const DATA='''+safe_data+''';const SUMMARY='''+json.dumps(summary,ensure_ascii=False)+''';
const $=s=>document.querySelector(s),map=$('#map'),cloud=$('#cloud');let selected=0,zoom=1,pan=[0,0],az=.65,tilt=.65,drag=null;
const LABEL={unobserved:'未观测',rejected_surface_geometry:'支承面拒绝',rejected_obstacle:'已测障碍拒绝',pending_depth_evidence:'待补深度证据',certified_endpoint:'落位已认证，路线另行检查',rejected_map_boundary:'地图边界拒绝'};
function extent(m){const pts=[[0,0],...m.path,...(m.target?[m.target.center,m.target.parking]:[])];let xs=pts.map(p=>p[0]),ys=pts.map(p=>p[1]);const lo=[Math.min(...xs),Math.min(...ys)],hi=[Math.max(...xs),Math.max(...ys)];return{center:[(lo[0]+hi[0])/2,(lo[1]+hi[1])/2],size:Math.max(4,hi[0]-lo[0]+1.5,hi[1]-lo[1]+1.5)}}
function drawMap(){const m=DATA[selected].estimated_map,c=map.getContext('2d'),e=extent(m),scale=720/e.size*zoom;const point=q=>[480+(q[0]-e.center[0])*scale+pan[0],360-(q[1]-e.center[1])*scale+pan[1]];c.fillStyle='#101d2c';c.fillRect(0,0,960,720);const bytes=atob(m.cells_b64),colors=['#152637','#3e596d','#3f997b','#d96d60'];for(let x=0;x<m.shape[0];x++)for(let y=0;y<m.shape[1];y++){const state=bytes.charCodeAt(x*m.shape[1]+y);if(!state)continue;const p=point([m.origin[0]+x*m.resolution,m.origin[1]+(y+1)*m.resolution]);c.fillStyle=colors[state];c.fillRect(p[0],p[1],m.resolution*scale+.5,m.resolution*scale+.5)}
const line=(ps,color,width)=>{if(ps.length<2)return;c.strokeStyle=color;c.lineWidth=width;c.beginPath();ps.forEach((p,i)=>{const q=point(p);i?c.lineTo(...q):c.moveTo(...q)});c.stroke()};line(m.path,'#8ee5ff',3);line(m.guidance||[],'#c28bff',2);if(m.prior_anchor.length){const p=point(m.prior_anchor);c.strokeStyle='#ffc46c';c.lineWidth=2;c.setLineDash([8,7]);c.beginPath();c.arc(...p,.5*scale,0,2*Math.PI);c.stroke();c.setLineDash([])}
if(m.target){const t=point(m.target.center),g=m.target.parking,p=point(g),state=m.target.certification_state;c.fillStyle='#ff70d9';c.beginPath();c.moveTo(t[0],t[1]-8);c.lineTo(t[0]+8,t[1]);c.lineTo(t[0],t[1]+8);c.lineTo(t[0]-8,t[1]);c.closePath();c.fill();c.font='20px sans-serif';c.fillText('T',t[0]+11,t[1]-8);c.strokeStyle=state==='certified_endpoint'?'#75e6a3':state.startsWith('rejected')?'#ff7b7b':'#ffe098';c.fillStyle=c.strokeStyle;c.lineWidth=3;c.beginPath();c.arc(...p,7,0,2*Math.PI);c.stroke();c.fillText('P',p[0]+10,p[1]-10);line([g,[g[0]+.35*Math.cos(g[2]),g[1]+.35*Math.sin(g[2])]],c.strokeStyle,3)}
const p=point(m.pose);c.fillStyle='#45aaf2';c.beginPath();c.arc(...p,7,0,2*Math.PI);c.fill();line([m.pose,[m.pose[0]+.35*Math.cos(m.pose[2]),m.pose[1]+.35*Math.sin(m.pose[2])]],'#ffffff',3)}
function drawCloud(){const m=DATA[selected].estimated_map,c=cloud.getContext('2d'),e=extent(m),height=+$('#height').value,scale=650/e.size;c.fillStyle='#101d2c';c.fillRect(0,0,960,720);const pts=m.cloud.filter(q=>q[2]>=height).map(q=>{const x=q[0]-e.center[0],y=q[1]-e.center[1],u=x*Math.cos(az)-y*Math.sin(az),v=x*Math.sin(az)+y*Math.cos(az);return{u,v,z:q[2]}}).sort((a,b)=>a.v-b.v);for(const p of pts){c.fillStyle=`hsl(${210-180*Math.min(1,p.z/1.15)},70%,65%)`;c.fillRect(480+p.u*scale,400+(p.v*Math.sin(tilt)-p.z*Math.cos(tilt))*scale,3,3)}$('#heightText').textContent=height.toFixed(3)+' m'}
function change(){const old=document.querySelector('video[style*="block"]');if(old)old.pause();selected=+$('#case').value;document.querySelectorAll('video').forEach((v,i)=>v.style.display=i===selected?'block':'none');const d=DATA[selected];$('#detail').textContent=`${d.case}：${d.outcome}；前沿投影间距 ${(d.gap_m*100).toFixed(1)} cm，横向 ${(d.lateral_m*100).toFixed(1)} cm，最终停靠姿态偏角 ${d.yaw_deg.toFixed(2)}°。`;$('#candidate').textContent='P状态：'+(LABEL[d.last_candidate.status]||d.last_candidate.status)+'；实际主动观察 '+d.active_observation_views+' 次；安全重放 '+(d.lease_replay_passed?'通过':'有拒绝')+'。';zoom=1;pan=[0,0];drawMap();drawCloud();$('#raw').textContent=JSON.stringify({summary:SUMMARY,case:d.case,statusFrames:d.stage2_status_frames,candidateFrames:d.stage2_candidate_frames,lastCandidate:d.last_candidate,leaseCommands:d.lease_nonzero_commands},null,2)}
$('#case').onchange=change;$('#height').oninput=drawCloud;$('#reset').onclick=()=>{zoom=1;pan=[0,0];drawMap()};
for(const [canvas,kind]of [[map,'map'],[cloud,'cloud']]){canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);drag={x:e.clientX,y:e.clientY,kind}};canvas.onpointermove=e=>{if(!drag||drag.kind!==kind)return;const dx=e.clientX-drag.x,dy=e.clientY-drag.y;drag.x=e.clientX;drag.y=e.clientY;if(kind==='map'){pan[0]+=dx*canvas.width/canvas.clientWidth;pan[1]+=dy*canvas.height/canvas.clientHeight;drawMap()}else{az+=dx*.012;tilt=Math.max(.1,Math.min(1.5,tilt+dy*.008));drawCloud()}};canvas.onpointerup=()=>drag=null;canvas.onpointercancel=()=>drag=null}map.onwheel=e=>{e.preventDefault();zoom=Math.min(8,Math.max(.4,zoom*Math.exp(-e.deltaY*.001)));drawMap()};window.stage2QA={caseCount:DATA.length,summary:SUMMARY};change();</script></html>'''
    body=body.replace("$('#candidate').textContent='P状态：'", "if(d.current_goal_category!==d.requested_goal_category)$('#detail').textContent+=' 当前仍为源点案板任务，后续冰箱段未执行。';$('#candidate').textContent='P状态：'")
    if summary['additional_attempts']:
        c=cases[-1]
        addition=f'''<div class="panel notice"><b>增量修订v2追加一次：</b>初轮06最终状态仍有小角度／短前缀可通过3D扫掠，原最小0.35 rad观察候选不能覆盖它们。v2增加0.06／0.10／0.16／0.24 rad观察候选及三维认证短步，给连续零指令设置8 s退出条件，并缓存同一实测深度帧的精确矩形最小值计算。123项检查通过。相同06初态再执行一次：终点位移{c['displacement_m']:.3f} m，主动观察{c['active_observation_views']}次，严格{c['strict']}／实用{c['practical']}。这是第5次开发执行，不并入v1四例分母；没有新增传感器、自由先验或未知格放行。</div>'''
        body=body.replace('<h2>逐例结果</h2>',addition+'<h2>逐例结果（v1四例＋v2单独追加）</h2>')
        body=body.replace('原4个失败初态各执行一次，无自动重试','4个旧初态：v1各一次，另追加同一06的v2一次；保留全部失败')
    report=a.output/'Femto_Stage2_Review.html';report.write_text(body)
    inventory={str(path.relative_to(a.output)):hashlib.sha256(path.read_bytes()).hexdigest()
               for path in [report,a.output/'summary.json',*[Path(c['render_folder'])/c['video']for c in cases]]}
    (a.output/'artifact_inventory.json').write_text(json.dumps(inventory,indent=2)+'\n')
    print(json.dumps(dict(summary=summary,report=str(report)),ensure_ascii=False))


if __name__=='__main__':main()
