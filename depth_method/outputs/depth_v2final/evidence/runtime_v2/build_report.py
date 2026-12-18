"""Build a self-contained runtime evidence report, never navigation scores."""
from pathlib import Path
import datetime,html,json,statistics,hashlib
H=Path(__file__).resolve().parent;R=H.parents[2]
def read(name):return json.loads((H/name).read_text())
def escape(value):return html.escape(str(value))
def percentile(values,p):
    a=sorted(values);index=(len(a)-1)*p;lo=int(index);hi=min(len(a)-1,lo+1)
    return a[lo]+(a[hi]-a[lo])*(index-lo)
def metrics(values):
    return dict(n=len(values),median=statistics.median(values),p95=percentile(values,.95),maximum=max(values),total=sum(values))
def link(path,label):return '<a href="'+escape(path)+'">'+escape(label)+'</a>'
replay=read('full_paired_map_replay.json');cache=read('adapter_cache_audit.json');startup=read('worker_startup_result.json')
stress=read('control_stress_result.json');gate=read('full_engineering_gate.json');sources=read('engineering_source_sha256.json')
samples=[r for t in replay['trials'] for r in t['samples']]
combined={kind:{mode:metrics([s[mode]['wall_s'] for s in samples if s['rebuild']==flag])
    for mode in ['old','two','new']} for kind,flag in [('ordinary',False),('rebuild',True)]}
cache_metrics={mode:metrics([r[mode]['wall_s'] for r in cache['repeated_queries']]) for mode in ['old','new']}
probe_names=['native_zero_probe','native_clock_probe_v2','native_clock_probe_v3','native_clock_probe_v4',
    'native_step_diagnosis_v5','native_scene_clock_probe_v6','native_backend_clock_probe_v7','native_manual_dt_probe_v8']
probes=[]
for name in probe_names:
    root=H/name
    result_name=next((n for n in ['native_capability_probe.json','step_diagnosis.json','failure.json'] if (root/n).exists()),None)
    if result_name is None:raise RuntimeError('Probe not completed: '+name)
    probes.append(dict(name=name,result=result_name,data=json.loads((root/result_name).read_text())))
summary=dict(revision='rgbd-v2-runtime-execution-dev-v2',navigation_policy='rgbd-v2-staged-recovery-dev-v18',
    replay_frames=len(samples),saved_maps=sum(t['native_snapshot_checks'] for t in replay['trials']),combined=combined,
    geometry_equal=replay['passed'],cache=cache_metrics,startup=startup,stress=stress,
    runtime_source_files=sum(not p.startswith('depth_method/tests/') for p in sources),
    test_source_files=sum(p.startswith('depth_method/tests/') for p in sources),engineering_gate=gate,
    native_engine_attempts=len(probes),native_navigation_executions=0,new_model_calls=0,real_time_accepted=False,
    hardware_driver_connected=False,ordinary_frame_scope='map component, not end-to-end frame',
    source_manifest_sha256=hashlib.sha256((H/'engineering_source_sha256.json').read_bytes()).hexdigest(),
    built_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
(H/'measurement_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
rows=[]
for label,kind in [('普通帧（2571次）','ordinary'),('历史重建（10次）','rebuild')]:
    for mode,title in [('old','串行'),('two','2线程'),('new','4线程')]:
        d=combined[kind][mode];rows.append(f'<tr><td>{label}</td><td>{title}</td><td>{d["median"]:.4f}</td><td>{d["p95"]:.4f}</td><td>{d["maximum"]:.4f}</td></tr>')
stress_rows=''.join(f'<tr><td>{r["trial"]}</td><td>{r["readiness_wall_s"]:.3f}</td><td>{r["interval_p99_ms"]:.1f}</td><td>{r["minimum_updates_in_complete_550ms_window"]}/10</td><td>{r["expired_nonzero_writes"]}</td><td>未通过</td></tr>' for r in stress['trials'])
probe_notes=[
    '全局管理器时间与预期不匹配；1次零指令后停止。原结果空列表all([])误写单窗口通过，不采用该字段。',
    '接口选择错误，AttributeError；未进入执行。',
    '通用回调4步产生8次事件，时间不匹配后停止。',
    'PhysX聚合回调同样重复，时间不匹配后停止。',
    '仅步数诊断：场景含两个PhysicsScene，1次手动推进对应2次聚合回调；不能单凭此证明原因。',
    '按场景过滤未成功：实测所有回调scene_path=0，保留失败。',
    '后端配置频率查询未满足手动120Hz检查，初始化失败；原始错误保留。',
    '使用传入simulate的真实手动dt和后端独立步数；详情见原始结果。']
probe_rows=''.join('<tr><td>'+escape(p['name'])+'</td><td>'+escape(note)+'</td><td>'+link(p['name']+'/'+p['result'],'原始结果')+'</td></tr>' for p,note in zip(probes,probe_notes))
failure_items=''.join('<li><b>'+escape(f.get('name',f.get('test','check')))+ '</b><pre>'+escape(f.get('detail',''))+'</pre></li>' for f in gate['blocking_failures']) or '<li>本次全检无失败；长测和原生验收仍单独约束。</li>'
traces=[]
for i in range(1,4):
    records=[json.loads(line) for line in (H/f'protocol_stress_{i:02d}/actuator_writes.jsonl').read_text().splitlines()]
    base=records[0]['wall_monotonic_s']
    traces.append([[round(b['wall_monotonic_s']-base,5),round((b['wall_monotonic_s']-a['wall_monotonic_s'])*1000,3)] for a,b in zip(records,records[1:])])
chart_data=dict(traces=traces,rebuilds=[dict(trial=t['trial'],seq=s['sequence'],values=[s[m]['wall_s'] for m in ['old','two','new']]) for t in replay['trials'] for s in t['samples'] if s['rebuild']])
latest=probes[-1]['data']
latest_summary=escape(json.dumps({k:latest[k] for k in ['error','writes','physics_steps','actual_render_interleaving','capability_passed','backend_registry'] if k in latest},ensure_ascii=False,indent=2))
document='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>深度导航运行时优化 v2</title>
<style>body{margin:0;overflow-wrap:anywhere;background:#f2f5f8;color:#1b2939;font:16px/1.7 system-ui,sans-serif}main{max-width:1120px;margin:auto;padding:28px 20px}h1{font-size:31px;line-height:1.3}h2{font-size:22px;margin-top:34px}p{margin:12px 0}a{color:#155eaa}section,.card{background:white;border:1px solid #d9e2eb;border-radius:12px;padding:20px;margin:18px 0}.alert{background:#fff0e9;border-left:5px solid #c34422;padding:18px;border-radius:8px}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}.card{margin:0}.card b{display:block;font-size:27px;color:#135c73}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:9px;text-align:left;border-bottom:1px solid #e3e9ee;vertical-align:top}th{background:#f0f5fa}.scroll{overflow:auto}pre{font-size:12px;background:#edf2f7;white-space:pre-wrap;overflow-wrap:anywhere;padding:12px}code{overflow-wrap:anywhere}canvas{width:100%;height:270px;display:block;background:#f7fafc;border:1px solid #e1e8ee;box-sizing:border-box}.muted{color:#536579;font-size:14px}select{padding:7px;max-width:100%;margin:8px}li{margin:8px 0}svg{width:100%;height:auto} @media(max-width:650px){.cards{grid-template-columns:1fr}main{padding:18px 12px}h1{font-size:26px}section{padding:14px}td{min-width:82px}.alert{padding:12px}}</style>
<main><p class="muted">2026-11-07 · 独立运行时开发 · v18导航策略冻结</p><h1>缩短重建与启动等待，保留真实时序失败</h1>
<div class="alert"><strong>实时未通过；本轮新原生导航 0，新模型调用 0。</strong><br>本轮实现执行短通道、引擎线程驱动泵、全像素投影缓存、并行历史重建及有界异步归档。3次60秒控制长测仍超过原150毫秒P99门限。8次原生启动均为零指令检查或诊断，不计导航成绩；原生接口返回也不等于物理轮速反馈。</div>
<p><code>rgbd-v2-runtime-execution-dev-v2</code>，显式配置启用，未替换r49、rgbd-v1或雷达v8final。旧v18门口09三次通过仅保留为历史结果，没有记为本轮成绩。</p>
<div class="cards"><div class="card"><b>2581帧 / 520图</b>三段旧记录逐格一致</div><div class="card"><b>26.88 → 7.95秒</b>10次历史重建中位耗时，串行→4线程</div><div class="card"><b>8.32～9.62秒</b>3个新工作进程在原20秒内就绪</div></div>
<section><h2>本轮实际接线</h2>
<svg viewBox="0 0 1000 170" role="img" aria-label="采集、策略、执行短消息、控制进程、引擎驱动及异步归档"><defs><marker id="arrow" markerWidth="10" markerHeight="8" refX="9" refY="4" orient="auto"><path d="M0 0 L10 4 L0 8" fill="#34617d"/></marker></defs><g fill="#e8f2f7" stroke="#88a9bb"><rect x="10" y="30" width="140" height="65" rx="8"/><rect x="195" y="30" width="260" height="65" rx="8"/><rect x="500" y="30" width="210" height="65" rx="8"/><rect x="755" y="30" width="230" height="65" rx="8"/></g><g font-size="18" fill="#163b50" text-anchor="middle"><text x="80" y="60">RGB-D采集</text><text x="80" y="82">原始时间戳</text><text x="325" y="60">定位、建图、规划与原租约门</text><text x="325" y="82">全部门通过后发执行短消息</text><text x="605" y="60">原独立控制进程</text><text x="605" y="82">120ms样本 / 200ms反馈</text><text x="870" y="60">引擎线程写轮与物理推进</text><text x="870" y="82">可在协作等待时运行</text></g><g stroke="#34617d" stroke-width="2" marker-end="url(#arrow)"><path d="M150 63H190"/><path d="M455 63H495"/><path d="M710 63H750"/></g><text x="195" y="135" font-size="17" fill="#52667b">完整诊断、地图快照、原始帧归档 → 有界后台队列；异常显式上报，不静默丢弃</text></svg>
<p>执行短消息在原跟踪、当前视野、地面支持、运动租约、全部提前制动和任务期限检查之后发布，再生成完整诊断。原采集时刻、地图版本和epoch直接传递，不能因转发续期。接收端保持原斜坡与制动规则。</p>
<p>驱动泵在引擎线程运行，解除协作式render/admission等待对写轮的串行依赖；同步渲染、同线程卡顿仍会阻止它运行。尚未连接实机驱动，也未实现完整独立的最新观测局部快速再认证器。</p>
<div class="scroll"><table><tr><th>改动</th><th>约束与核验</th></tr><tr><td>历史投影4线程</td><td>最多8份任务在途；只计算纯投影，按原来源顺序由主线程提交。SLAM修订变化即拒绝混合提交。</td></tr><tr><td>原生投影2项缓存</td><td>完整深度、标定、自遮挡模板、时间与序号作为键；只读结果，不减少有效像素。9张旧真实深度、27次查询，7项输出数组完全一致。</td></tr><tr><td>冷启动隔离</td><td>独立相机工作进程仅隔离无用雷达地图依赖，原运动租约函数及advance的AST函数体保持；126份雷达发布源码不修改。</td></tr><tr><td>后台归档</td><td>地图数组在拥有者线程复制，一次压缩写盘；队列有界，异常传回，退出前排空。取消旧地图二次压缩读写。</td></tr></table></div></section>
<section><h2>全量旧数据上的地图组件配对</h2><p>基线为上一轮冻结运行时v1的编译投影；本轮对串行、2线程、4线程轮换测量顺序。所有2581帧的自由、占据、命中高度、证据时间及几何版本一致，另核对520份原生保存地图。原定位修正因果顺序和全部有效深度像素保留。此为组件回放，不是整例墙钟提速。</p>
<div class="scroll"><table><tr><th>样本</th><th>方式</th><th>中位 / 秒</th><th>P95 / 秒</th><th>最大 / 秒</th></tr>'''+''.join(rows)+'''</table></div>
<p class="muted">普通帧中位仍约52毫秒，长尾约294毫秒；4线程历史重建仍需数秒，不能覆盖为120毫秒内的新鲜控制证据。增量瓦片重建尚未实现。</p>
<label>历史重建事件 <select id="rebuild"></select></label><canvas id="rebuildChart"></canvas><p id="rebuildInfo" class="muted"></p>
<p>重复原生投影命中缓存的中位耗时 '''+f'{cache_metrics["old"]["median"]*1000:.2f} → {cache_metrics["new"]["median"]*1000:.2f}毫秒'+'''；缓存当前约23.7MiB，仅对同源重复查询有效。</p>
<p>'''+link('full_paired_map_replay.json','完整逐帧结果')+' · '+link('parallel_projection_source_sha256.json','投影源码哈希')+' · '+link('adapter_cache_audit.json','原生缓存等价审计')+'''</p></section>
<section><h2>3次60秒控制长测：全部保留失败</h2><p>使用真实控制子进程与协作驱动夹具，生产者暂停60秒；记录的是夹具API写入，不是原生机器人或实机。无自动重试。原要求P99&lt;150毫秒，550毫秒窗口至少10次更新。</p><div class="scroll"><table><tr><th>试次</th><th>就绪 / 秒</th><th>P99 / 毫秒</th><th>最少窗口更新</th><th>过期非零写入</th><th>结论</th></tr>'''+stress_rows+'''</table></div>
<label>试次 <select id="trace"><option value="0">1</option><option value="1">2</option><option value="2">3</option></select></label><canvas id="chart"></canvas><p id="traceInfo" class="muted"></p><p>鼠标移动可查看实际相邻写入间隔。虚线为原150毫秒门限。三次均确认过期后零写入、正确线程及最终停车；长停顿期间无法保证及时下发制动，不能以恢复后的零指令代替实时通过。</p>
<p>'''+link('control_stress_plan.json','预声明计划')+' · '+link('control_stress_result.json','全部长测结果')+'''</p></section>
<section><h2>工作进程启动与短消息</h2><p>三次全新工作进程在原20秒限制内就绪：'''+ ' / '.join(f'{r["ready_wall_s"]:.3f}秒' for r in startup['trials'])+'''。操作系统及库缓存未清空，检测器关闭、首帧为空白合成观测，无模型调用或运动。</p><p>短消息约682～685字节，完整报告约7.8KB；首帧短消息比完整报告早4.4～5.4毫秒，原始采集时刻和epoch一致。定位、建图、规划仍在策略工作进程中，短通道本身不解决它们的全部延迟。</p><p>'''+link('worker_startup_result.json','三次启动原始结果')+'''</p></section>
<section><h2>8次零指令原生检查与时间计数诊断</h2><p>各代码修订一次、无自动重试、GPU0、无SAM调用，不产生导航成功率。全部早期错误和日志保留。两个PhysicsScene和重复回调同时存在，但场景ID均为0，先前“由两个场景导致重复计时”的判断未获证明，不能写为已确认根因。</p><div class="scroll"><table><tr><th>检查</th><th>结果及限制</th><th>证据</th></tr>'''+probe_rows+'''</table></div><h3>最新后端计数核验</h3><pre>'''+latest_summary+'''</pre><p>手动推进间隔1/120秒、每次4步、原0.12秒样本和0.2秒反馈保持。后端配置频率的查询值与手动传入simulate的dt必须区分，原v7失败保留。没有通过检查就不执行非零导航；引擎API返回不代表真实轮子已响应。</p></section>
<section><h2>严格全检与版本边界</h2><p><strong>'''+f'{gate["passed"]}/{gate["total"]}通过，{gate["failed"]}项失败'+'''。</strong>本轮使用原all_checks门，无同步豁免。初次全检同为1556/1557，失败是暂停窗口仅7次更新（要求至少10次）；最终全检失败改为独立控制生产者暂停测试未读到非零→停车的完整序列。两次原始失败均保留，不重试刷通过。工程源码测试前后哈希一致。'''+f'{summary["runtime_source_files"]}份运行来源、{summary["test_source_files"]}份测试来源冻结。'+'''</p><ul>'''+failure_items+'''</ul><p>'''+link('full_engineering.log','全套检查日志')+' · '+link('full_engineering_gate.json','严格门结论')+' · '+link('initial_strict_checks/full_engineering_gate.json','初次失败（保留）')+' · '+link('engineering_source_sha256.json','完整源码清单')+' · '+link('preservation_final.json','默认与保护资产核验')+' · '+link('retained_inventory_metadata_check.json','旧v18及运行时v1文件元数据核验')+'''</p><p>雷达v8final、深度rgbd-v1、开发默认r49及旧失败不改；原速度、评分、4厘米余量、完整高度射线规则、固定起点证书、无倒车权限、45秒精调与120秒整例预算保持。</p>
<p>'''+link('../depth_v2_arrival_region_20261106_v18/Stability_Summary.html','旧v18三次导航报告与视频（历史）')+' · '+link('../depth_v2_runtime_latency_20261106_v1/Runtime_Latency_Report.html','上一轮运行时及旧失败（历史）')+'''</p></section>
<section><h2>尚需完成的优化</h2><ol><li>定位和执行快路径仍须分离；用最新RGB-D重新认证当前短轨迹，原120毫秒有效期内不合格就停车，不能续期旧认证。</li><li>历史重建进一步改为有版本的增量瓦片/子地图，建立完整的占据撤销、时间衰减及SLAM修正等价核验。</li><li>继续定位同核主机唤醒长停顿，接入真正独立写轮与硬件看门狗；当前协作驱动不提供OS实时保证。</li><li>原时序门和原生写入检查通过后，再跑旧失败case。v18门口09已稳定，继续保持冻结。</li></ol></section>
<p class="muted">报告中的耗时均按各自样本与范围解释；没有新增完整导航成绩、碰撞率或端到端加速结论。数据与交互脚本均内嵌，可离线查看。</p></main><script>
const data=__CHART_DATA__;
function context(id){const c=document.getElementById(id);c.width=Math.round(c.getBoundingClientRect().width);c.height=270;const x=c.getContext('2d');x.clearRect(0,0,c.width,270);x.font='14px system-ui';return x}
const rb=document.getElementById('rebuild');data.rebuilds.forEach((r,i)=>{const o=document.createElement('option');o.value=i;o.textContent=`旧试次${r.trial} / 帧${r.seq}`;rb.append(o)});
function rebuild(){const r=data.rebuilds[Number(rb.value)],ctx=context('rebuildChart'),max=Math.max(...r.values)*1.15;['串行','2线程','4线程'].forEach((label,i)=>{ctx.fillStyle=['#687a8f','#2c93b0','#217a66'][i];const w=r.values[i]/max*(ctx.canvas.width-170);ctx.fillRect(65,28+i*73,w,38);ctx.fillStyle='#193a50';ctx.fillText(label,8,53+i*73);ctx.fillText(r.values[i].toFixed(3)+' 秒',73+w,53+i*73)});document.getElementById('rebuildInfo').textContent=`旧试次${r.trial}，帧${r.seq}。三个方案使用同一真实深度来源，地图结果一致。`}
const trace=document.getElementById('trace');let points=[];
function draw(){const ctx=context('chart'),width=ctx.canvas.width;points=data.traces[Number(trace.value)];ctx.strokeStyle='#c44e32';ctx.setLineDash([8,6]);ctx.beginPath();ctx.moveTo(55,235-150/550*195);ctx.lineTo(width-20,235-150/550*195);ctx.stroke();ctx.setLineDash([]);ctx.strokeStyle='#167ca0';ctx.beginPath();points.forEach(([t,gap],i)=>{const x=55+t/61*(width-75),y=235-gap/550*195;i?ctx.lineTo(x,y):ctx.moveTo(x,y)});ctx.stroke();ctx.fillStyle='#193a50';ctx.fillText('间隔 ms',10,18);ctx.fillText('0',20,240);ctx.fillText('550',15,43);ctx.fillText('0s',50,260);ctx.fillText('60s',width-50,260);document.getElementById('traceInfo').textContent=`试次${Number(trace.value)+1}：${points.length}个实际相邻写入间隔，最大${Math.max(...points.map(p=>p[1])).toFixed(1)}毫秒。`}
document.getElementById('chart').addEventListener('mousemove',e=>{const c=e.currentTarget.getBoundingClientRect(),t=(e.clientX-c.left-55)/(c.width-75)*61;const p=points.reduce((a,b)=>Math.abs(a[0]-t)<Math.abs(b[0]-t)?a:b);document.getElementById('traceInfo').textContent=`试次${Number(trace.value)+1}：${p[0].toFixed(3)}秒，实际间隔${p[1].toFixed(3)}毫秒（原门限150毫秒）。`});
trace.addEventListener('change',draw);rb.addEventListener('change',rebuild);window.addEventListener('resize',()=>{draw();rebuild()});draw();rebuild();
</script></html>'''
document=document.replace('__CHART_DATA__',json.dumps(chart_data,separators=(',',':')).replace('</','<\\/'))
(H/'Runtime_Execution_Report.html').write_text(document)
print(json.dumps(dict(report='Runtime_Execution_Report.html',frames=len(samples),maps=summary['saved_maps'],gate=f'{gate["passed"]}/{gate["total"]}',new_native_navigation=0,real_time_accepted=False)))
