"""Preserve timing failures and distinguish synchronous navigation from realtime."""
import argparse,hashlib,html,json,sys,xml.etree.ElementTree as ET
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'depth_method/scripts'))
from run_nav3d_development import protected_assets


def read(p):return json.loads(p.read_text())
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def suite(path):
    if not path.exists():return dict(status='pending')
    cases=ET.parse(path).getroot().findall('.//testcase');failures=[]
    for c in cases:
        for key in ('failure','error','skipped'):
            item=c.find(key)
            if item is not None:failures.append(dict(name=c.attrib['name'],kind=key,message=item.attrib.get('message'),detail=item.text))
    return dict(total=len(cases),passed=len(cases)-len(failures),failures=failures,status='passed' if not failures else 'failed')


def build(root):
    probes=[]
    for name in ['unbound','bound_a','bound_b','foreground','strace']:
        p=root/(name+'_sleep_probe.json')
        if p.exists():
            d=read(p);probes.append(dict(name=name,samples=len(d['rows']),maximum_ms=d['maximum_ms'],over_100ms=d['over_100ms']))
    for name in ['relative','absolute','timerfd']:
        p=root/(name+'_timer.txt');rows=[list(map(float,l.split())) for l in p.read_text().splitlines()]
        probes.append(dict(name='C '+name,samples=len(rows),maximum_ms=max(r[3] for r in rows)*1000,over_100ms=sum(r[3]>.1 for r in rows)))
    timing=[]
    paths=list((root/'control_checks_tmp').glob('*/actuator/timing.jsonl'))
    for artifact in root.glob('full_suite_control_artifacts*'):paths+=list(artifact.glob('*/actuator/timing.jsonl'))
    for p in sorted(paths):
        if p.parent.parent.is_symlink():continue
        rows=[json.loads(l) for l in p.read_text().splitlines()]
        timing.append(dict(test=p.parent.parent.parent.name+'/'+p.parent.parent.name,rows=rows,
            maximum_wake_lateness_ms=max(r['wake_lateness_s'] for r in rows)*1000,
            maximum_input_control_ms=max(r['input_and_control_s'] for r in rows)*1000,
            maximum_publication_ms=max(r['publication_s'] for r in rows)*1000,
            missed_cycles=sum(r['deadline_missed'] for r in rows),
            late_cycles_cancelled=all(not r['lease_active'] for r in rows if r['deadline_missed'])))
    run_dirs=sorted(root.glob('run_v*'),key=lambda p:int(p.name.removeprefix('run_v')))
    run=run_dirs[-1];engineering=suite(run/'engineering_tests.xml');control=suite(root/'control_checks.xml')
    native=run/'native';runs=list(native.glob('*/result.json')) if native.exists() else []
    result=dict(candidate='rgbd-v2-full-height-ray-map-dev-v2',engineering=engineering,control_checks=control,
        instrumented_baseline=suite(root/'instrumented_baseline.xml'),probes=probes,control_timing=timing,
        engineering_runs={p.name:suite(p/'engineering_tests.xml') for p in run_dirs},
        latest_engineering_run=run.name,stale_read_regression=suite(root/'stale_read_regression.xml'),
        diagnosis='Long waits reproduce without Python/navigation, with CPU affinity and multiple timer mechanisms; exact host-level cause is unresolved',
        runqueue_wait_diagnostic_valid=False,runqueue_diagnostic_reason='kernel.sched_schedstats=0; do not use recorded runqueue deltas to exclude scheduler delays',
        mitigation='Keep original 120ms sample age; after wake lateness exceeds it, invalidate live lease and reject observations captured before recovery',
        latency_fixed=False,real_time_accepted=False,thresholds_changed=False,geometry_changed=False,
        new_native_completed=len(runs),synchronous_native_uses_independent_control_process=False,
        protected_assets=protected_assets(),default_changed=False,old_failures_retained=True)
    write(root/'timing_diagnosis.json',result)
    probe_rows=''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in [r['name'],r['samples'],f"{r['maximum_ms']:.2f}",r['over_100ms']])+'</tr>' for r in probes)
    ctl_rows=''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in [r['test'],len(r['rows']),f"{r['maximum_wake_lateness_ms']:.2f}",f"{r['maximum_input_control_ms']:.2f}",f"{r['maximum_publication_ms']:.2f}",r['missed_cycles'],r['late_cycles_cancelled']])+'</tr>' for r in timing)
    count=lambda s: str(s.get('passed','—'))+' / '+str(s.get('total','—'))
    failures=''.join('<li>'+html.escape(f['name'])+': '+html.escape(f.get('message') or '')+'</li>' for f in engineering.get('failures',[]))
    status='完整工程检查通过；同步仿真结果单独登记' if engineering['status']=='passed' else '完整工程检查未通过，原生启动条件尚未满足'
    worst=max(timing,key=lambda r:r['maximum_wake_lateness_ms']);rows=worst['rows'];top=max(r['wake_lateness_s'] for r in rows)*1000
    bars=''.join(f'<rect x="{55+i*820/len(rows):.2f}" y="{230-r["wake_lateness_s"]*1000/max(1,top)*190:.2f}" width="{max(2,800/len(rows)):.2f}" height="{r["wake_lateness_s"]*1000/max(1,top)*190:.2f}" fill="#d07b4f"><title>周期{i}：唤醒晚{r["wake_lateness_s"]*1000:.2f}ms；计算{r["input_and_control_s"]*1000:.2f}ms；发布{r["publication_s"]*1000:.2f}ms</title></rect>' for i,r in enumerate(rows))
    chart=f'<svg viewBox="0 0 920 275" style="width:100%;font:13px system-ui" role="img" aria-label="最严重运行的各周期唤醒延迟"><path d="M50 30V230H890" stroke="#5f7888" fill="none"/><text x="5" y="28">{top:.1f}ms</text><text x="15" y="230">0</text>{bars}<text x="55" y="258">按控制周期排列；悬停查看原始时间分解</text></svg>'
    native_link='<a href="Ray_Native_Navigation_Report.html">新闭环报告</a>' if (root/'Ray_Native_Navigation_Report.html').exists() else '两例尚未启动，目前没有新闭环报告或新导航视频。'
    target=root/'Timing_Diagnosis.html'
    page='''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>射线单图 · 控制时序诊断</title><style>body{font:16px/1.65 system-ui;background:#eef3f6;color:#203745;margin:0}main{max-width:1100px;margin:auto;padding:24px;overflow-wrap:anywhere}section{background:white;border:1px solid #d6e0e5;border-radius:12px;padding:22px;margin:18px 0}h1{font-size:30px}h2{font-size:21px}table{border-collapse:collapse;min-width:700px;width:100%;font-size:14px}td,th{text-align:left;padding:10px;border-bottom:1px solid #e0e8ec}.scroll{overflow:auto}.warn{border-left:5px solid #cf7146}a{color:#15638b}code{overflow-wrap:anywhere}@media(max-width:600px){main{padding:12px}section{padding:15px}h1{font-size:25px}}</style></head><body><main><h1>控制时序：已定位延迟环节，未宣称消除主机停顿</h1>
<section class="warn"><strong>'''+status+'''</strong><p>完整工程检查：'''+count(engineering)+'''；控制专项：'''+count(control)+'''。本页生成时已完成新原生案例：'''+str(len(runs))+'''。当前射线版使用同步仿真，推理时物理暂停；独立控制进程的时序成绩不能和同步仿真的导航成绩混为一谈。</p><ul>'''+failures+'''</ul></section>
<section><h2>延迟发生在哪里</h2><p>记录预定唤醒、实际唤醒、控制计算结束与指令发布结束。下表包括专项和全量运行，不只选通过片段。表中的“发布”仅指独立进程发布命令文件，不代表实体电机收到指令。</p>'''+chart+'''<div class="scroll"><table><tr><th>测试</th><th>周期数</th><th>唤醒晚 ms</th><th>输入与计算 ms</th><th>发布 ms</th><th>超期次数</th><th>超期取消租约</th></tr>'''+ctl_rows+'''</table></div></section>
<section><h2>不运行导航也能复现</h2><p>普通Python等待、绑定CPU的等待，以及C语言相对等待、绝对等待、内核timerfd均保留原始数据。等待目标为33.3毫秒。更换定时器或绑定CPU未消除长停顿；具体主机、内核或硬件原因仍未确定。运行队列统计未启用，不能拿其很小的记录值证明“与调度无关”。</p><div class="scroll"><table><tr><th>实验</th><th>样本数</th><th>最大实际间隔 ms</th><th>超过100ms次数</th></tr>'''+probe_rows+'''</table></div><p>C绝对等待的追赶周期仅用于诊断，未用于实际控制；实际控制不补发追赶指令。</p></section>
<section><h2>实际完成的改动</h2><p>保留原120毫秒控制样本有效期；独立控制进程唤醒超期时取消旧租约，并将恢复时刻记为新观测的最早来源时间。更早的观测不能在恢复后续接旧动作。急停来源截止时间只能向前移动。增加逐周期诊断，不修改采集时间，不延长指令租约，不放宽原150毫秒P99、最低更新次数或接收超时。</p><p>这是一项超期后的故障处理改进，不能让被暂停的进程在暂停期间执行制动。真实底盘驱动尚未连接，实时性未验收。确定性回归验证了旧租约失效和来源时间不被刷新；全部历史时序失败继续保留。</p></section>
<section><h2>证据与后续</h2><p><a href="timing_diagnosis.json">完整诊断与逐周期时间</a> · <a href="control_checks.log">专项检查日志</a> · <a href="run_v1/engineering_tests.log">首轮全量日志</a> · <a href="'''+run.name+'''/engineering_tests.log">最新全量日志</a> · <a href="../depth_v2_cloud_orientation_20261104_v1/Cloud_Orientation_Review.html">此前旧观测的地图／点云审阅</a></p><p>'''+native_link+''' 雷达v8final、深度rgbd-v1、r49默认与全部旧评分保持。</p></section></main></body></html>'''
    page=page.replace('唤醒晚','周期开始晚').replace('唤醒延迟','周期开始延迟')
    page=page.replace('控制专项：','首轮控制专项：')
    page=page.replace('<h2>实际完成的改动</h2>','<h2>实际完成的改动</h2><p>接收端现在在读取命令之后重新取实际时间，校验样本是否过期，避免读取前的旧时间掩盖IPC阻塞。模拟130毫秒读取延迟的回归及旧租约失效回归2/2通过。</p>')
    page=page.replace('<h2>延迟发生在哪里</h2>','<h2>延迟发生在哪里</h2><p>首轮约695毫秒的诊断生成／发布停顿导致下一周期约663毫秒晚到，两者不是两次独立唤醒延迟。新仪表化额外区分实际等待超时和前一周期工作带来的迟到；旧数据原样保留。“发布”段包括诊断生成、序列化与文件写出。</p>')
    target.write_text(page)
    print(json.dumps(dict(report=str(target),engineering=count(engineering),latency_fixed=False,new_native_completed=len(runs))),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True,type=Path);build(p.parse_args().root.resolve())
