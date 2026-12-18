"""Read-only report of startup checks; never represents a native execution."""
import argparse
import hashlib
import html
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'depth_method/scripts'))
from run_nav3d_development import protected_assets


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')


def build(root):
    suite = ET.parse(root/'run_v1/engineering_tests.xml').getroot()
    cases = suite.findall('.//testcase')
    failures = [dict(name=c.attrib['name'], message=c.find('failure').attrib.get('message'),
                     detail=c.find('failure').text) for c in cases if c.find('failure') is not None]
    assert len(cases) == 1019 and len(failures) == 1
    loc = read(root/'route_localization.json')
    assert loc['passed'] and len(loc['queries']) == 8
    actuator = root/'full_suite_control_artifacts/test_control_process_ticks_and0/actuator'
    rows = [json.loads(l) for l in (actuator/'ticks.jsonl').read_text().splitlines()]
    stop = read(actuator/'emergency_stop.json')['time_s']
    active = [r for r in rows if r['wall_monotonic_s'] <= stop]
    intervals = [dict(time_s=b['wall_monotonic_s']-active[0]['wall_monotonic_s'],
                      interval_ms=(b['wall_monotonic_s']-a['wall_monotonic_s'])*1000)
                 for a, b in zip(active, active[1:])]
    source_files = ['depth_method/scripts/launch_femto_nav3d.py',
                    'depth_method/tests/test_depth_v2_native_wiring.py',
                    'depth_method/scripts/check_ray_route_localization.py',
                    'depth_method/scripts/audit_depth_v2_full_height.py',
                    'depth_method/scripts/report_ray_readiness_checks.py']
    assert not (root/'run_v1/native').exists()
    result = dict(status='native_preparation_failed_control_timing',
        navigation_candidate='rgbd-v2-full-height-ray-map-dev-v2',
        engineering=dict(total=len(cases), passed=len(cases)-len(failures), failed=len(failures), failures=failures),
        route_localization_queries=8, route_localization_passed=8, current_horizon_s=.4,
        timing=dict(independent_ticks_during_driver_pause=3, required_minimum_ticks=10,
                    maximum_pre_shutdown_interval_ms=max(r['interval_ms'] for r in intervals),
                    intervals=intervals, exact_external_wakeup_delay_cause_established=False,
                    runtime_timing_fix_claimed=False),
        packaging_fix='Include ray_raster.c in the actual native snapshot; isolated packaged import regression passed',
        control_and_geometry_parameters_changed=False, thresholds_changed=False,
        new_native_runs=0, new_model_calls=0, old_results_rewritten=False, default_changed=False,
        protected_assets=protected_assets(),
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in source_files})
    write(root/'completion_receipt.json', result)
    table=''
    for q in loc['queries']:
        label={'forward_0p6m':'前进0.6米','old_measured_docking_pose':'原停靠目标（部分路线）','old_planning_waypoint':'原子目标'}[q['role']]
        table += '<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in (
            q['case'], f"{q['time_s']:.1f}s", label, q['first_command'],
            f"{q['minimum_support']:.1f} / {q['required_support']:.1f}", '通过' if q['passed'] else '未通过'))+'</tr>'
    xmax=max(r['time_s'] for r in intervals)
    poly=' '.join(f"{65+r['time_s']/xmax*800:.2f},{265-r['interval_ms']/500*225:.2f}" for r in intervals)
    dots=''.join(f'<circle cx="{65+r["time_s"]/xmax*800:.2f}" cy="{265-r["interval_ms"]/500*225:.2f}" r="5" fill="#cf4d43"><title>{r["time_s"]:.3f}s：间隔{r["interval_ms"]:.2f}ms</title></circle>' for r in intervals)
    svg=f'<svg viewBox="0 0 930 310" role="img" aria-label="退出制动之前的控制更新间隔"><path d="M65 35V265H880" stroke="#647985" fill="none"/><path d="M65 197.5H880" stroke="#cf4d43" stroke-dasharray="5 5"/><text x="70" y="190">150ms参考线（原P99阈值）</text><text x="15" y="45">500</text><text x="25" y="265">0</text><text x="10" y="20">毫秒</text><text x="65" y="292">0</text><text x="775" y="292">{xmax:.2f}s</text><polyline points="{poly}" fill="none" stroke="#235e78" stroke-width="2"/>{dots}</svg>'
    text=f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>射线单图 · 启动检查结果</title><style>
body{{margin:0;background:#f1f5f7;color:#203b4a;font:16px/1.7 system-ui,sans-serif}}main{{max-width:1080px;margin:auto;padding:28px}}h1{{font-size:30px;line-height:1.3}}h2{{font-size:21px}}a{{color:#176789}}.card{{background:white;border:1px solid #d6e0e5;border-radius:12px;padding:22px;margin:18px 0}}.bad{{border-left:5px solid #cf4d43}}.stats{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}}.stats b{{display:block;font-size:28px}}.scroll{{overflow:auto}}table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{text-align:left;padding:10px;border-bottom:1px solid #e1e8ec;white-space:nowrap}}.muted{{color:#607786}}svg{{width:100%;font:13px system-ui}}code{{overflow-wrap:anywhere}}@media(max-width:650px){{main{{padding:12px}}.card{{padding:15px}}.stats{{grid-template-columns:1fr}}h1{{font-size:24px}}}}</style></head><body><main>
<p class="muted">DEPTH V2 · 2026-11-04 · STARTUP CHECKS</p><h1>射线单图：起步路线通过，控制时序仍未通过</h1>
<section class="card bad"><strong>本轮未启动原生导航。</strong><p>完整工程检查1018/1019项通过；驱动暂停约0.55秒的检查窗口内，独立控制循环只有3次更新，原要求至少10次。保留原150毫秒P99阈值、0.2秒接收超时及全部制动检查，没有跳过失败门。</p><p>绿色地图已为选定起步路线提供几何支持，当前RGB-D定位前视检查也通过；这些结果不能替代新闭环执行。</p></section>
<div class="stats"><div class="card"><b>1018 / 1019</b>全量工程检查</div><div class="card"><b>8 / 8</b>当前帧定位前视</div><div class="card"><b>0</b>新导航 / 新模型调用</div></div>
<section class="card"><h2>四个旧时刻、八个候选首动作</h2><p>使用原始RGB-D帧、原相机参数和原定位支持实现，不使用未来帧或GT。以下均通过原0.6支持门槛，范围为首动作接下来0.4秒；不保证整条路线未来始终可定位。原几何回放中八个首动作的租约与全部提前制动也已通过，两个停靠查询仍只有部分路线。</p><div class="scroll"><table><thead><tr><th>案例</th><th>时刻</th><th>查询</th><th>首动作[v,w]</th><th>支持 / 阈值</th><th>结果</th></tr></thead><tbody>{table}</tbody></table></div><p><a href="route_localization.json">逐帧来源、特征和前视采样记录</a></p></section>
<section class="card"><h2>停顿出现在控制唤醒时间</h2><p>未修改源码的初次复现1/2项通过；独立复测2/2通过，但随后全量仍失败，不能称为稳定修复。此次退出制动前最大控制间隔为{result['timing']['maximum_pre_shutdown_interval_ms']:.1f}毫秒。</p>{svg}<p>图中包含退出前全部实际控制记录；悬停可查看间隔。150毫秒横线是原P99阈值参考，图中点为单次间隔。本次测试先在更新次数要求处失败，没有执行到P99断言。</p><p>诊断采样中40次控制计算合计约7毫秒、41次诊断合计约17毫秒；单纯请求33.3毫秒的定时等待也出现267.3毫秒唤醒延迟。因此延迟可以在不运行导航代码时复现；具体外部调度原因尚未确认。</p><p><a href="run_v1/engineering_tests.log">完整失败日志</a> · <a href="timing_diagnosis.json">时序诊断</a> · <a href="detached_timing.log">独立复测日志</a></p></section>
<section class="card"><h2>已修复的原生打包问题</h2><p>实际案例快照此前只复制Python文件，遗漏<code>ray_raster.c</code>，会在射线内核初始化读取源码时失败。已统一启动器的快照清单并加入C源码；从隔离打包目录加载内核的新增回归检查通过。导航几何、速度、定位条件与控制源码未改。</p><p>准备过程中一次补丁未完整应用，已取消该次工程准备并保留记录；取消时原生执行0次。其后完整检查的唯一失败是上述控制时序检查。</p></section>
<section class="card"><h2>后续执行条件</h2><p>先定位并消除控制进程的长唤醒延迟，再在保留原阈值的条件下通过完整启动前检查；随后对门口05和连续转移01各执行一次原120秒预算，核验阶段二实际位移、连续子目标、阶段三、原评分与碰撞。</p><p><a href="../depth_v2_cloud_orientation_20261104_v1/Cloud_Orientation_Review.html">已有视频、同帧RGB叠点、修正镜像后的3D点云及射线地图</a>：该页面仍为旧执行视频和旧观测离线重算，本轮没有新录像。</p><p><a href="completion_receipt.json">本轮完整回执</a> · 雷达v8final、深度rgbd-v1、r49默认及旧评分均保持。</p></section></main></body></html>'''
    target=root/'Readiness_Check_Report.html'
    target.write_text(text)
    print(json.dumps(dict(report=str(target),checks=len(cases),passed=len(cases)-len(failures),new_native_runs=0),ensure_ascii=False))


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True,type=Path)
    build(p.parse_args().root.resolve())
