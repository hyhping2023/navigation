"""Architecture implementation evidence; historical video is labelled explicitly."""
import base64
import hashlib
import html
import json
from pathlib import Path

O=Path(__file__).resolve().parent
R=O.parents[2]
read=lambda p:json.loads(p.read_text())
gate=read(O/'engineering_04/engineering_gate.json')
assert gate['synchronous_checks_passed'] and not gate['blocking_failures']
arch=read(O/'implementation_validation.json')
native=read(O/'native_interface_validation.json')
replay=read(O/'archived_observation_validation.json')
integration=read(O/'integration_validation.json')
assert all(v['passed'] for v in [arch,native,replay,integration])
video=O.with_name('v4_basin_depth_continuity_20261118_v36')/'continuous_actual.webm'
media=read(video.with_suffix('.validation.json'))
assert media['passed'] and hashlib.sha256(video.read_bytes()).hexdigest()==media['video_sha256']
summary=dict(implementation=arch,native_interface=native,archived_observations=replay,integration=integration,
 engineering={k:gate[k] for k in ['total','passed','failed','applicable_total','applicable_passed',
                               'all_checks_passed','all_tests_executed','skipped','separate_control_results']},
 new_navigation_runs=0,new_model_calls=0,default_policy='v17',baseline='v36')
source_links=' · '.join('<a href="../../candidates/rgbd-v4-target-centered-v37/source/depth_method/rgbd_v4/'+n+'">'+n+'</a>'
 for n in ['navigation_core.py','basin_task.py','navigation_track.py','navigation_profile.py','navigation_diagnostics.py'])
doc=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>v37 架构优化与离线验证</title><style>body{{margin:0;background:#101824;color:#e6edf6;font:16px/1.75 system-ui}}main{{max-width:1120px;margin:auto;padding:24px 18px}}h1{{font-size:29px}}.card{{background:#1a2b40;border-radius:12px;padding:18px;margin:18px 0}}table{{width:100%;table-layout:fixed;border-collapse:collapse}}td,th{{padding:10px;border-bottom:1px solid #38506b;text-align:left;overflow-wrap:anywhere}}video{{width:100%;height:auto}}pre{{white-space:pre-wrap;overflow-wrap:anywhere}}a{{color:#a8ddff}}.flow{{display:flex;gap:9px;flex-wrap:wrap}}.flow span{{padding:10px;background:#29435f;border-radius:8px}}.scroll{{overflow:auto}}.scroll table{{min-width:730px}}</style><main>
<h1>v37 架构优化与离线验证</h1><p>已实现独立候选v37，父版本v36、旧实验及默认v17保留。本次新增导航0次、模型调用0次；当前结论是实现、工程回归与存档对照通过，尚未进行v37新的连续闭环。</p>
<div class="card"><p>完整工程全部{gate['total']}项执行：原始通过{gate['passed']}/{gate['total']}，同步导航适用检查{gate['applicable_passed']}/{gate['applicable_total']}通过。原独立控制进程检查仍执行并保留原始结果，未跳过；当前适用范围为暂停物理的单控制循环仿真，不代表实时或硬件验收。</p><p>22项新增针对性检查通过；6帧原始RGB-D通过原生控制器接口，阶段及目标切换为明确注入，不算导航成功。</p></div>
<h2>当前结构</h2><div class="flow"><span>同帧RGB-D / SAM</span><span>→ 一次测量</span><span>→ 稳定参考 + 当前身份（独立时钟）</span><span>→ 公共生命周期 + 盆体行为</span><span>→ 同一停车目标 / 路线 / 脱困续接</span><span>→ 原整机与全部提前制动</span></div>
<h2>修正与精简</h2><div class="scroll"><table><tr><th>问题</th><th>v37行为</th><th>核验</th></tr>
<tr><td>盆体专用停车点无法被公共脱困解析</td><td>案板和盆体均使用同一图坐标锚定停车记录，脱困选择、终点检查和续接读取同一目标。</td><td>已有目标时，脱困要求终点可续接；不可续接则不选择该动作。选择不计作实际应用。</td></tr>
<tr><td>观察完成掩盖统一参考未建立</td><td>先提交参考再切换阶段。完整前壁中心可用时使用front_extent；不足时显式冻结stopped_mask_depth参考，后续检测不移动该点。缺少有效来源则继续原观察流程。</td><td>完整、窄深度范围降级、缺失来源、后续观测保持参考等分支通过。</td></tr>
<tr><td>多层跟踪重复测量</td><td>盆体跟踪继承由9层降为5层；同帧测量结果在几何提交、身份和掩码点云之间共享。</td><td>完整检测的两次目标测量变为一次，三次投影调用变为一次；没有速度百分比宣称。</td></tr>
<tr><td>构造后立即替换后端</td><td>通过工厂一次创建最终定位、地图、检查器和目标；跨目标仍保留地图与定位。</td><td>构造调用追踪与案板→盆体目标切换检查通过。</td></tr>
<tr><td>历史策略和配置叠加</td><td>新入口只使用一份公共控制核心与独立盆体行为；当前配置展开保存，不依赖32层历史覆盖。8份历史盆体策略与原测试保留。</td><td>数值配置与v36逐项相同；10个原运动方法及原有符号运动认证AST一致。</td></tr>
<tr><td>日志重复及“目标确认”含义混杂</td><td>执行包保持完整格式；归档共享重复字段，提供无损读取与旧格式导出。另列旧几何新鲜度、当前身份和到达条件。</td><td>原1277帧逐帧无损还原，JSON体积减少{replay['diagnostic_reduction_fraction']*100:.1f}%。</td></tr></table></div>
<h2>真实存档数值对照</h2><p>使用原v36的768/773停稳观测对，新的测得参考点最大差异{replay['measured_reference_max_error_m']:.3g}米；28个实际深度续跟帧匹配点数逐一完全一致。原语义、参考几何及当前深度分别保留来源编号与时间，不刷新旧时间，不生成自由格。</p><p>旧1277帧JSON序列化体积（不含换行）{replay['expanded_json_bytes']/1e6:.2f}MB，新共享结构{replay['compact_json_bytes']/1e6:.2f}MB，可逐帧还原全部字段。此数字是存档对照，不是推理或仿真运行速度改善。</p>
<h2>原v36连续闭环视频：对照资料</h2><p>以下是此前v36的实际完整视频，非v37新执行结果。{media['width']}×{media['height']}、{media['fps']}fps、{media['duration_s']:.1f}秒，直接嵌入。左RGB，右深度/SAM/近期与长期地图。</p><video controls playsinline preload="metadata" src="data:video/webm;base64,{base64.b64encode(video.read_bytes()).decode()}"></video>
<h2>保留边界和尝试记录</h2><p>速度、余量、量程、地图、定位融合、恢复预算、到达评分与物理运动认证保持。新候选保留旧架构的原生基础类和历史回归模块；本次没有宣称彻底移除所有历史继承，也没有把离线旧状态回放当作新动作结果。</p><p>首次迁移发现配置导入局部变量遮蔽，修正后原相关回归通过；存档回放发现共享测量被旧参考姿态覆盖，补上跨观察姿态用例并修正。首次失败、两次旧观测尝试及所有工程回执均保留。工程02功能已通过，但回执登记早于描述元数据更新，不能用于最终准入。工程03另有一个原V2路径规划断言失败；相关旧版实现与v36逐字一致，原测试和断言不改的三次诊断复现均通过，原失败没有记录路线原因，无法确认其根因。没有豁免该检查；最终再次完整执行全部检查，以当前登记严格匹配的工程04作为准入，未改写旧回执。</p>
<p>同帧完整几何、当前身份与真实障碍检查仍相互独立。近期/长期地图、当前深度与最终运动认证保留。离线准备的case12仅用于兼容性核验，下次实际运行须使用新输出重新prepare。</p>
<p>{source_links}</p><p><a href="../v4_basin_depth_continuity_20261118_v36/index.html">原v36全部实验报告</a> · <a href="archived_observation_validation.json">存档对照凭证</a> · <a href="integration_validation.json">集成凭证</a></p>
<details><summary>完整实现与核验数据</summary><pre>{html.escape(json.dumps(summary,ensure_ascii=False,indent=2))}</pre></details></main></html>'''
(O/'index.html').write_text(doc)
(O/'report_content_receipt.json').write_text(json.dumps(dict(passed=True,html_sha256=hashlib.sha256(doc.encode()).hexdigest(),
    embedded_video_is_original_v36=True,video_sha256=media['video_sha256'],navigation_runs=0),indent=2)+'\n')
print(json.dumps(dict(report=str(O/'index.html'),bytes=len(doc.encode()),navigation_runs=0)))
