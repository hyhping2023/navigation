"""Consolidate final selection, architecture, evidence and truthful limitations."""
from pathlib import Path
import datetime,hashlib,html,json,re
F=Path(__file__).resolve().parent;R=F.parents[2];D=R/'depth_method';REL=D/'releases/rgbd-v2final'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
receipt=read(F/'evidence/v18/delivery_receipt.json');runtime=read(F/'evidence/runtime_v2/measurement_summary.json')
freeze=read(F/'freeze_receipt.json');config=read(D/'config/method_v2final.json')
assets=['depth_method/assets/validation/full36_cases.json','depth_method/scenes/classroom_femto_nav.usda',
        'depth_method/config/method_v2final.json','depth_method/config/method.json']
release=dict(selected_version='rgbd-v2final',policy_revision=config['revision'],
    release_kind='frozen_synchronous_simulation_baseline_not_hardware_or_realtime_acceptance',
    source_manifest_sha256=sha(REL/'source_sha256.json'),entry_sha256=sha(D/'scripts/run_v2final.py'),
    required_assets_sha256={name:sha(R/name) for name in assets},
    frozen_source_files=348,navigation_algorithm_changed=False,parameters_changed=False,
    infrastructure_change='Original scene input relocated, content unchanged; source_changes.json records launcher path-only patch',
    independent_runtime_v2_selected=False,real_time_accepted=False,hardware_accepted=False,
    broad_navigation_acceptance=False,created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
if (REL/'release.json').exists():release['created_utc']=read(REL/'release.json')['created_utc']
write(REL/'release.json',release)
selection=dict(schema_version=2,selected_version='rgbd-v2final',policy_revision=config['revision'],
    registered_date='2026-11-08',release_status=release['release_kind'],
    config='config/method_v2final.json',default_config='config/method.json',launcher='scripts/run_v2final.py',
    frozen_source='releases/rgbd-v2final/source',source_manifest='releases/rgbd-v2final/source_sha256.json',
    release_manifest='releases/rgbd-v2final/release.json',summary='outputs/depth_v2final/index.html',
    evidence='outputs/depth_v2final/evidence/v18',
    runtime_research='outputs/depth_v2final/evidence/runtime_v2',runtime_research_selected=False,
    sensors='one nominal fixed Femto RGB-D',lidar_used=False,GT_policy_input=False,
    mapping='Planar RGB-D keyframe pose graph with3D measured endpoints and full-height ray column2D map; not full6DoFSLAM',
    usd_collision_band_m=[.04132135957479477,1.035],xy_grid_m=.05,horizontal_margin_m=.04,
    full_volume_free_proof=False,unknown_traversable=False,reverse_allowed=False,
    fixed_origin_verified_start_radius_m=.50,fixed_start_low_bound_m=.02,start_certificate_rolls=False,
    distinct_cases_verified=1,case='door_cold_start_09',trials=3,strict_successes=3,contacts=0,
    evidence_inherited_not_new_evaluation=True,new_navigation_runs=0,
    real_time_accepted=False,hardware_accepted=False,full36_accepted=False,
    radar_release='v8final',radar_release_changed=False,
    previous_depth_release_registry='releases/rgbd-v1/final_selection.json',
    old_depth_experiment_cleanup_authorized=True,cleanup_receipt='outputs/depth_v2final/cleanup_receipt.json')
write(D/'final_selection.json',selection)
write(D/'development_selection.json',dict(selected_development='rgbd-v2final',policy_revision=config['revision'],
    config=selection['config'],entry=selection['launcher'],summary=selection['summary'],
    frozen=True,real_time_accepted=False,old_r49_default_superseded_by_user_finalization=True,
    full_navigation_accepted=False,final_selection='final_selection.json'))
write(D/'stage2_navigation_selection.json',dict(selected_version='rgbd-v2final',policy_revision=config['revision'],
    final_selection='final_selection.json',entry=selection['launcher'],real_time_accepted=False))
summary=dict(final_selection=selection,final_navigation=receipt,unaccepted_runtime_study=runtime,
    current_state='Known-case synchronous functional baseline frozen; independent realtime and hardware remain unaccepted',
    cleanup_scope='Earlier depth experiment raw results deleted, retaining final v18 and last runtime failure evidence; historical numeric statements remain in history/registration_summary.json',
    no_new_evaluation_performed=True)
write(F/'System_Summary.json',summary)
trials=receipt['trials']
table=''.join(f'<tr><td>{r["trial"]}</td><td>{r["sim_seconds"]:.1f}</td><td>{r["wall_seconds"]:.1f}</td><td>{r["gap_cm"]:.2f}</td><td>{r["lateral_cm"]:.2f}</td><td>{r["yaw_deg"]:.2f}</td><td>通过 / 0接触</td></tr>' for r in trials)
media=''
for i in range(1,4):
    prefix=f'door_cold_start_09__trial_{i:02d}'
    media+=f'<section><h2>最终验证 {i}：门口09</h2><video controls preload="metadata" src="evidence/v18/media/{prefix}.mp4"></video><p>既有完整录制，非本次重新运行；三次为同一个已知起点。</p><div class="images"><figure><img loading="lazy" src="evidence/v18/{prefix}_camera_points.png"><figcaption>实际相机方向与区间点云</figcaption></figure><figure><img loading="lazy" src="evidence/v18/{prefix}_staging_map.png"><figcaption>实际阶段二地图与预停靠位置</figcaption></figure><figure><img loading="lazy" src="evidence/v18/{prefix}_obstacles.png"><figcaption>高度区间内障碍</figcaption></figure></div></section>'
document='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>rgbd-v2final 最终冻结与系统总结</title><style>body{margin:0;background:#f2f5f8;color:#203146;font:16px/1.75 system-ui;overflow-wrap:anywhere}main{max-width:1120px;margin:auto;padding:30px 20px}h1{font-size:32px;line-height:1.35}h2{font-size:23px}section{background:white;border:1px solid #dce5ed;border-radius:12px;padding:22px;margin:20px 0}.note{background:#fff2df;border-left:5px solid #c87812;padding:18px}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}.card{background:white;padding:18px;border:1px solid #dce5ed;border-radius:10px}.card strong{display:block;font-size:24px;color:#126a72}table{width:100%;border-collapse:collapse;font-size:14px}td,th{padding:10px;border-bottom:1px solid #dce5ed;text-align:left}th{background:#edf3f8}.scroll{overflow:auto}a{color:#1262a9}pre{white-space:pre-wrap;background:#edf3f8;padding:14px;overflow-wrap:anywhere}video{width:100%;max-height:650px;background:#10212e;border-radius:8px}.images{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}figure{margin:0}img{width:100%;border:1px solid #dce5ed}figcaption,.muted{font-size:14px;color:#52677c}li{margin:8px 0}@media(max-width:650px){main{padding:18px 12px}h1{font-size:26px}section{padding:14px}.cards,.images{grid-template-columns:1fr}td{min-width:70px}}</style><main>
<p class="muted">2026-11-08 · 用户要求固定最终版并清理前置实验结果</p><h1>深度导航最终冻结版：rgbd-v2final</h1>
<div class="note"><strong>固定的是工程与同步仿真基线，并非实机或实时验收通过版本。</strong><br>默认采用已在门口09同一起点连续三次通过的v18策略。后续运行时v2优化保留为未验收研究，不默认启用。此次只冻结、整理和清理，没有重新仿真或重新计分。</div>
<div class="cards"><div class="card"><strong>v18策略 / 348份源码</strong>参数与导航算法冻结</div><div class="card"><strong>同一已知起点 3/3</strong>严格通过，接触0</div><div class="card"><strong>实时仍未通过</strong>全36例与实机未验收</div></div>
<section><h2>唯一入口与版本关系</h2><p>统一入口 <code>depth_method/scripts/run_v2final.py</code>，唯一登记 <code>depth_method/final_selection.json</code>，默认配置 <code>config/method.json</code> 与 <code>config/method_v2final.json</code> 逐字一致。执行使用 <code>releases/rgbd-v2final/source</code> 的冻结源码，避免误用工作区研究代码；内部策略修订仍保留原v18来源号。</p><p>雷达版继续是 <strong>v8final</strong>。深度旧rgbd-v1登记移到 <code>releases/rgbd-v1/final_selection.json</code>，不再作为当前深度入口。记忆导航、WAM和原始场景/模型未清理。</p><pre>our_method/.venv/bin/python depth_method/scripts/run_v2final.py --mode verify
our_method/.venv/bin/python depth_method/scripts/run_v2final.py --mode prepare --output depth_method/run/final_door09 --case-id door_cold_start_09</pre><p>verify和prepare不启动模型或运动。native入口保留原严格检查要求，既有三次成绩不自动豁免新运行的工程检查。</p></section>
<section><h2>完整导航pipeline</h2><ol><li><strong>采集与定位：</strong>单固定Femto提供RGB及真实尺度深度。RGB-D里程计与平面关键帧位姿图做定位/闭环，保留3D测量并随图修正重建。当前并非完整6DoF SLAM，也不是RTAB-Map或nvblox。</li><li><strong>3D到单张2D地图：</strong>采用当前USD机器人模型的非轮胎实体完整长方体，Z为41.321～1035毫米，XY约576×475毫米，水平4厘米余量。全部有效深度终点先按真实Z裁剪，再写入5厘米XY格；地板不向上投影。深度射线与该列高度区间有正长度交集时提供自由证据，区间内任一在期终点否决该列。未观测区域仍为未知，不把整列体积完全测空当作已证明。</li><li><strong>阶段一：</strong>在设置端核验的固定起点0.50米范围内环视；20毫米起的净空和支撑证书固定在原起点，不随机器人移动，实测障碍仍否决。</li><li><strong>目标识别：</strong>真实SAM3.1识别冰箱/水槽/砧板等已实现类别，身份确认与停靠可达性分离；结合当前深度、多来源表面、外沿及法向生成可接近目标。</li><li><strong>阶段二：</strong>单图上的SE(2)车体路径搜索，按当前完整矩形扫掠、定位支持和原生租约执行认证前缀，快速接近前缘约50厘米的预停靠区域，为精调保留空间。目标位置依据实测外沿，不凭标签中心深入实体。</li><li><strong>阶段三：</strong>停稳交接并取得至少3个新来源/0.3秒，再对中、转正和法线接近；保留外侧8厘米对中通路、原到达窗口及近期语义确认，末端要求停车租约。45秒精调与120秒整例预算不变。</li></ol><p>阶段二/三不倒车；不读取GT或场景几何到策略，不扩大起点证书，不把预测可见性写绿。全部提前制动与原速度、评分保持。名义2.5厘米相对位姿预算不是实机误差保证。</p></section>
<section><h2>最终功能证据及范围</h2><p>三次均为旧门口09、同一个已知初态、固定v18源码。累计2581帧、409次真实SAM、2224条非零指令，原始来源及全部提前制动已核验。不是三个独立case、留出集、全36例或实机验收。</p><div class="scroll"><table><tr><th>试次</th><th>仿真秒</th><th>墙钟秒</th><th>前缘间距cm</th><th>横向cm</th><th>偏角°</th><th>原评分</th></tr>'''+table+'''</table></div><p>推理时仿真暂停，仿真时间远小于墙钟时间；不能用这些成绩证明真实机器人连续实时运行。</p><p><a href="v18_3d_review.html">原完整点云/地图/视频审阅报告（历史冻结内容）</a> · <a href="evidence/v18/delivery_receipt.json">原功能结果及来源回执</a></p></section>
'''+media+'''
<section><h2>运行时优化：保留研究，不替换最终执行方式</h2><p>最新研究实现执行短通道、引擎协作驱动、全像素投影缓存、有界异步归档和4线程历史重建。旧三段2581帧、520份地图逐格相同；10次历史重建中位26.88→7.95秒，普通帧约52.4毫秒，三次新工作进程8.32～9.62秒在原20秒内就绪。这是组件配对，不是新闭环或整例墙钟提速。</p><p><strong>实时仍失败：</strong>三次60秒长测P99约272/264/273毫秒，高于原150毫秒；550毫秒最差窗口3/4/3次更新，低于原10次。两轮全检均1556/1557，但失败项不同：初次暂停窗口7次更新，最终未读到非零→停车完整序列。8次零指令原生检查保留全部错误，最新仍请求4步却计数增加8步，根因未证明。</p><p>相机标定仍为名义仿真设置，尚未接实机写轮/硬件看门狗；完整最新观测局部快速再认证与增量瓦片尚未实现。研究版新运动导航0例、新模型调用0。原120毫秒样本/200毫秒反馈及所有阈值没有放宽。</p><p><a href="runtime_review.html">原运行时研究报告与交互曲线</a> · <a href="evidence/runtime_v2/control_stress_result.json">三次长测原结果</a> · <a href="evidence/runtime_v2/full_engineering_gate.json">原最终失败门</a> · <a href="evidence/runtime_v2/native_manual_dt_probe_v8/native_capability_probe.json">原生计数失败</a></p></section>
<section><h2>清理规则与历史结论</h2><p>按用户本次明确要求，删除前置深度实验的逐帧结果、诊断、中间报告和重复快照，只保留最终v18直接证据与最后运行时研究失败。旧失败与阶段结论保留在小体积历史登记中，删除原始结果不等于它们未发生或已修复。原报告内的旧路径/旧默认版本描述属于生成时状态，当前唯一版本以本页和final_selection.json为准。</p><p>旧实验目录中的仿真场景、36例初态、V1保护源码登记及两份回归参考源码已迁出为正式资产，不随结果删除。</p><p><a href="cleanup_receipt.json">删除清单与数量回执</a> · <a href="cleanup_plan.json">逐目录清理范围</a> · <a href="history/registration_summary.json">全部旧版本登记及失败摘要</a> · <a href="System_Summary.json">机器可读完整总结</a> · <a href="verification.json">冻结/入口/资产核验</a></p></section>
</main></html>'''
cleanup=read(F/'cleanup_receipt.json')
notice=('清理已完成：核验'+str(cleanup.get('deleted_targets',0))+'个前置结果/登记项均已删除。' if cleanup.get('status')=='complete' else '清理进行中：最终版已冻结，前置原始结果正在删除；完成状态以cleanup_receipt.json为准。')
document=document.replace('<main>','<main><p class="muted">'+html.escape(notice)+'</p>',1)
(F/'index.html').write_text(document)
block='''<!-- depth-final-20261108:begin -->
## 当前深度最终冻结版：rgbd-v2final（2026-11-08）

- 用户明确要求“总结全部、固定最终版、删除前置全部实验结果”，本条覆盖旧深度实验结果必须永久保留及r49/rgbd-v1默认选择的要求。仅清理depth_method前置实验结果；雷达v8final、memory-bench、WAM、场景、权重及源码保留。
- 唯一深度入口 `depth_method/scripts/run_v2final.py`；登记 `depth_method/final_selection.json`；`config/method.json`与`config/method_v2final.json`相同。348份冻结源码来自原v18三次记录，只迁移启动器场景输入路径，算法和参数不改；固定执行 `releases/rgbd-v2final/source`，不使用未验收的独立运行时v2作默认。原V1登记移到`releases/rgbd-v1/final_selection.json`。
- 单固定Femto RGB-D、平面关键帧图加3D测量、41.321～1035毫米实体高度内终点裁剪/射线相交、5厘米单图、4厘米水平余量、固定起点0.50米/20毫米证书、SAM3.1及分阶段预停靠/对中精调保持；未知不自动放行、不倒车、无GT输入、原评分与45/120秒预算不变。不是完整6DoF SLAM。
- 原同一旧门口09三次严格3/3、零接触；2581帧/409SAM/2224非零已核验。为继承证据，非新评测/多case/留出集/全36例/实机验收。最后运行时研究保留：2581帧/520图等价、重建中位26.88→7.95秒；两轮1556/1557及三次60秒P99约272/264/273毫秒、请求4步计数8步失败不抹去。实时、硬件与广泛导航仍未通过。
- 总结与三段视频/点云/地图：`depth_method/outputs/depth_v2final/index.html`；功能证据在`evidence/v18`，最后未验收运行时在`evidence/runtime_v2`；旧版本结论在`history/registration_summary.json`，删除回执`cleanup_receipt.json`。旧深度结果路径已按用户要求删除，不再据失效的旧路径找默认版本。
<!-- depth-final-20261108:end -->'''
for name in ['AGENTS.md','README.md']:
    p=R/name;s=p.read_text()
    s=re.sub(r'<!-- (?P<tag>depth-[\w-]+):begin -->.*?<!-- (?P=tag):end -->\s*','',s,flags=re.S)
    if name=='README.md':
        a=s.find('2026-11-01独立**深度v2第一轮实现**');b=s.find('2026-10-29 用户将当前 v15',a)
        if a>=0 and b>a:s=s[:a]+s[b:]
    if name=='AGENTS.md':
        a=s.find('## 深度 v2 分层地图设计与实现计划');b=s.find('## WAM-Nav 详细报告',a)
        if a>=0 and b>a:s=s[:a]+s[b:]
    first,rest=s.split('\n',1);p.write_text(first+'\n\n'+block+'\n\n'+rest.lstrip())
(D/'README.md').write_text('''# 深度导航最终冻结版 rgbd-v2final

当前最终版为v18导航策略的冻结同步仿真基线，唯一登记：[final_selection.json](final_selection.json)。固定348份来源，只迁移启动器场景路径，算法和参数不变。独立运行时v2仍未通过，未作为默认执行方式。

完整总结、三段视频、点云、地图、结果和清理回执：[最终报告](outputs/depth_v2final/index.html)。

当前流程：单固定Femto RGB-D → 平面关键帧SLAM和3D测量 → 实体41.321～1035毫米高度内终点裁剪、射线相交形成5厘米单图 → SAM3.1与实测外沿目标 → 阶段一固定起点环视 → 阶段二约50厘米预停靠 → 阶段三对中、转正、法线接近与停车确认。保持4厘米水平余量、未知不自动可走、阶段二/三不倒车、无GT输入及全部提前制动。不是完整6DoF SLAM。

原门口09同一起点三次严格通过、零接触，仅是已知case的同步功能证据。不是全36例、留出集、实机或墙钟实时验收。本次定版没有新增导航运行、模型调用或重新计分。

唯一入口 [run_v2final.py](scripts/run_v2final.py) 使用 [冻结源码](releases/rgbd-v2final/source)。配置 [method_v2final.json](config/method_v2final.json) 与默认 [method.json](config/method.json) 完全一致，内部修订号保留v18来源。工作区其余开发配置和旧脚本属于历史研究，不代表当前选择。

```bash
our_method/.venv/bin/python depth_method/scripts/run_v2final.py --mode verify
our_method/.venv/bin/python depth_method/scripts/run_v2final.py --mode prepare --output depth_method/run/final_door09 --case-id door_cold_start_09
```

verify/prepare不启动模型或运动；native仍需匹配当前冻结来源的严格all_checks回执，旧三次成功不自动豁免检查。没有将实时失败改成通过。

最新研究保留执行短通道、缓存、后台归档与并行重建，但两轮检查1556/1557；三次60秒控制长测P99约272/264/273毫秒，原要求150毫秒；原生4步/8步计数不一致仍未解决。硬件写轮、局部快速再认证与增量瓦片未完成。详见最终报告。

前置深度实验原始结果按2026-11-08用户要求删除，仅保留最终功能证据及最后运行时失败证据。小体积旧版本登记和失败结论保留在[历史摘要](outputs/depth_v2final/history/registration_summary.json)。必要场景与案例输入迁到scenes/、assets/validation/；旧报告生成器可能不再能重跑。雷达v8final、记忆/WAM项目、源码和模型不清理。旧rgbd-v1登记见[兼容归档](releases/rgbd-v1/final_selection.json)，它不是当前深度版。
''')
write(F/'summary_prepared.json',dict(selected_version='rgbd-v2final',report_sha256=sha(F/'index.html'),
    release_manifest_sha256=sha(REL/'release.json'),selection_sha256=sha(D/'final_selection.json'),
    cleanup_not_yet_executed=read(F/'cleanup_receipt.json').get('status')!='complete',native_navigation_runs=0,new_model_calls=0))
print(json.dumps(dict(summary='depth_method/outputs/depth_v2final/index.html',selected='rgbd-v2final',real_time_accepted=False)))
