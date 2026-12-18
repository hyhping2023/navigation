# 唯一当前雷达版：v8final

基于本版的独立无雷达工程原型见 [depth_method/rgbd-v1](../depth_method/README.md)。它仅接收RGB和实测深度，保留三阶段，尚未通过完整导航验收；本目录默认版本与冻结源码保持v8final。

2026-10-29 用户确定 **`v8final`** 为唯一当前雷达版。其来源为 `v7.6-r16-targeted-startup-observations-v15`；保留三阶段方案、全部算法参数与126份冻结运行源码，仅更改版本元数据及正式入口。当前发布以[版本登记](final_selection.json)和[发布说明](docs/V8FINAL.md)为准。旧 v15 名称只用于来源追溯。

| 用途 | 入口 |
|---|---|
| 唯一正式启动器 | [run_v8final.py](scripts/run_v8final.py)，固定加载v8final |
| 默认配置／版本配置 | [method.json](config/method.json)／[method_v8final.json](config/method_v8final.json)，内容完全一致 |
| 继承的v15冻结结果与内嵌视频 | [四例报告](outputs/startup_information_20261028_v5/index.html)／[完成回执](outputs/startup_information_20261028_v5/completion_receipt.json) |
| 使用规则／版本演进 | [工作区AGENTS.md](../AGENTS.md)／[迭代记录](docs/V76_ITERATIONS.md) |
| 本次版本登记校验 | [v8final校验记录](docs/v8final_validation_20261029.json) |

本目录发布主线为 **v8final 三阶段方案**。默认配置 [method.json](config/method.json) 与 [method_v8final.json](config/method_v8final.json) 完全一致。来源配置 [method_r16_startup_escape.json](config/method_r16_startup_escape.json) 保留原 v15；[地图补扫配置](config/method_r16_startup_observation.json)、[原R16配置](config/method_r16_final.json)、[沿来路倒车配置](config/method_r16_startup_reverse.json) 和 `method_v76_three_stage_r16.json` 均为历史与评测凭证。旧文件名或旧启动器不构成另一个当前版本，末端研究和计划中的深度相机版独立登记。

[凝练迭代记录](docs/V76_ITERATIONS.md) · [最新雷达版选择](final_selection.json) · [原R16十例完整内嵌 HTML](outputs/test_v76_r16_three_stage_10_20261024/index.html) · [逐例结果](outputs/test_v76_r16_three_stage_10_20261024/README.md)

## 系统

C1二维扫描负责局部ICP定位、占据地图、可达性、路径和制动。BLIP2语义图提供搜索方向，SAM3.1提供目标掩码与视觉中心；MoGe-2 B仅在SAM阳性时估计目标深度并更新目标层，不写入障碍图或自由空间。地图与目标信息随观测更新，仿真真值只用于事后评测。

1. **起步寻点和环视**：允许膨胀带最多12%未知，每条新运动须通过当前已知车体、原障碍余量及完整刹停扫掠检查。起点可安全环视就直接环视；否则停车、小角度左右补扫、读取新扫描，在启动半径内搜索已知可环视目标，再规划有界前进／后退SE(2)路径。不能证明完整路径时联合比较短移动和信息收益，受阻停车重观测。小幅C1帧间修正导致的未知边界分歧，仅可沿尚有效的既有制动证明停车，不能借此发新运动。真实完成全景后才交接。
2. **探索和目标导航**：撤销起步许可，按C1地图规划前向曲线路径，语义引导搜索，确认目标后接近。
3. **位置和姿态对齐**：锁定目标关联边缘，执行一次有界位置修正，再对齐中轴线和视觉中心，以两张当前停稳图像确认。

实现入口为 [ContinuousPolicy](rgbnav/continuous_policy.py)、[PracticalNavigator](rgbnav/practical_navigator.py)、[起步检查](rgbnav/startup_egress.py)、[环视](rgbnav/startup_survey.py)、[地图选向与主动补扫](rgbnav/startup_observation.py)和[指令到期/制动](rgbnav/motion_lease.py)。`rgbnav/`中的部分文件沿用历史版本名，是R16的继承类和公共实现。原评测运行源码在各报告的 `source_snapshot/` 保留；当前第一阶段实现已有修改，不应把当前源码称为原103份基线源码逐字未变。

## v8final：沿用v15针对证据缺口补盲与执行效率的实现

默认版本为 **`v8final`**，实现与原 v15 相同；本次更名没有新增仿真，以下4例成绩来自2026-10-28的原始冻结证据。安全起点仍直接环视；受限起点取得原有起步观测、完整路线仍不可认证时，[StartupInformation](rgbnav/startup_information.py) 提取后退1／2／5 cm中最先阻塞的未知车体交集多边形，按雷达自遮挡、当前占据图和真实独立历史射线评估观测收益。左右补扫、前进、后退使用同一评分；接近旧视角仅扣分，不直接拒绝仍有补证据价值的动作。预测可见性不写入自由地图，不用历史射线替代当前安全门。

最多三个短移动另比较移动后转动的两步组合；第二步需通过当前完整扫掠及原生转动前缀检查，实际只执行第一步，停稳取得新C1扫描后重选。6次补扫、累计1.6 rad、4次移动、2次倒车机动、20 cm倒车、60 cm总平移、45 cm半径和30秒启动仿真上限保持，第二、三阶段不开放倒车。

完整路线先用必要朝向筛去不可能的目标，再枚举附近最多6个完整认证旋转位；[批处理与缓存](rgbnav/startup_route_edges.py)只合并同一张地图上的完全相同位姿查询。整圈粗检是原211个位姿的子集，只能提前拒绝，最终仍完整验证。完整搜索共享30秒软墙钟预算，其中粗分支最多8秒，圆弧替换限制候选及耗时；位姿未改变时不重复失败搜索，仅地图变化的重试至少间隔2秒。查询之间检查期限，单次查询仍可能少量超时，不是硬实时保证；该墙钟预算与原30秒启动仿真预算是不同计时。

476项工程测试通过。整圈覆盖使用固定世界朝向采样，避免原地转动仅改变采样相位就获得虚假覆盖改善；平移若只改善离散旋转比例，另须增加真实连续可转角度才算进展。补扫收益按扣除原生重规划余量和到位容差后的可达视角计算。

精细路线被新地图打断后保留原选旋转位，当前C1整圈重新认证通过才搜索到同一目标的连接；新路线终点须在原目标1 cm内，制动前后均按同一条已认证路线的终点判断原2 cm到位条件。避免重观测分支仅凭途中瞬时整圈通过就提前交接，也省去每次重新枚举目标。原路线和动作预算继续累计，不能因重规划重置。112实际12.9秒地图回放可用约12 cm连接到保留目标，展开22状态、约0.3秒规划；这是只读规划证据，实际结果单独记录。

同一环视站原地制动重观测后，重新通过当前环视准入才保留已有真实净转角及覆盖箱；要求接收端模型累计平移未变、C1 XY变化≤2 cm、补扫动作数未变，搬位或新增补扫重新计数。仅按实际C1朝向补记制动尾段，不生成未观测角度。受限起点环视新增0.8 rad/s候选，保留原低速候选；仍受原1.0 rad/s执行上限、当前原生租约及全部提前刹停检查约束。前进、倒车和小角度补扫限速保持。

[来源v15四例结果与八段五画面内嵌视频](outputs/startup_information_20261028_v5/index.html)：4个Isaac Sim并行，同一冻结版本各例执行一次，无自动重试。完整环视交接3/4、严格0/4、实用2/4、碰撞0/4；仍是4个已查看旧起点的开发回归。112在28.9秒交接，原地重观测续接一次，独立C1回放净转角6.183527 rad、12/12方向箱、模型平移零；完整导航61.8秒，12.59 cm／0.100 rad，实用成功。049在18.7秒交接，但104.4秒因 `docking_route_blocked` 结束，15.45 cm／0.206 rad仍不计成功。009在14.4秒交接，完整导航65.2秒，8.49 cm／0.00244 rad，实用通过、严格未过。旧对照交接3/4、严格1/4、实用1/4，本轮严格下降、实用上升，不能宣称完整导航无回归。

启动完整搜索累计墙钟：112约147.06→45.14秒，049约27.80→5.96秒，127约174.66→17.76秒；127完整搜索13→4次。009规划2.09→0.57秒，但包含感知的启动决策总墙钟20.22→26.46秒，不能把规划提速等同于所有决策延迟都下降。旧对照3路、本轮4路并行，负载和感知时序影响单次成对比较；同步推理仍暂停物理，不是实时性保证。570条非零启动指令通过当前原生租约和全部提前刹停回放，阶段二、三未开放倒车，运行源码冻结一致。

127仍在11.8秒报告无认证后续动作，12.4秒完成停车。最终C1地图中，后退1–3 cm的完整几何扫掠通过、正向0.09／0.18／0.325 rad转动及原生前缀可行；后退5 cm缺少车体自由证据。实际已用满4次移动和2次倒车机动，仅用2次补扫，累计模型后退5.20 cm；当前评分拒绝预计不能补到该缺口的转动。剩余问题是短动作选择、预算与观测连接，不能继续解释为后方完全无证据或原地完全不能转。[最终地图分解](outputs/startup_information_20261028_v5/task_000127_a00_information_diagnosis.json)保留几何可行性与预算资格的区别。

实际观测核查的4次针对缺口动作均来自127；原固定缺口在下一次真实停稳地图上取得部分／全部证明均为0次，原退让终点由未知变为车体已知也为0次。本轮收益有规划开销、目标交接与环视续接证据，尚无该定向观测评分实际补齐阻塞缺口的证据。

```bash
PYTHONPATH=. .venv/bin/python scripts/run_v8final.py --output outputs/v8final_new --policy-gpus 0 1 2 3 --sim-gpus 4 5 6 7 --case-ids task_000112_a00 task_000049_a00 task_000127_a00 task_000009_a00
cp outputs/startup_information_20261028_v5/previous_map_observation_evidence_sha256.json outputs/v8final_new/
cp outputs/startup_information_20261028_v5/previous_joint_escape_evidence_sha256.json outputs/v8final_new/
PYTHONPATH=. .venv/bin/python -m pytest -q tests --junitxml=outputs/v8final_new/tests.xml
PYTHONPATH=. .venv/bin/python scripts/diagnose_startup_information.py --evaluation outputs/v8final_new
PYTHONPATH=. .venv/bin/python scripts/validate_startup_panorama.py --evaluation outputs/v8final_new
PYTHONPATH=. .venv/bin/python scripts/report_startup_information.py --evaluation outputs/v8final_new
PYTHONPATH=. .venv/bin/python scripts/validate_startup_embedded_media.py --evaluation outputs/v8final_new
node scripts/check_startup_reverse_report.js outputs/v8final_new
PYTHONPATH=. .venv/bin/python scripts/validate_startup_escape.py --evaluation outputs/v8final_new
```

正式启动器不接受旧配置覆盖；`--prepare-only`只冻结任务，`--execute-only`只执行与当前v8final配置完全一致的清单。通用服务 `python -m rgbnav.server` 默认仍读取同一份 `config/method.json`。

较早的按耗时规划、联合脱困、地图补扫和沿来路倒车说明已整理到[版本与开发记录](docs/V76_ITERATIONS.md)，各原始报告、失败评分、配置与源码快照保留。

## 原R16历史成绩与边界

原十例实用 **7/10**、严格 **1/10**、实际碰撞 **0/10**；9/10完成环视并进入导航及末端对齐。005中轴线路径受阻，049起步环视受阻，058末端对齐不兼容。当前精确停靠仍有误差。

这是原24例中反复开发使用的十例，不能视为新留出集或完整24例成绩。120秒上限、原初始化、1280×960/2子帧、严格8cm/0.12rad和实用20cm/0.30rad评分保持。C1为带CAD遮挡的二维参数扫描近似；动态行人、真机和全局回环性能尚未验证。

## 原R16全量 test 历史推理（2026-10-27）

[24 例五画面同步视频报告](outputs/test_v76_r16_full24_20261027_v2/index.html) · [严格汇总](outputs/test_v76_r16_full24_20261027_v2/summary.json) · [实用评分与逐例分析](outputs/test_v76_r16_full24_20261027_v2/full_test_analysis.json) · [完整性检查](outputs/test_v76_r16_full24_20261027_v2/final_integrity_validation.json)

当时冻结的原R16基线从原始24个test任务起点完成全部物理闭环，4路独立策略服务与4个Isaac Sim并行；每例重新启动仿真，24/24完成，无任务重试。严格成功 **7/24**、实用成功 **15/24**、实际碰撞 **0/24**。这不是当前起步优化版本的全量复测成绩。正式批次连同视频导出约53.9分钟，保存8,875帧RGB、8,833次推理期C1扫描、完整物理轨迹和在线诊断；策略失败后的原有刹停尾段保留RGB，不再调用策略或新增扫描。

原初始化、参考轨迹、120 秒上限、1280×960／2 子帧、严格 8 cm／0.12 rad 和实用 20 cm／0.30 rad 均保持，实用评分仍要求自主停稳、可见、无碰撞及无策略失败。已验证的 103 份 R16 运行源码与旧十例报告校验值未变；新增启动器与连接异常保护不修改导航算法，也没有接入站点示教或末端研究控制器。全部视频的帧数、帧率及首尾帧解码检查通过。

这是包含既有开发案例的原 test 全量执行，不是全新独立留出集；并行运行次序与此前十例不同，单次结果差异不能直接归因于算法改善。同步推理暂停物理，仍不代表墙钟实时控制。

报告已沿用旧十例的五画面布局，将全部 24 段视频合成为 **RGB＋目标掩码、C1 扫描、障碍与规划地图、语义相关性图、实际与参考轨迹**，1280×528／10 fps，播放、暂停和拖动使用同一个视频时钟。直接读取当时保存的在线诊断，逐帧检查地图来源不晚于 RGB；刹停尾段保持最近地图并显示年龄，真值轨迹仅用于事后展示。原始 RGB 视频、轨迹、评分及已验证运行源码均保持。

24 段合成视频、轨迹图与结果 JSON 全部内嵌，报告约 154 MiB，可单文件离线播放。结果表可跳转到对应视频；断网浏览器已逐段验证播放、进度拖动及非空图像，桌面和手机视口无横向溢出。内嵌视频与生成的合成 MP4 字节完全一致；修改前的链接版、纯 RGB 内嵌版分别保留为 `index_before_embedding.html`、`index_rgb_only_embedded.html`。检查见 [五画面时间对齐与来源](outputs/test_v76_r16_full24_20261027_v2/dashboard_validation.json)、[媒体校验](outputs/test_v76_r16_full24_20261027_v2/embedded_media_validation.json) 和 [离线浏览器校验](outputs/test_v76_r16_full24_20261027_v2/report_browser_validation.json)。

```bash
# 在 our_method/ 下运行；输出目录必须为新目录。
PYTHONPATH=. .venv/bin/python scripts/run_r16_test_all.py --output outputs/r16_full_test_new
# 完成后内嵌已有视频；不重新推理或评分。
PYTHONPATH=. .venv/bin/python scripts/embed_r16_test_report.py --evaluation outputs/r16_full_test_new
# 使用旧报告的渲染器生成五画面合成视频，并更新内嵌报告。
PYTHONPATH=. .venv/bin/python scripts/build_r16_full_dashboard.py --evaluation outputs/r16_full_test_new --workers 4
node scripts/check_r16_full_embedded_report.js outputs/r16_full_test_new
```

启动器后台执行，进度见输出目录的 `pipeline_status.json`。默认 GPU 0–3 分别承载策略服务，GPU 4–7 分别承载仿真，可用 `--policy-gpus`、`--sim-gpus` 调整成对且互不重叠的设备列表；运行依赖既有 `team-gpu7` 容器、`ssh fyp` 与原录制资源。`--prepare-only` 仅冻结完整清单、分组、协议和源码。首轮启动的非 RPC 连接错误发生在任何测试任务初始化之前，日志单独保留在 `outputs/test_v76_r16_full24_20261027_v1/`，正式结果全部来自 v2 首次任务执行。

## 独立末端研究与原基线复测

以下研究及检查对应各自日期和冻结版本，未并入当前雷达版；不能将其中“默认保持原配置”理解为回退当前 v8final。

### 相对位姿＋视觉伺服／MPC 末端试验（2026-10-26）

[离线视频与误差报告](outputs/relative_pose_servo_mpc_20261026_v1/Relative_Pose_Servo_MPC_Report.html) · [原始结果分析](outputs/relative_pose_servo_mpc_20261026_v1/analysis.json) · [冻结协议](outputs/relative_pose_servo_mpc_20261026_v1/protocol.json)

从原 R16 的 009 toaster／020 sink／047 microwave 三个实际停车状态开始，共执行四方案×三状态＝12 次物理闭环。精调评分为≤3 cm／0.05 rad，另要求自主结束、停稳、可见且无碰撞。激光伺服、视觉融合伺服、视觉融合 MPC 均成功 1/3，均无碰撞；R16 停车保持为 0/3。视觉 MPC 在 toaster 达到约 1.06 cm／0.031 rad，但三例平均位置误差为 7.98 cm，未优于激光伺服的 6.15 cm；没有增加成功案例数。

视觉通过三张示教 RGB 与 C1 扫描构建带尺度稀疏地标，以稳健 SE2 重投影估计工位相对位姿，质量不合格时回退激光。MPC 预测 6 s，并保留原 R16 足迹、未知空间、指令有效期与完整刹停安全检查；不训练模型，不向控制器发送世界位姿或目标坐标。相对位姿入口为 [relative_pose.py](rgbnav/relative_pose.py)，实验控制器为 [terminal_refinement.py](rgbnav/terminal_refinement.py)。

示教工位参考是原类别导航没有的新增信息；这是旧开发状态上的末端接管试验，不是整条导航复测或新留出成绩。局部地图没有恢复完整 SLAM 历史；sink 的可行纠偏路径和 microwave 的局部安全地图仍是瓶颈。视觉没有一致提高位姿精度，当前证据支持先解决预停靠位置、地图交接和恢复。推理时暂停物理，不能视为实机 10 Hz 控制。

```bash
cd /data2/share/huangyehua/navigation/our_method
PYTHONPATH=. .venv/bin/python scripts/run_relative_refinement.py --output outputs/relative_refinement_new
PYTHONPATH=. .venv/bin/python scripts/report_relative_refinement.py --folder outputs/relative_refinement_new
node scripts/check_relative_refinement_report.js outputs/relative_refinement_new
```

`--prepare-only` 仅生成协议和初始化，不启动仿真。运行需要既有 `team-gpu7` 容器、`ssh fyp`、原场景和录制快照；报告检查使用既有 `/tmp/navigation-report-browser` 与 `/tmp/navigation-report-chrome`。本轮工程测试 331 项通过；冻结源码、逐帧 RGB／扫描、轨迹、输入日志、刹停尾段和配对噪声种子记录保存在新输出目录。

### SLAM 交接与 MPC 修复、冻结复测（2026-10-26）

[本轮完整离线报告](../reports/slam_refinement_execution_20261026/SLAM_Refinement_Execution_Report.html)汇总27次新物理执行／6个归档初始状态，分为交接消融、停车集合对照和冻结迁移复测；不是27个独立新任务，也没有重跑完整粗导航。

旧009／020／047三例中，旧激光伺服精调成功1/3，完整交接＋修正MPC为2/3，平均终点位置误差从6.15 cm降至4.27 cm。冻结控制器后，另三个未用于本轮精调调参的R16停车状态058／063／096均成功3/3，位置误差约2.21／2.41／2.15 cm，平均2.26 cm；仍是同厨房已有案例，不能称为全工程全新的留出集。全部执行无碰撞，评分保持≤3 cm／0.05 rad且自主停稳、可见。

修复包括：保留原SLAM坐标系、占据图、近期原始扫描及其实际质量与年龄；恢复原R16双视角激光扇区查询；按实际经过时间推进MPC旧计划；在优化中加入障碍代价，保留原足迹、未知空间、指令有效期与提前刹停检查。入口为[slam_handoff.py](rgbnav/slam_handoff.py)和[feasible_terminal.py](rgbnav/feasible_terminal.py)。microwave初始的单栅格拦截已排除，但后续横向纠偏仍失败，不能把地图恢复等同于完成停靠。

预停靠恢复、视觉融合及原停车容差内的可行终点集合均未增加这批案例的成功数；[admissible_terminal.py](rgbnav/admissible_terminal.py)保留为对照。该轮的固定参考点MPC保留为后续分阶段泊车优化的基线，默认R16导航器不切换。在线提前交接、预停靠选择及从原任务起点开始的完整导航尚未验证，不能把归档终端复现称为新的整条任务成功。

```bash
PYTHONPATH=. .venv/bin/python scripts/run_slam_handoff.py --output outputs/handoff_retest_new
```

启动器后台执行，进度见新目录的`pipeline_status.json`。完成后生成报告并检查内嵌视频：

```bash
PYTHONPATH=. .venv/bin/python scripts/report_slam_handoff.py --folder outputs/handoff_retest_new
node scripts/check_slam_handoff_report.js outputs/handoff_retest_new
```

停车集合和冻结迁移入口分别为`scripts/run_admissible_handoff.py`、`scripts/run_refinement_transfer.py`，同样要求新输出目录。迁移入口严格校验v3父控制器源码；三例ID在执行前固定，未依据它们的结果再调参。341项工程测试通过，另完成原R16十例`--prepare-only`兼容检查：103份原验证运行源码、原初始化与参考轨迹仍一致。十例启动器仅调整源码快照校验，以允许新增的独立研究模块。

### 固定泊车轨迹＋阶段跟踪 MPC（2026-10-26）

针对先前终端 MPC 在 020／058／063／096 中出现的 9–11 次往复换向，新增独立控制器 [staged_parking.py](rgbnav/staged_parking.py)：在同一激光估计坐标系与完整 SLAM 地图中枚举零／一次换向的泊车轨迹，显式计入运动时间、路径长度和换向代价，检查整条 30 Hz 轨迹。轨迹确定后按转向、固定方向行驶、末端对正分段跟踪；8×0.1 s 的 MPC 只优化当前段，按真实经过时间推进参考，段间停稳后才交接。保持原足迹、安全余量、未知空间、指令租约及提前刹停检查；无安全完整路线时明确停车。

本轮 [成对复测报告](../reports/staged_parking_mpc_20261026/Staged_Parking_MPC_Report.html) 使用相同六个归档初始状态与缓存示教扫描，两个控制器各执行六次。058／063／096 此时也属于已观察开发状态，不再作为新留出集。预先冻结验收标准：成功数不降低、零碰撞；成功执行≤10 s、换向≤2 次、路径≤35 cm；双方均成功的配对中平均耗时和路程各降低至少30%。失败后提前停车不计入效率改善。原精调评分仍为≤3 cm／0.05 rad，另要求自主停稳和可见。

12 次复测全部完成，验收全部通过。新旧精调成功均为5/6、碰撞均为0/6；双方成功五例的平均用时14.32→6.08 s（降低57.5%）、换向8.2→0次、累计路程59.93→14.58 cm（降低75.7%），平均终点位置误差2.00→0.23 cm。020单例为17.8→6.5 s、换向11→0次、路程77.52→16.14 cm、位置误差2.19→0.19 cm。009用时3.4→3.7 s，未实现每例都提速。047微波炉旧控制器超时，新方案因完整路线未获安全许可而停车，仍计失败；不能把提前停车称为该例停靠改善。

```bash
# 在 our_method/ 下运行；始终使用尚不存在的新输出目录。
PYTHONPATH=. .venv/bin/python scripts/run_staged_parking.py --output outputs/staged_parking_new
# 等 pipeline_status.json 为 completed 后生成单文件报告。
PYTHONPATH=. .venv/bin/python scripts/report_staged_parking.py --folder outputs/staged_parking_new --destination ../reports/staged_parking_new
node scripts/check_staged_parking_report.js ../reports/staged_parking_new
```

结果在新目录保存完整物理轨迹、逐帧指令、阶段计划、视频、源码冻结记录和验收明细。该入口完成归档末端复现，尚未接入从任务起点开始的整条导航；默认 R16 保持原配置。350 项工程测试通过。

### 047 有界恢复与五例回归（2026-10-26）

[完整离线报告](../reports/recoverable_parking_mpc_20261026/Recoverable_Parking_MPC_Report.html) · [047同步对比视频](../reports/recoverable_parking_mpc_20261026/task_000047_before_after.mp4)

[六例交互式Case Study](../reports/slam_terminal_case_study_20261026/SLAM_Terminal_Case_Study.html)将原R16真实停车终帧作为固定参考，右侧同步回放从同一归档停车位姿启动的末端精调，联动俯视轨迹、位置误差和控制阶段。可切换六例、跳到047退让最远处，或独立查看原三阶段完整录像；另提供020／047带图解的视频和可导出的六例对比图。该可视化只复用既有证据，不新增执行，也不把两段录像拼称为完整导航联跑。

[停车目标定义核查](../reports/goal_definition_audit_20261026/Goal_Definition_Audit.html)进一步检查用户要求的“尽量接近物体、处于正面中轴线”：旧GT由人工接近点吸附安全栅格、朝向物体包围盒中心生成，没有搜索中轴线最近安全停车点。六例事后比较中，精调后三例距物体中心更远、四例几何中轴线横偏更大；020横偏5.84→15.63 cm、正面朝向偏差0.55→9.01°。以上既有成功和误差均针对旧参考位姿，不能据此直接声称该任务目标改善。原数据、评分、控制器不改；物体中心距离也不等于车体表面间隙或最近可行距离。

针对上一轮047在目标足迹预检失败后直接原地停车的退化，新增独立的[recoverable_parking.py](rgbnav/recoverable_parking.py)。安全完整路线存在时仍使用冻结的阶段MPC；否则在半径2 cm的固定停车终点集合中检查完整泊车路线，候选不足时才执行独立获准、能停稳的短程观察动作并重新规划。最多三次恢复规划、三次观察动作、两次换向，恢复分支限制22 s和0.8 m估计累计路程。足迹、0.07375 m有效余量、未知空间与提前刹停检查均保持原值。原示教零点、在线2.5 cm、评分3 cm／0.05 rad及停稳、可见条件均未改；规划终点偏移单独记录。

同六个已观察的旧初始状态新增12次成对物理复测，成功从5/6提升至6/6、零碰撞。047选择工位坐标[-0.02,0,0]的规划终点，先退到有转向空间的位置、一次换向后驶入，11.1 s停稳，最终相对原零点误差1.66 cm，路程42.69 cm，途中最大距目标26.29 cm。旧自由MPC历史执行最终9.56 cm并超时，上一轮阶段方案停在12.42 cm；该历史引用不计入本轮12次执行。其余009／020／058／063／096的新旧物理轨迹和带时间戳的速度指令逐帧完全相同。

验收新增047最终距离和最佳接近距离不得丢失旧自由MPC进展，同时约束撤退范围、用时、路程、换向以及原五例的成功与效率；本轮全部通过。355项工程测试通过。047首次完整恢复路线搜索约16.17 s墙钟，搜索时仿真暂停，不能把11.1 s仿真时间视为实机总耗时。本轮为旧状态末端回归，默认R16入口未切换，新的初始状态与整条导航尚未验证。

```bash
PYTHONPATH=. .venv/bin/python scripts/run_recoverable_parking.py --output outputs/recoverable_parking_new
# 等新目录 pipeline_status.json 为 completed。
PYTHONPATH=. .venv/bin/python scripts/report_recoverable_parking.py --folder outputs/recoverable_parking_new --destination ../reports/recoverable_parking_new
node scripts/check_recoverable_parking_report.js ../reports/recoverable_parking_new
```

### 第三阶段内接入伺服／MPC的成对比较（2026-10-26）

[六例三组同步回放与证据](../reports/stage3_attitude_comparison_20261026/Stage3_Controller_Comparison.html) · [指标总览](../reports/stage3_attitude_comparison_20261026/comparison_overview.png) · [退化诊断](../reports/stage3_attitude_comparison_20261026/failure_analysis.json)

原R16前两阶段先运行六次，在第三阶段首个控制包处保存完整SLAM、目标、待处理感知和控制器状态，以及真实动态物理状态。三组从完全一致的状态开始，首个新扫描逐值一致；没有使用示教工位或数值GT控制。最终姿态比较保留原预定停车位置，两种新控制器共享同一条获准的原地转向轨迹，继承原视觉确认、位置纠偏和指令安全层。模型使用入口处已经获得的图像预热，结果丢弃。

最终18次物理分支全部无碰撞；原第三阶段自主完成6/6，姿态伺服和姿态MPC均为4/6。共同完成四例的平均决策时间分别为1.475、1.65、1.70 s；失败提前退出不计入提速。以几何中轴线横偏≤3 cm、正面朝向≤0.05 rad且不比原组远超过1 cm的事前验收标准计，三组均为2/6。原GT分数单列，不能将自主完成等同于满足上述任务精度。

解析梯度MPC预测0.8 s，包含实际30 Hz执行器加减速，求解P95为17.44 ms；95次更新采用93次，两次超时回退当前伺服指令。完整决策链P95约305／398／320 ms，仍包含原感知、建图与安全检查，并受感知分支和并行负载影响，不能将组间延迟差异归因于MPC或声称实机实时控制。058、096更贴近估计C1朝向后，视觉中心偏角由约7.5°增至11–13°，触发的有界位置纠偏未获安全许可。默认R16保持原控制；本轮不支持直接替换。

此前有限差分位置精调比较18次中，MPC的21次求解全部超时；改为解析梯度后，另一轮18次比较中22次求解均被采用，但五例位置路线仍回退。三轮共54次末端分支只复用六个开发入口；完整前两阶段仅运行六次。全部原始记录保留，前三次启动故障没有产生物理评测轨迹。366项工程测试通过，原103份运行源码不变，原十例初始化及参考轨迹`--prepare-only`检查通过。

复现最终姿态比较可复用本轮已保存的入口，在新目录运行：

```bash
PYTHONPATH=.:../wam_nav .venv/bin/python scripts/run_stage3_attitude_comparison.py --parent outputs/stage3_controller_comparison_20261026_v4 --output outputs/stage3_attitude_new
```

源码入口为[姿态阶段接入](rgbnav/stage3_attitude.py)、[解析梯度MPC](rgbnav/stage3_fast_mpc.py)和[成对物理运行](rgbnav/stage3_fast_runtime.py)。本轮只验证旧开发案例上的阶段内分叉，没有证明全局最近安全停车位，也不是新留出集。

### 原 R16 十例运行命令

```bash
cd /data2/share/huangyehua/navigation/our_method
PYTHONPATH=. .venv/bin/python -m pytest -q tests
PYTHONPATH=. .venv/bin/python scripts/run_r16_test10.py --output outputs/r16_test10_new
# 增加 --prepare-only 可只准备固定初始化，不启动仿真。
```

使用新输出目录；运行仍需要已配置的`ssh fyp` Isaac环境、本机模型和原数据集。进度见输出目录的`supervisor.json`。完成后生成内嵌视频、地图和轨迹报告：

```bash
PYTHONPATH=. .venv/bin/python -m r16_tools.finalize --evaluation outputs/r16_test10_new
PYTHONPATH=. .venv/bin/python -m r16_tools.finish_report --evaluation outputs/r16_test10_new
```

`r16_tools/`已集中最终报告、实用评分、起步证书和雷达审计工具，不依赖已删除的实验目录或R12结果。`scripts/`保留的是它们调用的公共报告工具，部分名称沿用历史命名。

## 2026-10-24历史清理与验收

本节记录当时的清理范围。10月27—28日新增的脱困配置、测试夹具、失败结果和冻结快照均为后续证据，不据此再次清理。

旧版本配置、R1–R15结果、实验分支、历史代码快照和一次性诊断入口已清理。保留R16十例和096单例的完整轨迹/视频/冻结源码、最终检查记录，以及少量传感器反例测试夹具。冻结源码是R16评测证据，不是额外可运行方案。

[清理清单](docs/r16_cleanup_plan.json) · [完成记录](docs/r16_cleanup_receipt.json) · [最终验收](docs/r16_finalization_validation.json)

训练数据、模型权重、场景素材和工作区其他独立工程未纳入本次目录清理；BLIP2权重和仿真素材仍复用其路径。完整迭代历史已压缩为 [V76_ITERATIONS.md](docs/V76_ITERATIONS.md)。
