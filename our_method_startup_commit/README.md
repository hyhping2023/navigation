# 历史开发副本（非当前发布版本）

2026-10-29 起，工作区唯一当前雷达版为 **v8final**，正式工程是 [our_method](../our_method/README.md)，唯一选择登记是 [our_method/final_selection.json](../our_method/final_selection.json)。本目录及其旧 `final_selection.json`、配置、代码只保留开发当时的上下文，不能作为当前默认版本；历史结果和原登记不改写。

## 原说明（历史上下文）

### R16 最终 SLAM 导航方案（当时命名）

本目录主线为 **v7.6 R16 三阶段方案**的配置、运行工具及结果。默认配置 [method.json](config/method.json) 现与 [第一阶段联合脱困配置](config/method_r16_startup_escape.json) 一致；上一版 [地图补扫配置](config/method_r16_startup_observation.json)、原 [method_r16_final.json](config/method_r16_final.json)、[沿来路倒车配置](config/method_r16_startup_reverse.json) 和 `method_v76_three_stage_r16.json` 保留为版本与评测凭证。末端研究试验仍独立运行。

[凝练迭代记录](docs/V76_ITERATIONS.md) · [最终选择](final_selection.json) · [十例完整内嵌 HTML](outputs/test_v76_r16_three_stage_10_20261024/index.html) · [逐例结果](outputs/test_v76_r16_three_stage_10_20261024/README.md)

## 系统

C1二维扫描负责局部ICP定位、占据地图、可达性、路径和制动。BLIP2语义图提供搜索方向，SAM3.1提供目标掩码与视觉中心；MoGe-2 B仅在SAM阳性时估计目标深度并更新目标层，不写入障碍图或自由空间。地图与目标信息随观测更新，仿真真值只用于事后评测。

1. **起步寻点和环视**：允许膨胀带最多12%未知，每条新运动须通过当前已知车体、原障碍余量及完整刹停扫掠检查。起点可安全环视就直接环视；否则停车、小角度左右补扫、读取新扫描，在启动半径内搜索已知可环视目标，再规划有界前进／后退SE(2)路径。不能证明完整路径时联合比较短移动和信息收益，受阻停车重观测。小幅C1帧间修正导致的未知边界分歧，仅可沿尚有效的既有制动证明停车，不能借此发新运动。真实完成全景后才交接。
2. **探索和目标导航**：撤销起步许可，按C1地图规划前向曲线路径，语义引导搜索，确认目标后接近。
3. **位置和姿态对齐**：锁定目标关联边缘，执行一次有界位置修正，再对齐中轴线和视觉中心，以两张当前停稳图像确认。

实现入口为 [ContinuousPolicy](rgbnav/continuous_policy.py)、[PracticalNavigator](rgbnav/practical_navigator.py)、[起步检查](rgbnav/startup_egress.py)、[环视](rgbnav/startup_survey.py)、[地图选向与主动补扫](rgbnav/startup_observation.py)和[指令到期/制动](rgbnav/motion_lease.py)。`rgbnav/`中的部分文件沿用历史版本名，是R16的继承类和公共实现。原评测运行源码在各报告的 `source_snapshot/` 保留；当前第一阶段实现已有修改，不应把当前源码称为原103份基线源码逐字未变。

## 当前优化：针对证据缺口补盲与执行效率（2026-10-28）

默认版本为 `v7.6-r16-targeted-startup-observations-v12`。安全起点仍直接环视；受限起点取得原有起步观测、完整路线仍不可认证时，[StartupInformation](rgbnav/startup_information.py) 提取后退1／2／5 cm中最先阻塞的未知车体交集多边形，按雷达自遮挡、当前占据图和真实独立历史射线评估观测收益。左右补扫、前进、后退使用同一评分；接近旧视角仅扣分，不直接拒绝仍有补证据价值的动作。预测可见性不写入自由地图，不用历史射线替代当前安全门。

最多三个短移动另比较移动后转动的两步组合；第二步需通过当前完整扫掠及原生转动前缀检查，实际只执行第一步，停稳取得新C1扫描后重选。6次补扫、累计1.6 rad、4次移动、2次倒车机动、20 cm倒车、60 cm总平移、45 cm半径和30秒启动仿真上限保持，第二、三阶段不开放倒车。

完整路线先用必要朝向筛去不可能的目标，再枚举附近最多6个完整认证旋转位；[批处理与缓存](rgbnav/startup_route_edges.py)只合并同一张地图上的完全相同位姿查询。整圈粗检是原211个位姿的子集，只能提前拒绝，最终仍完整验证。完整搜索共享30秒软墙钟预算，其中粗分支最多8秒，圆弧替换限制候选及耗时；位姿未改变时不重复失败搜索，仅地图变化的重试至少间隔2秒。查询之间检查期限，单次查询仍可能少量超时，不是硬实时保证；该墙钟预算与原30秒启动仿真预算是不同计时。

464项工程测试通过。整圈覆盖使用固定世界朝向采样，避免原地转动仅改变采样相位就获得虚假覆盖改善；平移若只改善离散旋转比例，另须增加真实连续可转角度才算进展。补扫收益按扣除原生重规划余量和到位容差后的可达视角计算。

[中间工程版：四例结果、失败与八段视频](outputs/startup_information_20261028_v1/index.html)采用18秒搜索上限，启动交接回退至2/4；112所需精细连接被过早截断，不能称为成功优化。该版同图顺序成对回放中，049规划23.21→4.39秒、112规划44.24→13.98秒，新旧均找到完整认证路径；这是只读规划比较，不计作物理执行。修正版保留困难连接的精细搜索工作，新增闭环结果另存，不改写此前评分。

```bash
PYTHONPATH=. .venv/bin/python scripts/run_startup_reverse_retest.py --output outputs/startup_information_new --config config/method_r16_startup_escape.json
cp outputs/startup_information_20261028_v2/previous_map_observation_evidence_sha256.json outputs/startup_information_new/
cp outputs/startup_information_20261028_v2/previous_joint_escape_evidence_sha256.json outputs/startup_information_new/
PYTHONPATH=. .venv/bin/python -m pytest -q tests --junitxml=outputs/startup_information_new/tests.xml
PYTHONPATH=. .venv/bin/python scripts/report_startup_information.py --evaluation outputs/startup_information_new
node scripts/check_startup_reverse_report.js outputs/startup_information_new
PYTHONPATH=. .venv/bin/python scripts/validate_startup_escape.py --evaluation outputs/startup_information_new
```

## 上一轮：按耗时规划与精细脱困（2026-10-28）

该轮配置版本为 `v7.6-r16-time-aware-startup-escape-v10`，保留R16三阶段流程，新增按耗时规划与有界重观测。112的旧路径约58 cm，包含7次原地转向，即使几何可行也不能在30秒内完成路径与环视；127则在短退后关闭换位补扫，并拒绝所有暂时降低局部评分的连接，过早结束。这些是规划和恢复逻辑的缺陷，不能据此认定周边物理上没有自由空间。

[StartupRoute](rgbnav/startup_route.py) 先按原安全门生成空间路径，再由[精确圆弧替换](rgbnav/startup_route_shortcuts.py)减少碎片转向，按预计执行秒数排序，并给停稳重验与完整环视预留10.5秒。粗搜索失败或路径预计过长时，改用15 mm位置分辨率、0.10 rad朝向步长以及前进2.5 cm／后退2 cm原语重搜；方向与倒车机动次数进入精细搜索状态。粗、细搜索分别有2000／5000状态和15／30秒搜索墙钟上限，仍不构成无路证明。每条路径边及终点整圈必须通过同一张真实C1地图的完整检查，不补写自由空间。

112旧执行10.1秒的C1地图上，精细搜索找到了约20.6 cm、预计7.1秒的连接，粗搜索没有找到；已保存为 `tests/fixtures/recorded_maps/startup112_fine_connection/`，测试还验证其首条实际原生指令可以安全执行。这是旧图上的规划证据，实际脱困效果另以新版本物理闭环结果判断。

停车重观测后可重新选择安全补扫；倒退后优先尚未取得的新视角，前移后保留成对补扫。新补扫均不可用时，仍比较小转向加前进／后退连接。最多两次有界探索允许局部评分暂时下降，排序另考虑实际占据物间距；未知格仍需通过原车体安全门。停稳补扫后继续同方向后退计作同一次机动，累计20 cm倒车上限保持。2 cm短步的到位容差改为目标长度的10%以内、最高8 mm，近终点补充0.01 m/s原生候选，避免只走约1.2 cm便结束并消耗下一次动作预算。

只有起点不能安全环视才执行恢复；安全起点直接环视。提前到达旋转位的判断在离预选终点较远时另需15 mm旋转余量；完整环视补充0.1／0.06 rad/s候选，新角度进展可刷新停滞计时，已覆盖范围内摆动不能刷新。原生租约、提前刹停、原障碍余量、30秒仿真起步上限、45 cm半径、60 cm总平移、4次移动启动、6次补扫和2次倒车机动均保留，第二、三阶段不开放倒车。

同一短步被安全门暂时打断时，先停稳读取至少三帧新扫描，再完整检查原目标的剩余扫掠与新指令租约；都通过才能继续。最多两次续行，原终点、方向、动作计数及4秒超时不重置。127旧图上原退让剩余约1.1 cm可以认证，而重新要求退2 cm会被拒绝；保留目标可避免程序因此选回前进。精细路线另需到预选终点2 cm范围内才允许提前进入环视，避免在距目标约9.5 cm时过早停车。

445项工程测试通过，覆盖真实C1地图回放、短步接收端加速与制动、当前指令认证及预算检查。搜索在同步推理时暂停物理，不能据此声称实机墙钟实时控制。各轮结果仅复用已查看的旧起点，原24例历史评分保留。

[本轮四例与八段五画面内嵌视频](outputs/startup_escape_20261028_v12/index.html) · [逐次分析](outputs/startup_escape_20261028_v12/startup_escape_analysis.json) · [127剩余安全门分解](outputs/startup_escape_20261028_v12/remaining_127_diagnosis.json)。3个Isaac Sim并行，该冻结版本的四例各执行一次，无自动重试；完整环视交接3/4，严格1/4、实用1/4、碰撞0/4。112在25.7秒完成交接，启动模型总平移27.76 cm，完整导航56.1秒、位置22.29 cm、朝向0.153 rad，仍未通过20 cm实用阈值；049在24.0秒交接，末端5.27 cm／0.148 rad，但因 `edge_centerline_unreachable` 不计成功。009在15.5秒交接，完整导航81.5秒、6.73 cm／0.0192 rad，严格成功。启动交接从v6的2/4增至3/4，整条导航的实用成功从2/4降至1/4，不能宣称完整导航无回归。

127两次停稳重观测续行已实际生效，但在18.8秒报告无认证动作，19.4秒完成停车记录，仍启动失败。最终2 cm倒退的普通障碍／风险扫掠通过，约1 cm后车体已知自由证明失败；11处已知整圈候选未找到认证连接。6次补扫、2次探索已用完，实际3次移动、1次倒车机动、累计模型倒车3.73 cm；仍不能把有候选自由位置等同于当前能够安全到达。另做5 mm状态分辨率、1 cm运动原语的旧图只读搜索，7448次展开后在45秒搜索墙钟上限内仍未找到连接；这不是新物理执行，也不证明物理无路。各中间工程轮次和失败均保留在报告中。

```bash
PYTHONPATH=. .venv/bin/python scripts/run_startup_reverse_retest.py --output outputs/startup_timeaware_new --config config/method_r16_startup_escape.json --policy-gpus 0 1 --sim-gpus 5 6 --case-ids task_000112_a00 task_000127_a00
# 生成带历史对照的报告，需要已有对照保护清单和当前测试回执。
cp outputs/startup_escape_20261028_v12/previous_map_observation_evidence_sha256.json outputs/startup_timeaware_new/
cp outputs/startup_escape_20261028_v12/previous_joint_escape_evidence_sha256.json outputs/startup_timeaware_new/
PYTHONPATH=. .venv/bin/python -m pytest -q tests --junitxml=outputs/startup_timeaware_new/tests.xml
PYTHONPATH=. .venv/bin/python scripts/report_startup_timeaware.py --evaluation outputs/startup_timeaware_new
node scripts/check_startup_reverse_report.js outputs/startup_timeaware_new
PYTHONPATH=. .venv/bin/python scripts/validate_startup_escape.py --evaluation outputs/startup_timeaware_new
```

## 上一轮：第一阶段联合脱困（2026-10-28）

旧版局部搜索会漏掉侧方已知可环视位置，固定的6 cm最短后退也会拒绝2–3 cm有效退让；重复补扫还可能耗尽动作预算。新 [StartupRoute](rgbnav/startup_route.py) 先搜索启动半径内真实已知的整圈旋转位，再以有界双向SE(2)搜索连接，完整验证路径各边、终点旋转和累计倒车预算。专用起步跟踪器支持带受限曲率的倒车，通用前向跟踪器和第二、三阶段倒车权限保持原样。每帧新指令仍需当前C1租约与全部提前刹停检查，转动终点额外保留0.035 rad、平移8 mm重规划余量。

跟踪器不再只检查一个反馈修正后的指令：在相同的原生租约门内比较反馈、标称曲率和直行短前缀，小转向加入0.06–0.30 rad/s候选，避免毫米级ICP抖动强迫一个不能认证的微转向。只有真正开始平移才计入路径启动预算；停车补扫后继续同方向后退不会重复计算换向次数，累计后退距离仍严格受限。对应的049真实拦停地图及原始来源保存在 `tests/fixtures/recorded_maps/startup049_tracking/`，侧方路径地图在 `startup049_escape/`。

实际预测刹停点一旦已通过完整环视检查，就停止追逐最后一个预选点，先停稳收集新C1扫描再认证并开始环视。旧049在约13秒已经满足这个条件，旧路径跟踪仍继续至30秒超时；该真实地图保存在 `startup049_reached/`。启动平移与倒车预算改按接收端30 Hz离散加速、租约和完整刹停模型积分，每段只计一次，避免ICP位移范数的噪声正偏；这是指令模型里程，不是实测轮编码器。真实物理轨迹仍单独保存作事后评测，不输入控制器；原20 cm倒车、60 cm总平移和30秒上限不放宽。

[StartupEgressChecker](rgbnav/startup_egress.py) 对未知格与车体的真实交集做精确查询：当前物理车体内部可证明，外部仍需当前及独立历史C1射线共同证实，不改写自由地图、不清除障碍。针对小幅帧间定位修正，[StartupBrake](rgbnav/startup_brake.py) 仅可保留上一条未过期、已认证的提前刹停分支。位置差须≤1 cm、朝向差≤0.035 rad，模型速度一致、当前扫描有效且原余量的障碍／风险刹停通过，最多3次，只发零指令。它有别于新地图严格车体认证，不能据此授权新动作；停稳后重读地图。

前进候选2.5／5／10／15 cm、后退2／3／6／10 cm；小角度补扫最多6次、累计1.6 rad。最多4次短平移或路径启动、2次后退机动、累计倒车20 cm；完整路径可含多个已检查转向与移动段。前进≤0.08 m/s、后退≤0.06 m/s，曲线倒退角速度≤0.30 rad/s；已认证路径的原地转向≤0.60 rad/s，补扫≤0.30 rad/s。原30秒、45 cm半径、60 cm平移总预算与完整环视交接条件保留。原地路径转动的ICP平移抖动不计入平移预算。

```bash
PYTHONPATH=. .venv/bin/python scripts/run_startup_reverse_retest.py --output outputs/startup_escape_new --config config/method_r16_startup_escape.json
PYTHONPATH=. .venv/bin/python scripts/report_startup_escape.py --evaluation outputs/startup_escape_new
node scripts/check_startup_reverse_report.js outputs/startup_escape_new
PYTHONPATH=. .venv/bin/python scripts/validate_startup_escape.py --evaluation outputs/startup_escape_new
```

[本轮四例与六段同步五画面内嵌视频](outputs/startup_escape_20261028_v6/index.html) · [逐次分析](outputs/startup_escape_20261028_v6/startup_escape_analysis.json) · [指令与里程重放校验](outputs/startup_escape_20261028_v6/final_integrity_validation.json)。418项测试通过。049原起点实际执行在12.2秒识别已到达环视位，22.6秒完成完整环视交接；完整导航51.7秒、位置12.42 cm、朝向0.190 rad，实用成功、严格未通过。启动模型路程31.21 cm、累计倒车12.43 cm；未使用真值控制或放宽预算。

四例完成环视2/4、严格0/4、实用2/4、碰撞0/4。112仍启动超时，127仍缺乏已认证连接；009在16.6秒交接、完整导航78.8秒，位置12.12 cm、朝向0.0638 rad，本次实用成功但严格失败。旧地图补扫版009严格成功，不能宣称完整导航无回归。全部新非零启动指令631次通过当前原生租约与全部提前刹停重放；112另有一次仅停车的既有制动分支恢复，单独审计。各工程轮次的完成失败与未计分中止均保留，明细在报告折叠表中；均复用4个已查看起点，不视为独立新任务，原24例历史评分未改写。

## 上一版：起点地图选向与小角度补扫（2026-10-27）

该版启用 `startup_active_observation`，只有初始地图不能认证安全环视才触发；安全起点直接采用原全景扫描。恢复先制动、等待当前C1观测，再检查左右各约10.3°的小转动，并在每段转动与完整刹停检查通过时补扫。停车得到至少三帧新扫描后，在同一候选集合中比较前进5／10／15 cm与后退6／10 cm，按当前自由扫掠、旋转空间和预期可补扫面积选择，不再固定先前进再后退。预测只影响排序，绝不将未知格写成自由格。

如果未来整圈仍未全部观测，但原整圈障碍／风险检查通过且当前严格短前缀能安全刹停，可以尝试逐段认证的环视；下一小段仍必须满足原已知车体与障碍余量要求。小角度补扫不记入完整环视；实际完成整圈、覆盖至少11/12方向并通过导航清空间检查后才交接。低速新朝向进展按细角度跟踪，同一角度范围往复不能刷新停滞计时；停滞后重新按图选择平移。

最多6次小角度动作、4次平移、2次后退，累计补扫角行程1.6 rad、倒车20 cm；原30秒起步、45 cm半径和60 cm平移预算保留。预算只在平移动作及其刹停尾段计费，静止／原地转动的ICP平移抖动不计作平移；完整物理轨迹路程仍另行保留。第二、三阶段未获得倒车权限。

```bash
PYTHONPATH=. .venv/bin/python scripts/run_startup_reverse_retest.py --output outputs/startup_observation_new --config config/method_r16_startup_observation.json
PYTHONPATH=. .venv/bin/python scripts/report_startup_observation.py --evaluation outputs/startup_observation_new
node scripts/check_startup_reverse_report.js outputs/startup_observation_new
```

403项工程测试通过。首轮工程版 [v1](outputs/startup_map_observation_regression_20261027_v1/engineering_stop_reason.json) 保存三例失败结果及中止的009原始数据；其中误计定位抖动导致049过早耗尽预算，修正后使用新输出目录复测，不改写首轮评分。

[修正版v2：六段五画面内嵌视频与选向表](outputs/startup_map_observation_regression_20261027_v2/index.html) · [原始逐次分析](outputs/startup_map_observation_regression_20261027_v2/startup_observation_analysis.json) · [制动失败分解](outputs/startup_map_observation_regression_20261027_v2/braking_failure_replay.json)。四例严格1/4、实用1/4、零碰撞；仅009完成环视交接及完整导航，位置误差3.53 cm、朝向0.0273 rad。049在两次左右补扫后于3.3秒开始原地环视，没有先平移，但4.5秒约0.095°的模型刹停扫掠缺乏已知车体自由证据而失败。112先前移约5 cm、左右补扫，再于5.9秒开始环视，11.7秒制动认证失败；127两次补扫后当前车体检查不通过。三例均保留 `practical_braking_blocked`，不能称为已解决启动失败。

四个初始C1观测地图均未通过整圈预检，包括009；009也先做两次原地补扫、没有平移，并在16.4秒完成环视。另以其16.4秒已经取得完整自由空间证明的地图做[只读条件分支回放](outputs/startup_map_observation_regression_20261027_v2/certified_start_branch_replay.json)，直接进入 `initial_panorama`、额外恢复动作0；不是新的原起点执行，不把后续地图提前提供给原任务。v1与v2合计7次完成执行、1次未计分中止，复用4个旧初始状态；不是8个独立新任务。

## 上一版：第一阶段沿来路有界倒车（2026-10-27）

上一版 [startup_reverse_reobserve](config/method_r16_startup_reverse.json) 保留为开发证据，当前默认已改为前述联合脱困方案。该版普通前向旋转位搜索与补扫优先；无路线时先零速制动并等待执行器估计停稳至少0.3秒，再以最多0.06 m/s沿C1定位记录的已执行来路倒退，名义候选距离10／6 cm；接收端保留原有实测换向制动。每次输出均重新检查当前车体、原障碍余量、已走过的路径、接收端租约和全部提前刹停扫掠。退完后停稳，等待至少三帧新扫描且至少0.4秒，清空环视覆盖，再选择旋转位。最多两次、估计累计倒车20 cm，继续受原30秒、起步60 cm总路程和45 cm半径限制；定位或扫描失效、地图改变、跟踪偏离时停车。第二、三阶段及通用前向路径跟踪器未获倒车权限。

[四例原起点回归与五画面内嵌视频](outputs/startup_reverse_regression_20261027_v1/index.html) · [逐次恢复分析](outputs/startup_reverse_regression_20261027_v1/startup_reverse_analysis.json)。049实际倒车约9.1 cm、5.5 cm，112倒车约9.6 cm，均完成停稳后的新扫描；127没有足够已执行来路，拒绝倒车。这三个旧起步失败案例最终仍为 `initial_scan_blocked`：恢复后的地图仍未认证完整旋转空间。倒车动作已生效，但没有据此声称三例导航已解决，或放宽全景交接条件。384项当前工程测试通过。该批为既有案例的开发回归，原24例历史分数与报告保持。

009未触发倒车，本轮位置误差8.65 cm，实用通过、严格失败；原批次6.33 cm严格成功。另加一次同起点、同运行源码、原R16参数的关闭倒车对照，位置误差1.79 cm、严格成功。开启／关闭两次在20.2秒之前物理状态与指令相同，之后目标观测状态和控制分岔；异步感知与规划时序存在差异，单次对照不能确定因果，也不能宣称无回归。新增执行共5次／4个既有初始状态，四例主回归严格0/4、实用1/4；额外009对照不混入这四例计分。全部零碰撞，详见[对照原始比较](outputs/startup_reverse_regression_20261027_v1/reverse_disabled_control_comparison.json)。报告内含四段新版本视频、原049对照及关闭倒车009视频，共六段。

```bash
# our_method/ 下；使用新目录。默认3路策略／3个Isaac Sim，GPU可通过参数调整。
PYTHONPATH=. .venv/bin/python scripts/run_startup_reverse_retest.py --output outputs/startup_reverse_new
PYTHONPATH=. .venv/bin/python scripts/report_startup_reverse_retest.py --evaluation outputs/startup_reverse_new
node scripts/check_startup_reverse_report.js outputs/startup_reverse_new
PYTHONPATH=. .venv/bin/python -m pytest -q tests
```

关闭倒车对照使用独立新目录，可用 `--config config/method_r16_final.json --case-ids task_000009_a00 --policy-gpus 0 --sim-gpus 5` 运行同一复测入口；结束后报告入口加 `--disabled-control 对照输出目录` 将它嵌入主报告。四例主批与对照的清单、源码快照和评分分别保存。

原 `run_r16_test_all.py` 的完整基线冻结入口仍要求原运行源码校验值，重现原版本需使用原报告 `source_snapshot/` 中的源码。它不应在当前已修改第一阶段的源码上生成“原R16未改”的新结果；本次使用明确标记新信息条件与新源码的开发复测入口。

## 已有成绩与边界

原十例实用 **7/10**、严格 **1/10**、实际碰撞 **0/10**；9/10完成环视并进入导航及末端对齐。005中轴线路径受阻，049起步环视受阻，058末端对齐不兼容。当前精确停靠仍有误差。

这是原24例中反复开发使用的十例，不能视为新留出集或完整24例成绩。120秒上限、原初始化、1280×960/2子帧、严格8cm/0.12rad和实用20cm/0.30rad评分保持。C1为带CAD遮挡的二维参数扫描近似；动态行人、真机和全局回环性能尚未验证。

## 全量 test 推理（2026-10-27）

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

## 复测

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

## 清理与验收

旧版本配置、R1–R15结果、实验分支、历史代码快照和一次性诊断入口已清理。保留R16十例和096单例的完整轨迹/视频/冻结源码、最终检查记录，以及少量传感器反例测试夹具。冻结源码是R16评测证据，不是额外可运行方案。

[清理清单](docs/r16_cleanup_plan.json) · [完成记录](docs/r16_cleanup_receipt.json) · [最终验收](docs/r16_finalization_validation.json)

训练数据、模型权重、场景素材和工作区其他独立工程未纳入本次目录清理；BLIP2权重和仿真素材仍复用其路径。完整迭代历史已压缩为 [V76_ITERATIONS.md](docs/V76_ITERATIONS.md)。
