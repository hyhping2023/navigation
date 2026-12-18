<!-- nfs-copy-retirement-20261114:begin -->
## NFS旧副本清除（2026-11-14，用户新授权）

- 用户明确同意删除data2下的旧工程副本，并表示无需修复软链接、稍后自行调整代码。本条覆盖下文“保留NFS备份／兼容入口、不得直接删除”的迁移过渡约定。
- 清理范围仅为 `/data2/share/huangyehua/navigation_nfs_backup_20261114_a1b9e8ff6e` 和旧兼容软链接 `/data2/share/huangyehua/navigation`；本地 `/home/data/huangyehua/navigation` 及其本地实体目录保持，data2其余目录不动。
- 删除已完成：旧NFS备份目录与旧兼容入口均已不存在，删除错误0；11项关键登记／地图／任务文件、深度v17的485份及记忆v26的599份冻结源码指纹保持。本地数据保留，实际凭证见 [清理回执](reports/nfs_retirement_20261114/receipt.json)。本次只删除NFS旧副本，没有修复历史链接或新增导航。
- 不修复历史绝对路径或其他失效链接，不停止旧终端／Codex进程；已有会话需重新 `cd /home/data/huangyehua/navigation`。
- 移除旧入口后，9个原项目后台服务因硬编码路径重建了旧目录，现已按登记PID与原参数核对后停止，不自动重启；新产生的56个小文件已校验并保存在 `reports/nfs_retirement_20261114/recreated_data2_residue/`，随后清除data2残留。旧终端／Codex及其他任务未停止。
<!-- nfs-copy-retirement-20261114:end -->

<!-- local-workspace-migration-20261114:begin -->
## 当前工作区已迁移到 HOME 本地磁盘（2026-11-14）

- 用户授权整个剩余工作区迁移。日常入口仍为 `/home/data/huangyehua/navigation`，现指向本地 ext4 目录 `/home/data/huangyehua/gpu-team-containers/data/team-gpu7/navigation`；数据不再位于原 NFS 工程目录。
- 现有 `team-gpu7`／`fyp` 容器通过原 `/workspace` 挂载访问 `/workspace/navigation`，容器内已补齐相同 HOME 路径及本地实体路径的兼容链接；未重启或重建容器。容器重建后可运行 [restore_container_aliases.py](reports/local_migration_20261114/restore_container_aliases.py) 恢复这两个别名。
- 395/395 初次复制批次和整树最终核对通过，原跨目录硬链接保留；7720 个项目内部绝对软链接改为等价相对链接，外部链接及冻结文件内容不改。主机 UID1013 与容器 UID1000 的新运行目录使用默认 ACL，双向创建／写入核验通过。
- 9个原项目后台服务已按原参数迁入本地，原端口及健康检查恢复；8份活动 SQLite 数据库的源／本地 SHA-256 与只读副本 quick_check 通过。迁移未停止其他终端、Codex、容器或其他任务。
- 原 NFS 路径 `/data2/share/huangyehua/navigation` 现为指向 HOME 入口的兼容链接，供历史绝对路径使用。原数据保留于 `/data2/share/huangyehua/navigation_nfs_backup_20261114_a1b9e8ff6e`，作为回退副本；仍有旧终端／Codex 持有该目录的 cwd，不得直接删除。已有会话需重新 `cd /home/data/huangyehua/navigation` 才进入本地目录。
- 深度最终选择 rgbd-v4final／v17、485份源码，记忆开发 v26／599份源码，雷达 v8final、地图、20例任务、权重和全部剩余结果保持。最终入口 verify、单例 prepare、USD 组成及主机／容器路径检查通过；未新增导航、SAM推理或运动，原2284项工程门仅核验回执，未重跑或增加验收。
- 迁移期间另一项环境清理于2026-11-14 03:16:50～03:16:54 UTC删除了容器旧 `/home/ubuntu/isaacsim`，证据见迁移检查目录的 `external_sdk_cleanup_receipt.json`。迁移本身未改动SDK或容器挂载；旧SDK在切换前组成检查通过，切换后已不可用。新增环境 `/home/ubuntu/envs/isaaclab3-sim6.2` 仅用于离线USD解析，当前地图及准备入口859个prim、17／18个图层均在本地且无组成错误，不代表新版仿真兼容验收。后续原生导航须先恢复原运行时或进行明确的兼容适配，不能按已就绪启动。
- 以上迁移记录覆盖下文旧条目中的“尚未搬迁”状态；旧清理、失败及成绩记录保留。迁移详情与实际范围查 [migration_receipt.json](reports/local_migration_20261114/migration_receipt.json)。NFS兼容入口仍需可达，不宣称工程已消除所有外部依赖。
<!-- local-workspace-migration-20261114:end -->

<!-- memory-bench-version-index:begin -->
记忆导航版本总览见 [memory-bench/README.md](memory-bench/README.md)：最新开发候选为 v26，保留完整源码、配置及最新三链结果；旧图片/录像的清理范围和逐文件回执亦在该页。深度版本与此分支独立。
<!-- memory-bench-version-index:end -->

<!-- current-depth-v4-selection:begin -->
深度导航 **rgbd-v5final** 已定版。在 Isaac Sim 6.2 RTX 中，case12 的案板 → 洗手台 → 案板三段均通过使用验收，耗时 180.9 仿真秒，接触 0 次。[v5 发布与运行说明](depth_method/releases/rgbd-v5final/README.md) · [完整闭环](depth_method/outputs/v5_service_staging_20261119/index.html)

v4 入口对应 rgbd-v4final 的 v38 发布。[v4 发布与运行说明](depth_method/releases/rgbd-v4final/README.md)
<!-- current-depth-v4-selection:end -->

2026-11-14：按用户要求，`omni_nav/` 与 `wam_nav/` 已完整删除，合计41995个普通文件、约21.4 GiB内容；这两个项目的旧链接仅作历史记录。`memory-bench`、共享模型、机器人／场景及当前深度与雷达最终版保留。本次未搬迁或新增导航，详见[清理回执](reports/workspace_cleanup_20261113_omni_wam/cleanup_receipt.json)。

历史v3开发记录：v21～v23四次运行均未严格通过，接触0；[完整视频／点云／规划图总览](classroom_scene/evaluations/kitchen20_frontal_optimization_20261111/index.html)。该轮完整检查1904/1904，原目标几何与交接位失败保留；默认发布未替换。

<!-- sink-name-comparison-20261110 -->
2026-11-10洗手工作站名称离线对照历史记录：推荐 `hand washing station`＋`freestanding sink`，原关联器在保存观测上完成连续确认；当时仅作离线对照，未新增导航。见[57帧／20名称交互报告](classroom_scene/evaluations/kitchen20_sink_names_20261110_v1/index.html)。

# 唯一当前雷达版：v8final

<!-- current-classroom-map-20261108:begin -->
## 当前教室评测地图与20例任务（2026-11-08）

原始冻结基线[五例实际导航报告](classroom_scene/evaluations/kitchen20_nav5_20261108_v2/index.html)：01／02／03／09／12共777帧、75次SAM，严格0/5、实用0/5、碰撞记录0/5，均在阶段一定位失败，未进入阶段二。冻结v18原完整1470项检查通过；五例来源及制动回放通过。首轮地图入口组成失败已独立保留，当前入口改为绝对子图层包装。视频、SAM、点云、地图与控制时间线均已嵌入HTML；旧20例报告仅为首次设置预检记录。

- 按用户最新指令，后续教室导航评测以 `classroom_scene/maps/scanned_kitchen_v1/navigation.usda` 为基准，登记 `classroom_scene/current_evaluation.json`。它沿用已确认 v4 真实扫描教室＋厨房角落布局，17盏灯EV+6；isaac_sim为主，high_detail仅同布局画质对照，mobile不参与。
- 当前任务 `classroom_scene/maps/scanned_kitchen_v1/cases20.json`：8例门／黑板侧随机起步＋12例三个工作区全部六个有向连续转移各两次。种子2026110801，教室局部随机区域x=7.90～8.75m、y=1.15～2.05m，随机朝向。区域净空、连续支撑和20个起点各181朝向原生查询通过；设置预检时未执行轮驱环视或完整导航，SAM0、导航0。
- 转移先真实到达源工作区，再以实际停稳姿态、同次地图和定位触发下一目标；中间不传送、不预置地图，源任务未达不算通过。保持原45/120秒预算、评分、固定非滚动起点证书及无GT策略输入条件。
- `depth_method/scripts/run_v2final.py` 默认当前20例；不传case-id准备整套，单例用kitchen20_01～20。原36例仅显式 `--suite historical36` 复现。通过输入工作区换场景，348份冻结策略和算法参数未改；入口登记更新，旧入口／登记保存在 `depth_method/releases/rgbd-v2final/registration_history/map_transition_20261108/`。native依然要求当前严格all_checks，不借用旧同步豁免。
- 旧合成教室活动文件、三版废弃设计图层和失败构建副本已清理，必要的4个旧图层仅归档及兼容链接供历史复现。原始导出、机器人／家具资产、冻结结果／视频、雷达／memory／WAM共享场景保留；详见 `classroom_scene/evaluations/kitchen20_v1/cleanup_receipt.json`。原场景保留约定仅在本次用户明确要求删除的旧教室地图范围内被覆盖。
- [当前交互报告](classroom_scene/evaluations/kitchen20_v1/index.html) 含20张真实起点照片。旧门口09三次、雷达v8final及原参考18例的旧成绩均不属于新地图；当前实时、硬件及广泛导航仍未验收。
<!-- current-classroom-map-20261108:end -->

<!-- depth-final-20261108:begin -->
## 当前深度最终冻结版：rgbd-v2final（2026-11-08）

- 用户明确要求“总结全部、固定最终版、删除前置全部实验结果”，本条覆盖旧深度实验结果必须永久保留及r49/rgbd-v1默认选择的要求。仅清理depth_method前置实验结果；雷达v8final、memory-bench、WAM、场景、权重及源码保留。
- 唯一深度入口 `depth_method/scripts/run_v2final.py`；登记 `depth_method/final_selection.json`；`config/method.json`与`config/method_v2final.json`相同。348份冻结源码来自原v18三次记录，只迁移启动器场景输入路径，算法和参数不改；固定执行 `releases/rgbd-v2final/source`，不使用未验收的独立运行时v2作默认。原V1登记移到`releases/rgbd-v1/final_selection.json`。
- 单固定Femto RGB-D、平面关键帧图加3D测量、41.321～1035毫米实体高度内终点裁剪/射线相交、5厘米单图、4厘米水平余量、固定起点0.50米/20毫米证书、SAM3.1及分阶段预停靠/对中精调保持；未知不自动放行、不倒车、无GT输入、原评分与45/120秒预算不变。不是完整6DoF SLAM。
- 原同一旧门口09三次严格3/3、零接触；2581帧/409SAM/2224非零已核验。为继承证据，非新评测/多case/留出集/全36例/实机验收。最后运行时研究保留：2581帧/520图等价、重建中位26.88→7.95秒；两轮1556/1557及三次60秒P99约272/264/273毫秒、请求4步计数8步失败不抹去。实时、硬件与广泛导航仍未通过。
- 总结与三段视频/点云/地图：`depth_method/outputs/depth_v2final/index.html`；功能证据在`evidence/v18`，最后未验收运行时在`evidence/runtime_v2`；旧版本结论在`history/registration_summary.json`，删除回执`cleanup_receipt.json`。旧深度结果路径已按用户要求删除，不再据失效的旧路径找默认版本。
<!-- depth-final-20261108:end -->

2026-10-29 用户将当前 v15 正式统一命名为 **`v8final`**，确定为唯一当前雷达版。它沿用 `v7.6-r16-targeted-startup-observations-v15` 的三阶段 C1 激光＋RGB语义导航，算法参数和126份冻结运行源码保持一致，仅更新版本元数据、正式入口与登记。工程入口为 [our_method](our_method/README.md)，发布说明见 [V8FINAL](our_method/docs/V8FINAL.md)。第一阶段仍在起点不能安全环视时补扫、比较有界前进／后退并重规划；末端研究与后续深度相机版独立运行。

- [最新版本登记](our_method/final_selection.json) · [版本说明与历史](our_method/docs/V76_ITERATIONS.md) · [工作区约定](AGENTS.md)
- [唯一版本配置：method_v8final.json](our_method/config/method_v8final.json)与[默认 method.json](our_method/config/method.json)完全一致；正式入口为[run_v8final.py](our_method/scripts/run_v8final.py)。[v15来源配置](our_method/config/method_r16_startup_escape.json)、[上一版地图补扫](our_method/config/method_r16_startup_observation.json)、[沿来路倒车](our_method/config/method_r16_startup_reverse.json)与[原 R16 基线配置](our_method/config/method_r16_final.json)保留。
- [继承的v15冻结证据：四例复测、八段五画面内嵌视频](our_method/outputs/startup_information_20261028_v5/index.html)：476项测试通过，4个Isaac Sim并行，570条非零启动指令通过当前原生租约及全部提前刹停回放。112／049／009分别在28.9／18.7／14.4秒完成环视；四例交接3/4、严格0/4、实用2/4、零碰撞。112完整导航实用成功，009略超严格8 cm阈值；049后续导航失败，127仍受短动作预算与关键后方证据缺口限制。127完整搜索13→4次，累计搜索约175→18秒；旧对照3路、本轮4路并行，不将墙钟差异单独归因于算法。各轮仍复用4个旧起点，不能视为新留出集；完整导航严格下降、实用上升，原评分及所有失败保留。
- [上一轮按耗时规划：四例与八段内嵌视频](our_method/outputs/startup_escape_20261028_v12/index.html)：445项测试通过，3个Isaac Sim并行。112在25.7秒完成完整环视交接；四例交接3/4、严格1/4、实用1/4、零碰撞。127仍缺后方车体自由证据与认证连接；112最终22.29 cm未过实用阈值，049第三阶段纠偏失败，009严格成功。旧版交接2/4、实用2/4，不能把起步改善当作完整导航无回归；所有轮次和原评分保留。
- [第一阶段联合脱困：四例回归与六段内嵌视频](our_method/outputs/startup_escape_20261028_v6/index.html)：049在12.2秒识别已到达安全环视位，22.6秒完整环视交接，完整导航实用成功、严格未通过；四例完整环视2/4、严格0/4、实用2/4、零碰撞。112／127仍启动失败，009本次仅实用通过，不能宣称完整导航无回归。418项测试、启动指令及模型里程重放通过，原评分和工程失败记录保留。
- [地图选向与小角度补扫复测：六段同步视频](our_method/outputs/startup_map_observation_regression_20261027_v2/index.html)：049先左右补扫，3.3秒开始原地环视、没有先平移，但仍因刹停已知空间证明不足而失败；112／127也制动认证失败。009补扫后完成环视与严格导航成功。403项测试通过，四例零碰撞；首轮工程失败及中止数据另行保留，不能视为全新留出集。
- [第一阶段有界倒车原起点回归](our_method/outputs/startup_reverse_regression_20261027_v1/index.html)：049实际后退约9.1／5.5 cm，112约9.6 cm，均重新扫描；127无已执行来路而拒绝倒车，三例仍起步失败。009未触发倒车，本轮严格失败、关闭倒车对照严格成功，不能宣称无回归。5次执行／4个旧状态，全部零碰撞；384项工程测试通过，六段五画面视频已嵌入。
- [凝练迭代记录](our_method/docs/V76_ITERATIONS.md)
- [原R16十例内嵌HTML（历史）](our_method/outputs/test_v76_r16_three_stage_10_20261024/index.html)：实用7/10、严格1/10、碰撞0/10。
- [原 test 24 例全量推理（2026-10-27，RGB／雷达／地图／轨迹同步视频）](our_method/outputs/test_v76_r16_full24_20261027_v2/index.html)：原 R16 基线从原起点完整执行，4 个 Isaac Sim 并行；实用15/24、严格7/24、碰撞0/24。24 段五画面视频已内嵌，可单文件离线播放；原协议和旧报告保持，包含既有开发案例，不是全新留出集。后续起步优化版仅按各轮明确列出的旧案例复测，未将基线全量成绩改写为新版本成绩。
- [最新雷达版选择记录](our_method/final_selection.json)；[原R16选择与清理记录](our_method/docs/r16_original_selection_20261024.json)
- [相对位姿＋视觉伺服／MPC 末端试验](our_method/outputs/relative_pose_servo_mpc_20261026_v1/Relative_Pose_Servo_MPC_Report.html)：旧三例、12次执行；三个精调方案均成功1/3，视觉MPC在toaster达到约1.06cm，但未改善相对激光伺服的三例平均位置精度。
- [SLAM交接与MPC修复、冻结复测](reports/slam_refinement_execution_20261026/SLAM_Refinement_Execution_Report.html)：本轮新增27次末端执行／6个归档初始状态；修正MPC在旧三例成功2/3，另三例冻结复测3/3、平均2.26cm；原评分不变，默认R16未切换，尚未重跑整条导航。
- [固定泊车轨迹＋阶段跟踪 MPC](reports/staged_parking_mpc_20261026/Staged_Parking_MPC_Report.html)：同六个旧状态新增12次成对复测，精调成功保持5/6、零碰撞；双方成功的五例中平均用时14.32→6.08秒、换向8.2→0次、路程59.93→14.58厘米。微波炉仍未解决，完整导航尚未复测。
- [047 有界恢复与五例回归](reports/recoverable_parking_mpc_20261026/Recoverable_Parking_MPC_Report.html)：同六个旧状态再做12次成对复测，精调成功5/6→6/6、零碰撞；047一次换向，11.1秒仿真时间、最终1.66厘米，其余五例指令与物理轨迹逐帧不变。原评分参考点不改；允许在原容差内选2厘米范围的安全终点。首次恢复规划约16秒墙钟，尚未验证实时性或整条导航。
- [SLAM停车前后可视化Case Study](reports/slam_terminal_case_study_20261026/SLAM_Terminal_Case_Study.html)：六例可切换，默认直接看前后终点，再同步回放末端视频、俯视轨迹和误差曲线；047可跳到退让最远处。另保留原三阶段完整录像的独立时间轴，复用已有证据，没有新增实验。
- [停车目标定义核查](reports/goal_definition_audit_20261026/Goal_Definition_Audit.html)：旧GT来自人工接近点吸附安全栅格、朝向物体中心，没有求中轴线上的最近安全停车点。事后核查六例：精调后三例距物体中心更远、四例几何中轴线横偏更大。既有GT评分保持；其改善不能直接视为“尽量接近、处于中轴线”的任务改善。
- [原第三阶段／姿态伺服／姿态MPC成对比较](reports/stage3_attitude_comparison_20261026/Stage3_Controller_Comparison.html)：六个相同第三阶段入口，最终18次分支、零碰撞；自主完成6/6、4/6、4/6，共同完成四例平均决策时间1.48／1.65／1.70秒。MPC求解P95约17.4毫秒，实际采用93/95次，但未加快精调；058、096因C1朝向与视觉中心条件不兼容而退化。原默认控制保留。前两轮36次工程分支也复用同六入口，不能当作独立任务累计。

`our_method/rgbnav/`中沿用历史版本名的文件是 v8final 的继承类和公共依赖。旧配置、报告及 `our_method_startup_*` 开发副本只供追溯，不是并列发布版本。本次没有删除历史记录；v15原登记见[归档](our_method/docs/v15_selection_20261028.json)，更名和来源一致性见[校验](our_method/docs/v8final_validation_20261029.json)。报告原始修订号、评分和视频保持不变。

工作区的`legacy_navigation/`、`apexnav/`、`omni_nav/`及根目录兼容软链接属于独立历史工程和共享资源，本次未删除；v8final 仍通过这些路径复用部分模型权重、机器人/场景及仿真录制基础。原200条数据在工作区外的`Kitchen-FYP-Data`，保持不变。

WAM-Nav 研究实验已集中整理至 [详细 HTML 总报告](reports/wam_nav_20261026/WAM_Nav_Experiment_Report.html)，含补录训练、四轮雷达融合、倒退诊断、末端精调及清理记录。位置和解释边界见 [AGENTS.md](AGENTS.md)；资产说明见 [wam_nav/README.md](wam_nav/README.md)。


独立C1记忆近物实验：[完整录像（指令＋实际体距，Base64）](memory-bench/runs/c1_interior_memory_20261030_v1/video_with_commands_final/index.html)／[逐项结果](memory-bench/runs/c1_interior_memory_20261030_v1/index.html)。从走廊实际到冰箱旁25.4厘米，厨房／厕所内部巡航通过，中途回走廊一次，19.47米、零碰撞；马桶接近受制动认证阻塞，浴室与整圈返回未完成。采用历史双模型身份＋当前C1连续1秒复核的新记忆条件，非当前帧重新识别或导航加速成绩；原v8final发布不变。

最新深度v3开发修订v26：近场停靠参考锁定，完整工程1929/1930；同case12实际严格0/1，默认发布保持。[完整审阅报告](classroom_scene/evaluations/kitchen20_v3_rewrite_20261111_v26/index.html)。

最新深度v3开发修订v27：近场停靠参考锁定，完整工程1936/1937；同case12实际严格0/1，默认发布保持。[完整审阅报告](classroom_scene/evaluations/kitchen20_v3_rewrite_20261111_v27/index.html)。

最新深度v3开发修订v28：固定目标与实用到达优先；完整工程1963/1963，同case12连续转移一次，原严格0/1、实用0/1，默认发布保持。[完整审阅报告](classroom_scene/evaluations/kitchen20_v3_rewrite_20261112_v28/index.html)。

补修开发版v29：实用参考窗口，420份来源、1970/1970全检，原生0；用户要求的一次实际运行是v28，105.6秒未完成源任务。[实际运行与补修审阅](classroom_scene/evaluations/kitchen20_v3_rewrite_20261112_v28/index.html)。

最新深度v3开发修订v29补跑：固定目标与实用到达优先；复用完整工程1970/1970，同case12补跑一次，原严格0/1、实用0/1，默认发布保持。[完整审阅报告](classroom_scene/evaluations/kitchen20_v3_rewrite_20261112_v29_native_v1/index.html)。

最新深度v3开发修订v30：连续转移定位与路线恢复；完整工程1993/1993，同case12一次，原严格0/1、实用0/1。[完整报告](classroom_scene/evaluations/kitchen20_v3_rewrite_20261112_v30/index.html)。默认发布保持。

最新深度v3开发修订v32：显式预算绑定，继承v30连续转移恢复；完整工程2015/2015，同case12一次，原严格0/1、实用0/1。[完整报告](classroom_scene/evaluations/kitchen20_v3_rewrite_20261112_v32/index.html)。默认发布保持。

深度v33开发实测：完整工程2036/2036，同case12一次，严格0/1、实用0/1。[完整报告](classroom_scene/evaluations/kitchen20_v3_rewrite_20261112_v33/index.html)。默认发布保持。


最新深度开发代为 **rgbd-v4**：目标区域保持与工作区前缘近似正对，统一入口 `depth_method/scripts/run_v4.py`（当前选中开发修订dev-v16），登记 `depth_method/v4_development_selection.json`。本代新增到达合同与旧评分并列，完整工程及实际结果见登记；默认发布仍为rgbd-v2final，雷达v8final。

深度V4首轮：完整工程2079/2079，新居中接近合同0/3，原严格0/3、实用0/3。[完整报告](classroom_scene/evaluations/kitchen20_v4_centered_20261112_v1/index.html)。

深度V4第二修订：完整工程2083/2084，新居中接近合同0/3，原严格0/3、实用0/3。[完整报告](classroom_scene/evaluations/kitchen20_v4_centered_20261112_v2/index.html)。

深度V4当前第三修订：完整工程2097/2097，新居中接近合同1/2，原严格0/2、实用0/2。[完整报告](classroom_scene/evaluations/kitchen20_v4_centered_20261112_v3/index.html)。

当前v4实测：洗手台03在57.2秒停稳到达，实体间距28.04厘米，独立可见目标居中评价通过。连续转移12在案板控制器确认后进入第二段，127.4秒因通行余量拒绝未恢复而终止；两例零接触，完整连续导航未通过。原严格／实用评分与新任务合同单列，默认发布保持，实时／硬件未验收。

深度V4前缘对正第六修订：完整工程2157/2158，新前缘对正接近合同0/3，原严格0/3、实用0/3。[完整报告](classroom_scene/evaluations/kitchen20_v4_operable_20261112_v6/index.html)。

深度V4前缘对正第七修订：完整工程2167/2167，新前缘对正接近合同0/2，原严格0/2、实用1/2。[完整报告](classroom_scene/evaluations/kitchen20_v4_operable_20261112_v7/index.html)。

深度V4前缘对正第八修订：完整工程2179/2179，新前缘对正接近合同0/2，原严格0/2、实用0/2。[完整报告](classroom_scene/evaluations/kitchen20_v4_operable_20261112_v8/index.html)。

深度V4前缘对正第九修订：完整工程2186/2187，新前缘对正接近合同1/2，原严格0/2、实用1/2。[完整报告](classroom_scene/evaluations/kitchen20_v4_operable_20261113_v9/index.html)。

深度V4前缘对正第十修订：完整工程2197/2197，新前缘对正接近合同1/1，原严格0/1、实用1/1。[完整报告](classroom_scene/evaluations/kitchen20_v4_operable_20261113_v10/index.html)。

深度V4前缘对正第十修订：完整工程2197/2197，新前缘对正接近合同0/1，原严格0/1、实用0/1。[完整报告](classroom_scene/evaluations/kitchen20_v4_operable_20261113_v10_repeat_01/index.html)。

深度V4前缘对正第十修订：完整工程2197/2197，新前缘对正接近合同1/1，原严格0/1、实用1/1。[完整报告](classroom_scene/evaluations/kitchen20_v4_operable_20261113_v10_repeat_02/index.html)。

深度V4第十修订完整改造：465份冻结来源，同case12主轮及两次同源复测，新合同2/3，原实用2/3、严格0/3。主轮全检2197/2197，复测复用回执。[三次完整交互报告](classroom_scene/evaluations/kitchen20_v4_operable_20261113_v10_stability/index.html)。实时与硬件未验收。

历史开发dev-v11：468份冻结来源、完整2213/2213工程检查；原case12实际运行195.3秒，终态v4_recovery_budget_exhausted，新合同0/1、原实用0/1、原严格0/1，失败记录保留。[完整报告](classroom_scene/evaluations/kitchen20_v4_operable_20261113_v11/index.html)。

历史开发dev-v12：471份冻结来源、完整2224/2224工程检查；原case12实际运行133.0秒，终态nav3d_relocalization_failed，新合同0/1、原实用0/1、原严格0/1，失败记录保留。[完整报告](classroom_scene/evaluations/kitchen20_v4_operable_20261113_v12/index.html)。

深度V4方向续接与定位交接第十一修订：完整工程2213/2213，新前缘对正接近合同0/1，原严格0/1、实用0/1。[完整报告](classroom_scene/evaluations/kitchen20_v4_operable_20261113_v11/index.html)。

深度V4方向续接与定位交接第十二修订：完整工程2224/2224，新前缘对正接近合同0/1，原严格0/1、实用0/1。[完整报告](classroom_scene/evaluations/kitchen20_v4_operable_20261113_v12/index.html)。

历史开发dev-v13：474份冻结来源，主轮完整2235/2235工程检查，两次同源复测复用回执；同一case12三次新合同2/3，原实用2/3、原严格0/3。旧失败及原评分保留。[三次完整报告](classroom_scene/evaluations/kitchen20_v4_operable_20261113_v13_stability/index.html)。

深度V4方向续接与定位交接第十三修订：完整工程2235/2235，新前缘对正接近合同1/1，原严格0/1、实用1/1。[完整报告](classroom_scene/evaluations/kitchen20_v4_operable_20261113_v13/index.html)。

深度V4方向续接与定位交接第十三修订：完整工程2235/2235，新前缘对正接近合同1/1，原严格0/1、实用1/1。[完整报告](classroom_scene/evaluations/kitchen20_v4_operable_20261113_v13_repeat_02/index.html)。

深度V4方向续接与定位交接第十三修订：完整工程2235/2235，新前缘对正接近合同0/1，原严格0/1、实用0/1。[完整报告](classroom_scene/evaluations/kitchen20_v4_operable_20261113_v13_repeat_01/index.html)。

深度V4第十三修订完整改造：474份冻结来源，同case12主轮及两次同源复测，新合同2/3，原实用2/3、严格0/3。主轮全检2235/2235，复测复用回执。[三次完整交互报告](classroom_scene/evaluations/kitchen20_v4_operable_20261113_v13_stability/index.html)。实时与硬件未验收。

深度V4补看子目标保持第十四修订：完整工程2243/2243，新前缘对正接近合同0/1，原严格0/1、实用0/1。[完整报告](classroom_scene/evaluations/kitchen20_v4_operable_20261113_v14/index.html)。

深度V4完整观测保持与深度交接第十五修订：完整工程2259/2259，新前缘对正接近合同1/1，原严格0/1、实用1/1。[完整报告](classroom_scene/evaluations/kitchen20_v4_operable_20261113_v15/index.html)。

深度V4完整观测保持与深度交接第十五修订：完整工程2259/2259，新前缘对正接近合同0/1，原严格0/1、实用0/1。[完整报告](classroom_scene/evaluations/kitchen20_v4_operable_20261113_v15_repeat_01/index.html)。

深度V4完整观测保持与深度交接第十五修订：完整工程2259/2259，新前缘对正接近合同1/1，原严格0/1、实用1/1。[完整报告](classroom_scene/evaluations/kitchen20_v4_operable_20261113_v15_repeat_02/index.html)。

深度V4第十五修订完整改造：479份冻结来源，同case12主轮及两次同源复测，新合同2/3，原实用2/3、严格0/3。主轮全检2259/2259，复测复用回执。[三次完整交互报告](classroom_scene/evaluations/kitchen20_v4_operable_20261113_v15_stability/index.html)。实时与硬件未验收。

深度V4进场联合朝向第十六修订：完整工程2268/2268，新前缘对正接近合同1/1，原严格0/1、实用1/1。[完整报告](classroom_scene/evaluations/kitchen20_v4_operable_20261113_v16/index.html)。

深度V4进场联合朝向第十六修订：完整工程2268/2268，新前缘对正接近合同1/1，原严格0/1、实用1/1。[完整报告](classroom_scene/evaluations/kitchen20_v4_operable_20261113_v16_repeat_01/index.html)。

深度V4进场联合朝向第十六修订：完整工程2268/2268，新前缘对正接近合同1/1，原严格0/1、实用1/1。[完整报告](classroom_scene/evaluations/kitchen20_v4_operable_20261113_v16_repeat_02/index.html)。

深度V4第十六修订完整改造：482份冻结来源，同case12主轮及两次同源复测，新合同3/3，原实用3/3、严格0/3。主轮全检2268/2268，复测复用回执。[三次完整交互报告](classroom_scene/evaluations/kitchen20_v4_operable_20261113_v16_stability/index.html)。实时与硬件未验收。
