# 雷达版最新导航方案

2026-10-28 用户确定雷达版最新修订为 **`v7.6-r16-targeted-startup-observations-v15`**，采用 **v7.6 R16 三阶段 C1 激光＋RGB语义导航**，工程入口为 [our_method](our_method/README.md)。默认入口在起点不能安全环视时，针对真实证据缺口补扫，比较有界前进／后退并保留旋转目标重规划；批处理地图查询、限制重复搜索，同一观测位原地制动后可续接已取得的环视覆盖。新增末端研究试验仍独立运行。

- [最新版本登记](our_method/final_selection.json) · [版本说明与历史](our_method/docs/V76_ITERATIONS.md) · [工作区约定](AGENTS.md)
- [当前配置：第一阶段联合脱困](our_method/config/method_r16_startup_escape.json)；[上一版地图补扫](our_method/config/method_r16_startup_observation.json)、[沿来路倒车](our_method/config/method_r16_startup_reverse.json)与[原 R16 基线配置](our_method/config/method_r16_final.json)保留。
- [当前起步与效率优化：四例复测、八段五画面内嵌视频](our_method/outputs/startup_information_20261028_v5/index.html)：476项测试通过，4个Isaac Sim并行，570条非零启动指令通过当前原生租约及全部提前刹停回放。112／049／009分别在28.9／18.7／14.4秒完成环视；四例交接3/4、严格0/4、实用2/4、零碰撞。112完整导航实用成功，009略超严格8 cm阈值；049后续导航失败，127仍受短动作预算与关键后方证据缺口限制。127完整搜索13→4次，累计搜索约175→18秒；旧对照3路、本轮4路并行，不将墙钟差异单独归因于算法。各轮仍复用4个旧起点，不能视为新留出集；完整导航严格下降、实用上升，原评分及所有失败保留。
- [上一轮按耗时规划：四例与八段内嵌视频](our_method/outputs/startup_escape_20261028_v12/index.html)：445项测试通过，3个Isaac Sim并行。112在25.7秒完成完整环视交接；四例交接3/4、严格1/4、实用1/4、零碰撞。127仍缺后方车体自由证据与认证连接；112最终22.29 cm未过实用阈值，049第三阶段纠偏失败，009严格成功。旧版交接2/4、实用2/4，不能把起步改善当作完整导航无回归；所有轮次和原评分保留。
- [第一阶段联合脱困：四例回归与六段内嵌视频](our_method/outputs/startup_escape_20261028_v6/index.html)：049在12.2秒识别已到达安全环视位，22.6秒完整环视交接，完整导航实用成功、严格未通过；四例完整环视2/4、严格0/4、实用2/4、零碰撞。112／127仍启动失败，009本次仅实用通过，不能宣称完整导航无回归。418项测试、启动指令及模型里程重放通过，原评分和工程失败记录保留。
- [地图选向与小角度补扫复测：六段同步视频](our_method/outputs/startup_map_observation_regression_20261027_v2/index.html)：049先左右补扫，3.3秒开始原地环视、没有先平移，但仍因刹停已知空间证明不足而失败；112／127也制动认证失败。009补扫后完成环视与严格导航成功。403项测试通过，四例零碰撞；首轮工程失败及中止数据另行保留，不能视为全新留出集。
- [第一阶段有界倒车原起点回归](our_method/outputs/startup_reverse_regression_20261027_v1/index.html)：049实际后退约9.1／5.5 cm，112约9.6 cm，均重新扫描；127无已执行来路而拒绝倒车，三例仍起步失败。009未触发倒车，本轮严格失败、关闭倒车对照严格成功，不能宣称无回归。5次执行／4个旧状态，全部零碰撞；384项工程测试通过，六段五画面视频已嵌入。
- [凝练迭代记录](our_method/docs/V76_ITERATIONS.md)
- [最终十例内嵌HTML](our_method/outputs/test_v76_r16_three_stage_10_20261024/index.html)：实用7/10、严格1/10、碰撞0/10。
- [原 test 24 例全量推理（2026-10-27，RGB／雷达／地图／轨迹同步视频）](our_method/outputs/test_v76_r16_full24_20261027_v2/index.html)：原 R16 基线从原起点完整执行，4 个 Isaac Sim 并行；实用15/24、严格7/24、碰撞0/24。24 段五画面视频已内嵌，可单文件离线播放；原协议和旧报告保持，包含既有开发案例，不是全新留出集。后续起步优化版仅按各轮明确列出的旧案例复测，未将基线全量成绩改写为新版本成绩。
- [最新雷达版选择记录](our_method/final_selection.json)；[原R16选择与清理记录](our_method/docs/r16_original_selection_20261024.json)
- [相对位姿＋视觉伺服／MPC 末端试验](our_method/outputs/relative_pose_servo_mpc_20261026_v1/Relative_Pose_Servo_MPC_Report.html)：旧三例、12次执行；三个精调方案均成功1/3，视觉MPC在toaster达到约1.06cm，但未改善相对激光伺服的三例平均位置精度。
- [SLAM交接与MPC修复、冻结复测](reports/slam_refinement_execution_20261026/SLAM_Refinement_Execution_Report.html)：本轮新增27次末端执行／6个归档初始状态；修正MPC在旧三例成功2/3，另三例冻结复测3/3、平均2.26cm；原评分不变，默认R16未切换，尚未重跑整条导航。
- [固定泊车轨迹＋阶段跟踪 MPC](reports/staged_parking_mpc_20261026/Staged_Parking_MPC_Report.html)：同六个旧状态新增12次成对复测，精调成功保持5/6、零碰撞；双方成功的五例中平均用时14.32→6.08秒、换向8.2→0次、路程59.93→14.58厘米。微波炉仍未解决，完整导航尚未复测。
- [047 有界恢复与五例回归](reports/recoverable_parking_mpc_20261026/Recoverable_Parking_MPC_Report.html)：同六个旧状态再做12次成对复测，精调成功5/6→6/6、零碰撞；047一次换向，11.1秒仿真时间、最终1.66厘米，其余五例指令与物理轨迹逐帧不变。原评分参考点不改；允许在原容差内选2厘米范围的安全终点。首次恢复规划约16秒墙钟，尚未验证实时性或整条导航。
- [SLAM停车前后可视化Case Study](reports/slam_terminal_case_study_20261026/SLAM_Terminal_Case_Study.html)：六例可切换，默认直接看前后终点，再同步回放末端视频、俯视轨迹和误差曲线；047可跳到退让最远处。另保留原三阶段完整录像的独立时间轴，复用已有证据，没有新增实验。
- [停车目标定义核查](reports/goal_definition_audit_20261026/Goal_Definition_Audit.html)：旧GT来自人工接近点吸附安全栅格、朝向物体中心，没有求中轴线上的最近安全停车点。事后核查六例：精调后三例距物体中心更远、四例几何中轴线横偏更大。既有GT评分保持；其改善不能直接视为“尽量接近、处于中轴线”的任务改善。
- [原第三阶段／姿态伺服／姿态MPC成对比较](reports/stage3_attitude_comparison_20261026/Stage3_Controller_Comparison.html)：六个相同第三阶段入口，最终18次分支、零碰撞；自主完成6/6、4/6、4/6，共同完成四例平均决策时间1.48／1.65／1.70秒。MPC求解P95约17.4毫秒，实际采用93/95次，但未加快精调；058、096因C1朝向与视觉中心条件不兼容而退化。原默认控制保留。前两轮36次工程分支也复用同六入口，不能当作独立任务累计。

`our_method/rgbnav/`中沿用版本名的文件是R16的公共依赖；独立旧实验、配置、快照与非R16结果已移除。报告原始评分和视频保持不变。

工作区的`legacy_navigation/`、`apexnav/`、`omni_nav/`及根目录兼容软链接属于独立历史工程和共享资源，本次未删除；R16仍通过这些路径复用部分模型权重、机器人/场景及仿真录制基础。原200条数据在工作区外的`Kitchen-FYP-Data`，保持不变。

WAM-Nav 研究实验已集中整理至 [详细 HTML 总报告](reports/wam_nav_20261026/WAM_Nav_Experiment_Report.html)，含补录训练、四轮雷达融合、倒退诊断、末端精调及清理记录。位置和解释边界见 [AGENTS.md](AGENTS.md)；资产说明见 [wam_nav/README.md](wam_nav/README.md)。
