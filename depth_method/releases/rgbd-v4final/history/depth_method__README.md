<!-- current-depth-v4-selection:begin -->
当前深度开发选中 **rgbd-v4-target-centered-dev-v16**，统一入口为 `depth_method/scripts/run_v4.py`。482份冻结来源，完整工程2268/2268；同一case12案板→洗手台的三次冻结运行按当前工作面合同3/3通过，耗时204.6／172.9／175.9仿真秒，原实用3/3、原严格0/3、碰撞0。三次仍只有1个初态；正式发布rgbd-v2final及雷达v8final保持，实时、硬件和机械臂未验收。[三次完整视频／点云／地图报告](../classroom_scene/evaluations/kitchen20_v4_operable_20261113_v16_stability/index.html)。
<!-- current-depth-v4-selection:end -->

历史v3开发记录：v21～v23四次运行均未严格通过，接触0；[完整视频／点云／规划图总览](../classroom_scene/evaluations/kitchen20_frontal_optimization_20261111/index.html)。该轮完整检查1904/1904，原目标几何与交接位失败保留；默认发布未替换。

<!-- sink-name-comparison-20261110 -->
2026-11-10洗手工作站名称离线对照历史记录：推荐 `hand washing station`＋`freestanding sink`，原关联器在保存观测上完成连续确认；当时仅作离线对照，未新增导航。见[57帧／20名称交互报告](../classroom_scene/evaluations/kitchen20_sink_names_20261110_v1/index.html)。

# 深度导航最终冻结版 rgbd-v2final

当前评测使用真实扫描scanned_kitchen_v1及黑板中心启动区scanned-kitchen20-v2。用户要求移除独立控制进程后，独立单控制循环候选`rgbd-v2-sync-navigation-dev-v1`已运行同初态case12一次：`experiment_timeout`，严格0/1、实用0/1、碰撞0/1，源控制器确认=True、源严格=False、第二段开始=True。[本轮完整视频／点云／地图](../classroom_scene/evaluations/kitchen20_sync_navigation_20261109_v1/index.html)。完整工程1583/1583，同步必过项1579/1579；独立控制旧失败保留，实时／硬件未验收。该轮结束时v2累计2次仍仅1个初态，其余19例未执行；原26.2秒失败、门前v1成绩和默认rgbd-v2final保持。SAM3.1服务保留，移除的是独立轮速控制进程。

当前最终版为v18导航策略的冻结同步仿真基线，唯一登记：[final_selection.json](final_selection.json)。固定348份来源，只迁移启动器场景路径，算法和参数不变。独立运行时v2仍未通过，未作为默认执行方式。

完整总结、三段视频、点云、地图、结果和清理回执：[最终报告](outputs/depth_v2final/index.html)。

当前流程：单固定Femto RGB-D → 平面关键帧SLAM和3D测量 → 实体41.321～1035毫米高度内终点裁剪、射线相交形成5厘米单图 → SAM3.1与实测外沿目标 → 阶段一固定起点环视 → 阶段二约50厘米预停靠 → 阶段三对中、转正、法线接近与停车确认。保持4厘米水平余量、未知不自动可走、阶段二/三不倒车、无GT输入及全部提前制动。不是完整6DoF SLAM。

原门口09同一起点三次严格通过、零接触，仅是已知case的同步功能证据。不是全36例、留出集、实机或墙钟实时验收。本次定版没有新增导航运行、模型调用或重新计分。

唯一入口 [run_v2final.py](scripts/run_v2final.py) 使用 [冻结源码](releases/rgbd-v2final/source)。配置 [method_v2final.json](config/method_v2final.json) 与默认 [method.json](config/method.json) 完全一致，内部修订号保留v18来源。工作区其余开发配置和旧脚本属于历史研究，不代表当前选择。

```bash
our_method/.venv/bin/python depth_method/scripts/run_v2final.py --mode verify
our_method/.venv/bin/python depth_method/scripts/run_v2final.py --mode prepare --output depth_method/run/kitchen20_blackboard_v2
# 单例可加 --case-id kitchen20_01；旧36例复现须显式 --suite historical36
```

verify/prepare不启动模型或运动；native仍需匹配当前冻结来源的严格all_checks回执，旧三次成功不自动豁免检查。没有将实时失败改成通过。

最新研究保留执行短通道、缓存、后台归档与并行重建，但两轮检查1556/1557；三次60秒控制长测P99约272/264/273毫秒，原要求150毫秒；原生4步/8步计数不一致仍未解决。硬件写轮、局部快速再认证与增量瓦片未完成。详见最终报告。

前置深度实验原始结果按2026-11-08用户要求删除，仅保留最终功能证据及最后运行时失败证据。小体积旧版本登记和失败结论保留在[历史摘要](outputs/depth_v2final/history/registration_summary.json)。必要场景与案例输入迁到scenes/、assets/validation/；旧报告生成器可能不再能重跑。雷达v8final、记忆/WAM项目、源码和模型不清理。旧rgbd-v1登记见[兼容归档](releases/rgbd-v1/final_selection.json)，它不是当前深度版。

独立教室转角定位修复候选：[`rgbd-v2-yaw-recovery-dev-v3`](candidates/rgbd-v2-yaw-recovery-v3/README.md)。[完整开发报告](../classroom_scene/evaluations/kitchen20_yaw_repair_20261108/index.html)保留各版本结果和失败。默认冻结发布未替换，完整导航与实时仍未验收。

阶段二速度优化开发候选：[`rgbd-v2-transit-speed-dev-v4`](candidates/rgbd-v2-transit-speed-v4/README.md)，未知目标探索保留0.12米/秒／0.6米，目标定位后的接近段最高0.15米/秒／0.9米，修正末端追点急转，阶段三仍0.03米/秒。完整工程检查1540/1540；同初态12一次实际运行结果为`experiment_timeout`，严格0/1。位置误差峰值升至33.75厘米，完整导航仍未通过。详见[完整报告](../classroom_scene/evaluations/kitchen20_transit_speed_20261109_v5/index.html)。默认发布rgbd-v2final保持。

阶段二补看修复独立候选：[`rgbd-v2-semantic-inspection-dev-v1`](candidates/rgbd-v2-semantic-inspection-v1/README.md)，361份冻结来源。修正短转向直接到位、同位无收益重复补看及有效停扫被零速超时打断的问题。19项回归、6处原始RGB-D首动作检查通过；两次完整全检1558/1559、1556/1559仍因独立控制时序失败，严格入口未启动导航，新增导航0、SAM0。[修复证据HTML](../classroom_scene/evaluations/kitchen20_semantic_inspection_20261109_v1/index.html)内嵌原26.2秒失败视频／点云／地图，不能视为新版运行。当前任务登记和最新实际结果保持；原定位、碰撞、制动、评分、速度及预算不变，默认发布未替换，端到端与实时仍待验收。

最新深度v3开发修订v26：近场停靠参考锁定，完整工程1929/1930；同case12实际严格0/1，默认发布保持。[完整审阅报告](../classroom_scene/evaluations/kitchen20_v3_rewrite_20261111_v26/index.html)。

最新深度v3开发修订v27：近场停靠参考锁定，完整工程1936/1937；同case12实际严格0/1，默认发布保持。[完整审阅报告](../classroom_scene/evaluations/kitchen20_v3_rewrite_20261111_v27/index.html)。

最新深度v3开发修订v28：固定目标与实用到达优先；完整工程1963/1963，同case12连续转移一次，原严格0/1、实用0/1，默认发布保持。[完整审阅报告](../classroom_scene/evaluations/kitchen20_v3_rewrite_20261112_v28/index.html)。

补修开发版v29：实用参考窗口，420份来源、1970/1970全检，原生0；用户要求的一次实际运行是v28，105.6秒未完成源任务。[实际运行与补修审阅](../classroom_scene/evaluations/kitchen20_v3_rewrite_20261112_v28/index.html)。

最新深度v3开发修订v29补跑：固定目标与实用到达优先；复用完整工程1970/1970，同case12补跑一次，原严格0/1、实用0/1，默认发布保持。[完整审阅报告](../classroom_scene/evaluations/kitchen20_v3_rewrite_20261112_v29_native_v1/index.html)。

最新深度v3开发修订v30：连续转移定位与路线恢复；完整工程1993/1993，同case12一次，原严格0/1、实用0/1。[完整报告](../classroom_scene/evaluations/kitchen20_v3_rewrite_20261112_v30/index.html)。默认发布保持。

最新深度v3开发修订v32：显式预算绑定，继承v30连续转移恢复；完整工程2015/2015，同case12一次，原严格0/1、实用0/1。[完整报告](../classroom_scene/evaluations/kitchen20_v3_rewrite_20261112_v32/index.html)。默认发布保持。

深度v33开发实测：完整工程2036/2036，同case12一次，严格0/1、实用0/1。[完整报告](../classroom_scene/evaluations/kitchen20_v3_rewrite_20261112_v33/index.html)。默认发布保持。


最新深度开发代为 **rgbd-v4**：目标区域保持与工作区前缘近似正对，统一入口 `depth_method/scripts/run_v4.py`（当前选中开发修订dev-v16），登记 `depth_method/v4_development_selection.json`。本代新增到达合同与旧评分并列，完整工程及实际结果见登记；默认发布仍为rgbd-v2final，雷达v8final。


V4开发入口使用当前教室20例登记：

```bash
our_method/.venv/bin/python depth_method/scripts/run_v4.py --mode verify
our_method/.venv/bin/python depth_method/scripts/run_v4.py --mode prepare --case-id kitchen20_02 --output classroom_scene/evaluations/v4_my_run_02
```

准备仅绑定场景、任务及冻结源码。实际导航需要匹配同一版本的完整工程回执，使用入口的 `--mode native --gate-receipt ... --gpu ... --semantic-gpu ...`。现有v4仅接入Isaac同步功能验证；实时和硬件状态由评测登记单列。

V4当前配置为 `source/depth_method/config/femto_depth_v4_target_centered_v10.json`。`rgbd_v4/operable.py`编排三个阶段；`task_region.py`保持首次可信实例的工作区域及接近侧，当前语义测量单独更新；`edge_reference.py`从关联工作区深度中拟合前缘，排除内部线／台腿并拒绝方向突变；`dual_map.py`维护近期观测及长期确认；`recovery.py`限制失败方向的重复尝试；`fusion.py`与`native_motion.py`接入原始IMU、轮关节编码器与RGB-D一致性复核；`clock_contract.py`逐步核验实际物理时钟。

阶段一默认允许固定起点环视，更新语义地图。阶段二仍在外接圆二维图中通行；有目标时进入其工作区域前方并选择横向位置和近似正对姿态，无目标时沿语义相关区域探索。阶段三只提交不超过0.35米的短进场，按工作区前缘小角度修正并检查当前图像与深度；连续目标优先从当前可旋转区域接续，否则沿实际已执行前缀退出至较早宽裕点，倒车不超过0.8米。关联来源、失败目的地、拒绝格及恢复预算写入逐帧记录。

独立新合同`workarea_front_aligned_v1`为前缘偏航≤5°、主体水平中心误差≤5%、实体间距15～30厘米（期望20厘米）、停稳0.5秒及至少两份新鲜RGB-D。目标区域是带来源的有限区域，18厘米半径属于启发式关联范围，并非标定过的定位置信区间；机械臂工作空间及实际操作仍未验证。原严格／实用评分不变。

近期图使用3秒观测，长期图保留至600秒并按180秒半衰期降低可信度；长期确认至少两份间隔0.2秒的观测，新障碍立即阻挡。旧障碍只有被原XY格与高度格内的独立新射线连续越过四次才允许清除。证据过期变未知，不因衰减自动变自由；第十修订在已更新的分区恢复原时间与独立次数；历史高度不完整的单元按全高度保守清障，未更新区不授权运动。空间规则仍为原高度区间内命中阻挡、射线穿柱体且终点在区间外提供自由证据，不把地板往上投影。

惯性与编码器不能代替绝对定位：原视觉／深度拟合合格后才检查与实测运动的一致性，融合后的结果再核验原深度残差与秩；失去视觉定位仍停车。输入不含世界位姿、绝对方向、世界速度或命令积分。实际Isaac物理场景统一120Hz，静止校验原始IMU时钟映射并保留原时间戳；本次仅同步仿真接线，不代表硬件标定或实时验收。首轮接线失败、旧工程失败与全部旧成绩保留。

深度V4首轮：完整工程2079/2079，新居中接近合同0/3，原严格0/3、实用0/3。[完整报告](../classroom_scene/evaluations/kitchen20_v4_centered_20261112_v1/index.html)。

深度V4第二修订：完整工程2083/2084，新居中接近合同0/3，原严格0/3、实用0/3。[完整报告](../classroom_scene/evaluations/kitchen20_v4_centered_20261112_v2/index.html)。

深度V4历史第三修订：完整工程2097/2097，新居中接近合同1/2，原严格0/2、实用0/2。[完整报告](../classroom_scene/evaluations/kitchen20_v4_centered_20261112_v3/index.html)。

历史第三修订实测：洗手台03在57.2秒停稳到达，实体间距28.04厘米，独立可见目标居中评价通过。连续转移12在案板控制器确认后进入第二段，127.4秒因通行余量拒绝未恢复而终止；两例零接触，完整连续导航未通过。原严格／实用评分与新任务合同单列，默认发布保持，实时／硬件未验收。

第七修订在实际交接位置到达后再原地对准，并要求停稳后的新身份和当前深度。锁定任务区域通行期间可以暂时离开目标视野，不因此拉黑可行路线。地图绑定的前缘参考保留原时间，不反复要求整条前缘重拟合；它仅提供方向，所有实际运动仍须当前图和全部原生制动通过。完整工程2167/2167，原生结果见当前开发登记。

第八修订：以最终前缘朝向和相机位姿求横向交接位置，先留40厘米局部观察空间，停稳后的新水平中心才允许交接。已可信前缘不再重复拟合，保留原时间；短线进场保持已提交航向，进场终点仍须在5%图像窗口内。完整工程2179/2179，原生结果见当前开发登记。

第九修订起使用RGB-D平面位姿图及IMU／实测轮编码器增量约束，三维点云按真实车体高度区间生成单张二维障碍图；不是完整六自由度惯性SLAM。近期与长期双图是时间证据层。阶段二用外接圆通行并选择最终视角居中的交接位；阶段三绑定一次停稳的新水平中心，24秒／0.35米内由当前深度逐帧支持，保留旧语义时间，避免近场反复SAM重锁。合格窗口主动刹停后才确认；中心超5%时不前进，仅在原5°朝向窗口内允许停车微调。所有运动仍须实测地图、定位、租约和全部原生制动通过。

深度V4前缘对正第六修订：完整工程2157/2158，新前缘对正接近合同0/3，原严格0/3、实用0/3。[完整报告](../classroom_scene/evaluations/kitchen20_v4_operable_20261112_v6/index.html)。

深度V4前缘对正第七修订：完整工程2167/2167，新前缘对正接近合同0/2，原严格0/2、实用1/2。[完整报告](../classroom_scene/evaluations/kitchen20_v4_operable_20261112_v7/index.html)。

第十修订（历史冻结）：同实例新视角测量在停稳交接位置经两份独立观测共识更新，固定区域不重新锁定；任务交接不主动触发普通全局回环，真正失跟恢复保持。完整工程2197/2197（同步适用2193/2193），465份冻结来源。第九修订洗手台03独立合同通过、连续12失败；本修订只重跑连续12，成绩与旧版分列。

深度V4前缘对正第八修订：完整工程2179/2179，新前缘对正接近合同0/2，原严格0/2、实用0/2。[完整报告](../classroom_scene/evaluations/kitchen20_v4_operable_20261112_v8/index.html)。

深度V4前缘对正第九修订：完整工程2186/2187，新前缘对正接近合同1/2，原严格0/2、实用1/2。[完整报告](../classroom_scene/evaluations/kitchen20_v4_operable_20261113_v9/index.html)。

深度V4前缘对正第十修订：完整工程2197/2197，新前缘对正接近合同1/1，原严格0/1、实用1/1。[完整报告](../classroom_scene/evaluations/kitchen20_v4_operable_20261113_v10/index.html)。

深度V4前缘对正第十修订：完整工程2197/2197，新前缘对正接近合同0/1，原严格0/1、实用0/1。[完整报告](../classroom_scene/evaluations/kitchen20_v4_operable_20261113_v10_repeat_01/index.html)。

深度V4前缘对正第十修订：完整工程2197/2197，新前缘对正接近合同1/1，原严格0/1、实用1/1。[完整报告](../classroom_scene/evaluations/kitchen20_v4_operable_20261113_v10_repeat_02/index.html)。

深度V4第十修订完整改造：465份冻结来源，同case12主轮及两次同源复测，新合同2/3，原实用2/3、严格0/3。主轮全检2197/2197，复测复用回执。[三次完整交互报告](../classroom_scene/evaluations/kitchen20_v4_operable_20261113_v10_stability/index.html)。实时与硬件未验收。

历史开发dev-v11：468份冻结来源、完整2213/2213工程检查；原case12实际运行195.3秒，终态v4_recovery_budget_exhausted，新合同0/1、原实用0/1、原严格0/1，失败记录保留。[完整报告](../classroom_scene/evaluations/kitchen20_v4_operable_20261113_v11/index.html)。

历史开发dev-v12：471份冻结来源、完整2224/2224工程检查；原case12实际运行133.0秒，终态nav3d_relocalization_failed，新合同0/1、原实用0/1、原严格0/1，失败记录保留。[完整报告](../classroom_scene/evaluations/kitchen20_v4_operable_20261113_v12/index.html)。

深度V4方向续接与定位交接第十一修订：完整工程2213/2213，新前缘对正接近合同0/1，原严格0/1、实用0/1。[完整报告](../classroom_scene/evaluations/kitchen20_v4_operable_20261113_v11/index.html)。

深度V4方向续接与定位交接第十二修订：完整工程2224/2224，新前缘对正接近合同0/1，原严格0/1、实用0/1。[完整报告](../classroom_scene/evaluations/kitchen20_v4_operable_20261113_v12/index.html)。

历史开发dev-v15：479份冻结来源，主轮完整2259/2259工程检查，两次同源复测复用回执；同一case12三次新合同2/3，原实用2/3、原严格0/3。旧失败及原评分保留。[三次完整报告](../classroom_scene/evaluations/kitchen20_v4_operable_20261113_v15_stability/index.html)。

深度V4方向续接与定位交接第十三修订：完整工程2235/2235，新前缘对正接近合同1/1，原严格0/1、实用1/1。[完整报告](../classroom_scene/evaluations/kitchen20_v4_operable_20261113_v13/index.html)。

深度V4方向续接与定位交接第十三修订：完整工程2235/2235，新前缘对正接近合同1/1，原严格0/1、实用1/1。[完整报告](../classroom_scene/evaluations/kitchen20_v4_operable_20261113_v13_repeat_02/index.html)。

深度V4方向续接与定位交接第十三修订：完整工程2235/2235，新前缘对正接近合同0/1，原严格0/1、实用0/1。[完整报告](../classroom_scene/evaluations/kitchen20_v4_operable_20261113_v13_repeat_01/index.html)。

深度V4第十三修订完整改造：474份冻结来源，同case12主轮及两次同源复测，新合同2/3，原实用2/3、严格0/3。主轮全检2235/2235，复测复用回执。[三次完整交互报告](../classroom_scene/evaluations/kitchen20_v4_operable_20261113_v13_stability/index.html)。实时与硬件未验收。

深度V4补看子目标保持第十四修订：完整工程2243/2243，新前缘对正接近合同0/1，原严格0/1、实用0/1。[完整报告](../classroom_scene/evaluations/kitchen20_v4_operable_20261113_v14/index.html)。

深度V4完整观测保持与深度交接第十五修订：完整工程2259/2259，新前缘对正接近合同1/1，原严格0/1、实用1/1。[完整报告](../classroom_scene/evaluations/kitchen20_v4_operable_20261113_v15/index.html)。

深度V4完整观测保持与深度交接第十五修订：完整工程2259/2259，新前缘对正接近合同0/1，原严格0/1、实用0/1。[完整报告](../classroom_scene/evaluations/kitchen20_v4_operable_20261113_v15_repeat_01/index.html)。

深度V4完整观测保持与深度交接第十五修订：完整工程2259/2259，新前缘对正接近合同1/1，原严格0/1、实用1/1。[完整报告](../classroom_scene/evaluations/kitchen20_v4_operable_20261113_v15_repeat_02/index.html)。

深度V4第十五修订完整改造：479份冻结来源，同case12主轮及两次同源复测，新合同2/3，原实用2/3、严格0/3。主轮全检2259/2259，复测复用回执。[三次完整交互报告](../classroom_scene/evaluations/kitchen20_v4_operable_20261113_v15_stability/index.html)。实时与硬件未验收。

深度V4进场联合朝向第十六修订：完整工程2268/2268，新前缘对正接近合同1/1，原严格0/1、实用1/1。[完整报告](../classroom_scene/evaluations/kitchen20_v4_operable_20261113_v16/index.html)。

深度V4进场联合朝向第十六修订：完整工程2268/2268，新前缘对正接近合同1/1，原严格0/1、实用1/1。[完整报告](../classroom_scene/evaluations/kitchen20_v4_operable_20261113_v16_repeat_01/index.html)。

深度V4进场联合朝向第十六修订：完整工程2268/2268，新前缘对正接近合同1/1，原严格0/1、实用1/1。[完整报告](../classroom_scene/evaluations/kitchen20_v4_operable_20261113_v16_repeat_02/index.html)。

深度V4第十六修订完整改造：482份冻结来源，同case12主轮及两次同源复测，新合同3/3，原实用3/3、严格0/3。主轮全检2268/2268，复测复用回执。[三次完整交互报告](../classroom_scene/evaluations/kitchen20_v4_operable_20261113_v16_stability/index.html)。实时与硬件未验收。
