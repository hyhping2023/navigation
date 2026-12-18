# 固定Femto三阶段导航：明确起点通行先验的独立实验

本实验基于 `rgbd-femto-dev-v1`，入口为 [run_three_stage_development.py](../scripts/run_three_stage_development.py)，原生仿真入口为 [launch_femto_three_stage.py](../scripts/launch_femto_three_stage.py)，配置为 [femto_three_stage_v1.json](../config/femto_three_stage_v1.json)。原 `rgbd-v1` 和雷达 `v8final` 的冻结源码、配置、成绩均保留，不用本实验结果改写历史。

## 用户明确授权的新条件

用户批准：“允许，单独登记新条件后执行导航。”[授权回执](../outputs/femto_three_stage_preflight_20261029_v1/authorization_receipt.json)与[提案](../outputs/femto_three_stage_preflight_20261029_v1/BOOTSTRAP_PROPOSAL.md)保留。

每段起点半径0.50 m、离地0.05–1.15 m区域，作为**可支持转动及有界起步通行的声明先验**。锚点不随机器人移动，不扩大半径，不写进相机自由地图；测得障碍否决。区域之外仍要实际RGB-D证据和完整制动检查。此前“仅可原地旋转”的实验条件保持独立，本轮增加了环境先验，不能将改善全归因于算法。

必要性例证：当前上身碰撞代理前沿X=0.095 m。前移1 cm会扫入点(0.105,0,0.60) m；固定相机在任意原地偏航下，该点最大光轴深度约0.106 m，低于0.25 m有效下限。只延长地图寿命不能为它取得观测来源。计算见[observability_audit.json](../outputs/femto_three_stage_preflight_20261029_v1/observability_audit.json)。

起点在设置／独立评估端验证；策略不读取GT位姿、场景网格、功能点坐标或逐帧出生证书。v4另以原生PhysX检查包含0.50 m圆的1×1 m正方体截面、0.05–1.15 m高度，四起点均无环境碰撞体。该QA只核对未变化的静态场景，不进入策略。连续切换在源点自主到达后还需通过位置区与实际空域QA，不能瞬移。

## 三阶段实际实现

1. **启动观测**：约45°分段、0.6 rad/s、停稳观察、RGB-D实测偏航累计；保留30 s启动预算。观察到目标几何时最多额外停留2 s，收集独立语义帧。不在阶段一平移或倒车。XY仍使用原地运动模型约束，不能解释为实机无打滑证明。
2. **探索与接近**：在SE(2)中选择前向／曲线／转向速度。未知目标时用实测通道的高度证据排序方向；已确认目标可在同一有效地图坐标系中保留最多60 s作为接近锚点。所有实际前缀及提前制动分支先认证，再选动作。允许最多两次已认证的小转动与0.8 s停稳重观测；不倒车。
3. **几何精调与停稳确认**：进入配置位置容差8 cm即先制动，停稳后交接；位置已满足时只调整朝向，不继续平移追逐停车点；新几何把停车点移出容差时退回接近阶段，不重置地图、起点锚点或任务预算。最终仍需当前目标与深度几何、多帧确认，以及位置、朝向、两次新停稳图像。视觉目标过期时只能按已确认锚点作认证重观测转向，不能用旧目标直接判成功。

第二、三阶段规划角速度上限0.4 rad/s，平移不超过0.15 m/s，精调不超过0.05 m/s。每条控制沿用0.2 s源时间租约、30 Hz执行与全部提前制动检查。三阶段不意味着三个阶段都已在每例通过，结果须单独统计。

## 地图与车体检查

相机仍是胸前中线名义光心(0.130,0,0.980) m，深度俯20°／RGB约14°；1280×720 RGB、512×512深度、光轴量程0.25–2.88 m。没有云台、第二相机或雷达，双臂固定保留。当前针孔、圆形有效区及双光心重合是假设，实机标定未完成。

地图保留5 cm体素与0.05–1.15 m高度。近期自由证据保留3 s；在声明静态教室中，重复至少两帧且30 s内、来源位姿预算仍合格的结构证据可继续使用。预算按已估计平移与转角累计，是名义质量模型，不保证真实定位误差小于2.5 cm。占据证据保留，定位失败停车，不刷新旧证据时间。

检查采用已登记的两个原生车体碰撞代理及4 cm余量。当前实际代理占据体积可豁免；包围盒空隙、余量和新扫入空间不自动豁免。细分查询使用约1.25 cm XY／2.5 cm Z体积；只对局部扫掠回查至少两帧原始深度，使用八角点投影的实际外接像素矩形、无效像素否决和测距误差。它不对未知空间插值，也不把先验填成自由格。该代理不是实机手臂／支架的完整碰撞认证，5 cm以下低矮障碍未纳入当前地图实验覆盖。

原整格方法采用额外正方形、向2次幂扩张的最小值池化，可能受投影外无效像素影响。细分精查减小这个保守范围；低层阻塞回查保留在[诊断](../outputs/femto_three_stage_preflight_20261029_v1/fine_audit.json)，不是新导航成绩。

## 定位与语义

阶段二、三用原生RGB特征关联有效原生深度，在局部实测平面上求特征射线交点，并用鲁棒SE(2)对应拟合位姿。ORB关联不足时用前后向光流，要求回查一致、当前深度有效、至少20个支持点、空间分布、残差和运动上限。RGB特征与光流都不足时，增加原生宽视场深度的完整SE(2)点到面配准，联合估计X、Y与偏航；检查三自由度法方程的最小特征值、支持比例、残差、参考年龄和运动上限。只有地板或单面墙时会退化拒绝，不将XY锁死。没有积分轮速或控制指令来代替定位。斜视地板的光轴深度梯度不再被简单当作断边；对应仍要通过局部平面和度量一致性检查。

SAM 3.1严格加载冻结1166个detector张量，当前帧提示包括冰箱、案板、洗手槽及简短支承面对象。案板通过桌体可见垂直面关联停车前沿，不能把水平案板顶面直接当作桌前沿。停车点沿支承面切向对齐已分类目标的实际深度位置。完整目标锚点与裁切观测的限制保留，不能声称近距离RGB能看全冰箱上部。

被拒绝的不兼容裁切候选不再清除此前已经确认的目标身份；保留旧身份时也保留旧时间和旧确认帧，不伪造新鲜观测。完整的新目标候选仍按原关联规则重建确认。v5已在案板案例进入第三阶段，但未完成朝向；后续修订须用新执行验证，不能把修复后的结果回填旧轮次。

原生仿真在同步推理期间暂停物理。本实验是闭环算法开发，不构成实机实时性或动态避障验收。数据反复使用开发起点，36任务全量协议和留出集尚未执行。各轮失败、原始评分、图像、指令、源码快照均保留。

## 运行

先启动 [serve_femto_three_stage_semantics.py](../scripts/serve_femto_three_stage_semantics.py) 服务同一新轮次目录，再在Isaac主机运行原生启动器。输出子目录必须不存在。

```bash
our_method/.venv/bin/python depth_method/scripts/run_three_stage_development.py \
  --mode prepare --output depth_method/run/three_stage_prepare_example

# Isaac主机示例；先保证对应轮次语义服务已运行
/tmp/kitchen-nav-tools/bin/python depth_method/scripts/launch_femto_three_stage.py \
  --output depth_method/outputs/new_three_stage_round/door_fridge \
  --cases depth_method/outputs/femto_clear_spin_cases_20261029_v1/setup_manifest.json \
  --case-id door_cold_start_01 --gpu 0 --speed .6 \
  --scope navigation --duration 120 --detector
```

stdin入口仍只允许原生RGB、深度、同步时间、全会话单调序号及执行端速度反馈；不接受GT地图或数值目标。硬件驱动与真实Femto标定未接入。

## 本轮证据入口

独立条件登记：[three_stage_experiment.json](../three_stage_experiment.json)。所有轮次输出为 `outputs/femto_three_stage_native_20261029_v*/`，每例保存当前帧模型请求／响应、RGB与原生深度、地图、原生轮式状态、原评分和源码快照。新一轮不会覆盖之前失败。

[逐条租约复核脚本](../scripts/replay_three_stage_leases.py)只按时间顺序读取历史相机深度、当时的RGB-D估计位姿和执行器反馈，重建3D证据后检查每条非零指令及全部提前制动分支。它不读取未来帧或GT位姿。PNG深度相对实时float有至多0.5 mm量化，复核拒绝必须保留。v6门口408帧、243条非零指令全部通过，见[回执](../outputs/femto_three_stage_preflight_20261029_v1/lease_replay_v6_door.json)；这不代替后续修订的导航执行。

v8的两段第三阶段录像在低纹理方向丢失参考。增加完整SE(2)深度配准后，按相同历史帧因果重放，案板271/271帧、连续任务首段279/279帧可跟踪，原为265/271与273/279；每段只在一个RGB关联缺失的时刻使用了深度配准。见[案板重放](../outputs/femto_three_stage_preflight_20261029_v1/depth_icp_replay_workarea_board.json)和[连续任务重放](../outputs/femto_three_stage_preflight_20261029_v1/depth_icp_replay_board_then_sink.json)。这是离线定位诊断，不是新的闭环导航成功。

## 已完成导航与更近停车结果

[主三例与两个附加短距测试报告](../outputs/femto_three_stage_review_20261029_v2/index.html)保留五段完整录像和实测地图。v9门口冰箱、操作区案板、案板→洗手槽主开发严格／实用均0/3，零碰撞，真实SAM调用229次。案板例进入第三阶段，但未满足最终朝向和新鲜目标确认；连续任务未完成案板源点确认，洗手槽段没有启动。v10附加朝向目标的短距测试为1/2，案板确认到达，洗手槽未得到掩码并停车。两种起点不合并评分。

用户随后指出案板停车太远。独立审计发现旧案板虽距旧参考点3.4 cm，车体前沿距桌边仍47.8 cm，符合旧45 cm停距但不满足用户新的接近要求。新建[12 cm目标实验](FEMTO_CLOSER_DOCKING.md)而不改写旧评分。原起点五次近距尝试中，最新v13实际停距34.8 cm，仍缺继续运动的车体空间证据；另一个新近场起点的独立精调停到12.4 cm并确认到达。不能用后者宣称原路线通过。

v1–v13共40次反复开发执行，2820次当前帧SAM调用、零碰撞，跨多轮源码和两种停车目标，不计算混合成功率；[全部近距视频](../outputs/femto_closer_board_review_20261029_v2/index.html)逐例注明条件。当前92项测试通过，原冻结版本不变。当前代码与原生执行快照一致性校验见[v13](../outputs/femto_three_stage_preflight_20261029_v1/validation_v13_close.json)，此前轮次只校验其各自冻结源码，不将后补修复归入旧执行。

因果租约及全部提前制动重放另通过v9三例、旧案板短距及新近场精调： [门口](../outputs/femto_three_stage_preflight_20261029_v1/lease_v9_door_fridge.json)、[案板](../outputs/femto_three_stage_preflight_20261029_v1/lease_v9_workarea_board.json)、[连续源段](../outputs/femto_three_stage_preflight_20261029_v1/lease_v9_board_then_sink.json)、[旧短距](../outputs/femto_three_stage_preflight_20261029_v1/lease_smoke_board.json)、[新近场](../outputs/femto_three_stage_preflight_20261029_v1/lease_close_nearfield.json)。每份回执明确其执行源码与归档深度量化条件，不表示实机认证或所有历史轮次已重放。
