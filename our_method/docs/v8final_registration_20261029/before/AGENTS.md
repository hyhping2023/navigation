# 工作区、雷达版最新版本与 WAM-Nav 实验归档

当前导航工程主线为 `our_method/` 的 v7.6 R16 SLAM＋RGB 语义方案，入口见 `README.md`。

## 雷达版最新版本（2026-10-28 用户确定）

- 当前确定的雷达版最新修订为 **`v7.6-r16-targeted-startup-observations-v15`**，仍属于 v7.6 R16 三阶段 C1 激光＋RGB 语义导航。后续提到“雷达版最新版本”“当前雷达版”或默认 SLAM 方案，均以此修订为准；版本登记见 [`our_method/final_selection.json`](our_method/final_selection.json)。
- 默认入口：[`our_method/config/method.json`](our_method/config/method.json)；版本配置：[`our_method/config/method_r16_startup_escape.json`](our_method/config/method_r16_startup_escape.json)，两者内容必须一致。`method_r16_final.json`、`method_v76_three_stage_r16.json` 及原十例／24例启动器属于历史基线，不能根据文件名中的 `final` 把它们当作当前最新版本。
- 当前说明与运行方法见 [`our_method/README.md`](our_method/README.md)；版本演进见 [`our_method/docs/V76_ITERATIONS.md`](our_method/docs/V76_ITERATIONS.md)。当前四例复测使用 `scripts/run_startup_reverse_retest.py` 并显式指定当前版本配置；历史基线重现需要对应报告的冻结源码，不能将当前源码的运行标为原 R16 未改。
- 最新冻结证据目录：`our_method/outputs/startup_information_20261028_v5/`。入口 [`index.html`](our_method/outputs/startup_information_20261028_v5/index.html) 包含8段新旧五画面视频，RGB／掩码、C1雷达、占据与规划、语义、实际与参考轨迹均在视频内。以该目录的 `manifest.json`、`completion_receipt.json`、`final_artifact_inventory.json`、`source_snapshot/` 为版本及结果凭证；后续文档整理不改写这些归档。

### 当前实现与安全边界

- 只有起点不能安全环视时才脱困：停稳读取真实C1观测，联合比较小角度补扫和有界前进／后退，搜索可环视位置；不得固定要求先前进再倒车。精细连接中断后保留旋转目标、用当前地图重新认证，制动前后按同一条已认证路线终点判断到位。
- 同一观测位原地停扫后，接收端模型平移未变、C1 XY变化≤2 cm且补扫动作数未变，才可续接已有真实环视覆盖；搬位或新增补扫重新累计。环视包含0.8 rad/s候选，受原1.0 rad/s执行上限与每条原生租约、全部提前刹停检查约束；不能把预测可见性写成自由地图。
- 30秒启动仿真上限、45 cm半径、60 cm总平移、20 cm倒车、6次补扫／1.6 rad、4次移动、2次倒车机动保持。第二、三阶段没有获得倒车权限。批处理／缓存仅复用同一张地图上的相同查询；搜索共享30秒软墙钟预算，不能称为硬实时保证。

### 当前结果与已知限制

- 最新版本仅对4个已查看旧起点各执行一次，4个Isaac Sim并行、无自动重试；**完整环视交接3/4，完整导航严格0/4、实用2/4、碰撞0/4**。476项测试通过，570条非零启动指令通过当前原生租约及全部提前刹停回放；126份运行源码与冻结证据一致。这些是开发回归，不能当作新留出集或新版本全量24例成绩。
- 112／049／009分别在28.9／18.7／14.4秒完成环视；112、009完整导航实用通过。049后续 `docking_route_blocked`，仍失败；009位置8.49 cm，略超严格8 cm阈值。旧对照严格1/4、实用1/4，本轮严格下降、实用上升，不能宣称完整导航无回归。
- 127仍启动失败。最终地图中后退1–3 cm的完整几何扫掠通过，正向小转动及原生前缀可行；后退5 cm缺车体自由证据，且4次移动与2次倒车机动已用完。不能继续简单解释为“后方完全无证据、当前位置完全不能转”。4次针对缺口动作未测到原固定阻塞缺口取得新证明，不能声称定向观测评分已解决补盲。
- 127完整搜索13→4次、累计搜索约175→18秒；旧对照3路、本轮4路，并行负载与感知时序影响墙钟比较。同步推理暂停物理，不代表实机实时控制。原24例严格7/24、实用15/24、零碰撞，专属于 `test_v76_r16_full24_20261027_v2` 原基线，禁止归给当前 v15。
- 后续实验使用新输出目录，保留本版本、历次失败、原评分、源码快照与内嵌视频；变更默认版本时同步更新 `final_selection.json`、两级README、本文件和迭代说明。末端研究控制器与WAM实验不因本次版本确定而并入当前雷达版。

## WAM-Nav 详细报告

- 总报告：[`reports/wam_nav_20261026/WAM_Nav_Experiment_Report.html`](reports/wam_nav_20261026/WAM_Nav_Experiment_Report.html)。覆盖基础适配、1000 条补录与训练、两轮 RGB 闭环、四轮雷达融合、倒退诊断和末端精调。
- 关键原始数值：`reports/wam_nav_20261026/evidence/curated_results.json`；原始结果、协议、轨迹、命令日志和源码快照：同目录 `structured_evidence.zip`。
- 历史 HTML／完整视频：`reports/wam_nav_20261026/history/`。文件映射及 SHA256：`archive_manifest.json`；清理回执：`cleanup_receipt.json`；空间统计：`disk_usage_before_after.json`；浏览器检查：`report_browser_validation.json`。
- 主报告可单文件离线打开；历史报告与压缩证据需保留整个归档目录。后续查看实验先查该总报告，不将清理后的旧 `outputs/` 当作实验未执行。

## 必须保持的解释边界

- 本地 WAM 使用冻结 DINOv2／SD1.5 VAE，导航模块最初本地初始化；没有加载作者导航策略 checkpoint，不能称为作者策略微调。
- 有效数据划分为 1149 train／原 27 val／原 24 test；新增 1000 条全部 train 是用户明确要求。与旧 val/test 存在 26 个空间 family 重叠，多轮旧案例仅是开发／回归证据。
- 导航有效执行汇总 45 次、严格成功 0；它们反复使用两组旧三例（共 6 个初始状态），且协议和模型不同，不能当作 45 个独立新任务。末端精调另有 12 次执行／3 个初始状态，几何伺服成功 1/3、学习 seed17／18 各 0/3。
- 雷达风险探针改善不等于避障或世界预测改善；同步仿真在推理时暂停物理，不代表实机墙钟实时控制。
- 当前证据支持优先完善 SLAM 交接、几何精调、恢复与自主停车，暂缓继续训练精调模型；这是工程优先级，不是证明学习方法无效。

## 清理后的资产与复现

- `wam_nav/wamnav/`、`scripts/`、`tests/`、`config/` 和原始 200＋1000 条录制保留。有效窗口导出、数据划分、原 R16 源码和其结果未清理。
- 关键研究 checkpoint／适配器迁入 `wam_nav/weights/experiments_20261026/`；原加载路径保留软链接，用于严格父权重链恢复。不要将这些软链接当作重复权重再次清理。
- 真实 train 访问状态和恢复录制保留在 `wam_nav/data/policy_visits_round2_train_v1/`、`recovery_round3_v1/`、`recovery_round4_v1/`；原路径兼容软链接保留。
- 逐帧原始评测渲染、复制 USD、重复训练状态和可重建的冻结特征缓存已清理。重训需重提取特征；不要假定历史报告生成器仍能直接读旧逐帧目录。
- 新实验使用新输出目录，保留既有评分与归档证据；重新计分或新增信息条件时明确标注，避免改写历史结论。
