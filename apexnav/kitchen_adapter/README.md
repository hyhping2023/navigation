# ApexNav → L1 厨房任务

上游仓库为 `https://github.com/Robotics-STAR-Lab/ApexNav`，基线提交
`049971b613fcd2554b034bd4a853d79cc1e61613`，迁移分支 `kitchen-l1-rgb`。
旧工程与历史结果位于相邻的 `../legacy_navigation/`，根目录兼容软链接保留录制快照和 USD 引用。

## 输入、动作与任务

策略进程只接收 640×480 RGB、目标类别、上一实际执行 token 和时间戳。
目标类别为 sink / stove / fridge / toaster / microwave。没有传感器深度、仿真位姿、完整地图、目标坐标或语义真值输入。
深度和相机位姿均在策略进程内由 RGB 估计；采用已知的相机内参与安装外参。

六动作版本 `differential_six_v1`：0 左转、1 右转、2 前进、3 后退、4 暂停、5 到达。
执行器继续使用 120 Hz 物理、30 Hz 轮速、10 Hz RGB/token；前后 ±0.18 m/s、转向 ±0.4 rad/s。
换轴和反向经过制动，禁止同时下发平移与转向。倒车要求已观察区域可通行。
低层实测速度只用于制动，不送入策略或规划器。

原版的 STOP、无前沿、卡住与到达分别处理。只有可靠目标、预测接近位姿、朝向及两次独立视觉确认均满足时输出 ARRIVE。
仿真评分保持位置 8 cm、朝向 0.12 rad、目标可见、停止稳定 0.6 秒及无接触/重叠；超时 120 秒。
预测目标接近位姿与专家评分锚点是两个不同量，`target_standoff_m` 仍是待训练/验证标定的初值。

## 已迁移的结构

- 保留原 C++ 占据/距离地图、目标及相似物语义融合、语义评分、前沿探索、A* 和 TSP。
- 增加同步 `GetPlan` 服务，避免一帧深度、位姿、目标点云混用不同时间的观测。
- 规划路径末端若进入未知区域，仅执行已确认可通行的前缀并继续观测；截断路径不能触发到达。
- 探索短路径在安全且尚未执行完时保持不变，防止刷新地图时不断反转转向；新障碍可使其失效，可靠目标可抢占。
- 深度接口显式使用米，修复原 Habitat 的 `[0,1]` 深度归一化假设；使用本批次相机 K 和完整安装外参（包括前向 13 cm 偏移）。
- 语义视野朝向取相机光轴在地面的投影，匹配 RGB 光学坐标，避免沿用 Habitat 欧拉角约定产生 90° 偏差。
- 用固定相机和有界扫描替换 Habitat 抬头/低头及固定两圈启动动作；用时间窗口统计实际进展。
- 目标检测使用 Transformers 官方 GroundingDINO 权重，分割使用原 MobileSAM，语义评分使用 BLIP-2 ITC。当前五类统一走 GroundingDINO；这项替换需与原版 YOLO/DINO 组合分别评估。
- 清除已知机器人自身脚印内的环境占据。转向扫描检查已知膨胀障碍；未知区域通过扫描获取信息，物理评分仍检查实际接触。
- 平移中心检查机器人半径膨胀图，前沿足迹只检查原始已观测自由区，避免重复膨胀半径及盲倒车。

## 环境与运行

从 `apexnav/` 执行。当前 `.venv` 使用 Python 3.12，并只读继承原 `train` 环境中的 PyTorch 2.7.1 / torchvision 0.22.1。
新增依赖安装在本目录；ROS Noetic 和 C++ 依赖使用独立 Docker 镜像 `navigation-apexnav:noetic-l1-v1`。
第三方源码版本记录在 `third_party_lock.json`，权重哈希在 `weights/manifest.json`、`weights/optional_manifest.json`。

```bash
/home/data/huangyehua/miniconda3/envs/train/bin/python -m venv --system-site-packages .venv
.venv/bin/python -m pip install -r kitchen_adapter/requirements.txt
.venv/bin/python -m kitchen_adapter.setup_assets
.venv/bin/python -m kitchen_adapter.setup_optional --droid --depth-pro
.venv/bin/python -m kitchen_adapter.setup_droid --cuda-home /usr/local/cuda-12.8 --arch 8.9
.venv/bin/python -m kitchen_adapter.manage build
.venv/bin/python -m kitchen_adapter.manage start-planner
.venv/bin/python -m kitchen_adapter.manage start-policy --gpu 0
cat kitchen_adapter/run/policy_ready.json
```

`start-policy` 返回进程记录，模型加载完成后才写入含当前 PID 的 `policy_ready.json`。
服务仅监听 `127.0.0.1:19543`；ROS 只在隔离容器的回环网络内运行，容器未发布网络端口。
日志在 `run/policy_server.log` 和规划容器的 `docker logs <container>` 中。
替换策略前使用 `manage stop-policy`，再 `start-policy --config <配置>`。
重新构建基础镜像使用 `manage build --rebuild-image`。

## 几何后端与验证状态

| 配置 | 几何后端 | 定位验证 |
| --- | --- | --- |
| `config/kitchen_l1.json`、`config/kitchen_l1_droid.json` | Depth Pro（使用相机焦距）＋DROID 因果前端，启动期 PnP | 当前默认；验证 RMSE 4.96 cm、P95 8.66 cm |
| `config/kitchen_l1_depthpro.json` | Depth Pro＋ORB/PnP | 对照后端；验证 RMSE 6.79 cm、P95 13.40 cm |
| `config/kitchen_l1_depthanything_diagnostic.json` | Depth Anything V2 Hypersim＋ORB/PnP | 保留尺度偏差诊断基线 |

首条完整验证轨迹为 `task_000002_a00`，341 帧。初始 Depth Anything/PnP 的位置 RMSE 0.469 m、终点误差 0.849 m；
更换为使用已知焦距的 Depth Pro 后，RMSE 0.068 m、终点误差 0.112 m、P95 0.134 m。
DROID 完成相同 341 帧因果验证后，RMSE 0.0496 m、终点误差 0.0797 m、P95 0.0866 m，因而设为迁移默认配置。
所有后端均只在推理后用真值评分，没有拟合旋转、平移或尺度。这是单条验证轨迹的定位诊断，尚不足以证明 8 cm 停靠精度或任务成功率。

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m kitchen_adapter.validate_models \
  --output kitchen_adapter/outputs/model_validation.json --frames 5
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m kitchen_adapter.validate_geometry \
  --output kitchen_adapter/outputs/geometry_validation.json
.venv/bin/python -m kitchen_adapter.replay --frames 20 \
  --output kitchen_adapter/outputs/policy_replay.json
```

专家相机回放的动作不会改变下一帧图像，仅用于诊断，不计闭环成功率。推理延迟按墙钟单独记录；当前仿真采用同步等待策略的模式。

DROID 环境需编译原生 CUDA 扩展；上面的 `setup_droid` 已在当前 Ubuntu 20.04 / CUDA 12.8 / 4090 上执行通过。
脚本在 glibc 2.31 系统上从源码编译 torch-scatter，避免 PyG 预编译轮子要求 glibc 2.32 的问题。单独补装命令：

```bash
.venv/bin/python -m kitchen_adapter.setup_optional --droid --depth-pro
.venv/bin/python -m kitchen_adapter.setup_droid --cuda-home /usr/local/cuda-12.8 --arch 8.9
```

DROID 仅使用当前及历史帧的在线前端，没有调用利用未来帧的离线 `terminate()`。
启动期用 PnP 建立观测，切换到 DROID 时清空并重建地图；其后仍需检查位姿优化对累计地图的一致性。

## Isaac 评测与轨迹导出

原批次的划分名为 `train`、`validation_same_layout`、`test_same_layout`，按原空间家族保留。
CLI 的 `val/test` 只是这些名称的别名。准备清单从实测物理轨迹冻结完整初始状态，包括轮关节与速度。
迁移短测之后，已按用户要求冻结当前模型与参数，启动完整 test 基线；实时状态见文末的完整测试记录。

```bash
.venv/bin/python -m kitchen_adapter.manage prepare-evaluation \
  --split val --limit 1 --max-seconds 20 \
  --output kitchen_adapter/outputs/isaac_smoke
```

待数据录制 `supervisor.json` 的 phase 为 complete 后，在 `ssh fyp` 的独立 Isaac 实例执行。
从策略服务器建立到 fyp 的 SSH 反向隧道：

```bash
ssh -N -R 127.0.0.1:19543:127.0.0.1:19543 fyp
```

在 fyp 中，以 `/tmp/kitchen-nav-tools/bin/python` 运行本目录模块：

```bash
cd /home/ubuntu/hyh/navigation/apexnav
/tmp/kitchen-nav-tools/bin/python -m kitchen_adapter.launch_isaac \
  --port 8231 --log kitchen_adapter/outputs/isaac_smoke/isaac.log
# 日志出现 app ready 后提交：
/tmp/kitchen-nav-tools/bin/python -m kitchen_adapter.manage submit-isaac \
  --evaluation /data2/share/huangyehua/navigation/apexnav/kitchen_adapter/outputs/isaac_smoke \
  --port 8231 --policy-port 19543
```

`submit-isaac` 会拒绝在录制尚未完成时提交；8231 应是独立实例，避免接入录制端口 8229。
`isaac_runtime.py` 只创建 RGB 观测及评分用语义产品；所有动作经真实轮速执行，不在运行中写机器人位姿。
评分状态与策略进程隔离，保存每帧请求、实际执行 token、120 Hz 状态、30 Hz 命令和参考轨迹比较。

```bash
.venv/bin/python -m kitchen_adapter.manage status --evaluation kitchen_adapter/outputs/isaac_smoke
.venv/bin/python -m kitchen_adapter.report --evaluation kitchen_adapter/outputs/isaac_smoke --videos
```

输出包括 `episodes/<id>/trajectory.npz`、`trajectory.csv`、`aligned_comparison.csv`、RGB PNG、
`front_rgb.mp4`、轨迹叠加图、逐条指标、汇总与提交文件哈希。中断片段归档后重跑，只有完整提交的轨迹计入结果。

最新迁移验证记录位于 `outputs/migration_20261019/`。合成接口测试、专家相机回放、短物理 smoke 和完整任务评测分别标注。

## 本次迁移验收（2026-10-19）

机器可读总记录：[migration_status.json](outputs/migration_20261019/migration_status.json)。
旧方案 92 个归档源文件内容未变；原 C++ 工作区及新服务编译通过，415 个源码与构建记录一致；16 项测试通过。
三种 RGB 几何后端已完成同一条验证轨迹的 341 帧因果回放，默认选取误差较低的 Depth Pro＋DROID。

在 fyp 上实际执行同一验证初始状态的 20 秒轮速闭环，结果位于
[`isaac_smoke_r3/`](outputs/migration_20261019/isaac_smoke_r3/)。
导出了 2,401 个 120 Hz 物理状态、601 个 30 Hz 控制记录、201 帧 RGB 和 MP4、CSV、NPZ、轨迹叠加图。
完整初始状态差异为零，无接触或重叠，所有命令的 v×ω 为零；视频全部解码通过，已查看首帧、中间帧和末帧。
修复前沿方向抖动与通行余量重复计入半径后，同一短测实际路径由 0.0148 m 增至 0.8655 m。

**短测仍为 timeout，不能视为导航成功。** 末端距评分锚点 0.0817 m，朝向误差 0.7002 rad，未发出 ARRIVE。
该短测只覆盖原专家轨迹时间的 58.8%；以上数据均为迁移短测结果，完整测试单独记录在下方。
下一步需在训练/验证集上标定目标接近位姿和最终朝向，并验证五类检测准确率及累计地图一致性。
实测策略延迟均值 0.303 s、P95 0.508 s，尚未满足墙钟 10 Hz；当前结果来自同步等待策略的仿真。

验收后已停止本次模型服务、规划容器和 SSH 隧道，Isaac 实例已退出，环境、源码、权重及全部结果保留。
按上面的 `start-planner` / `start-policy` 命令及 fyp 启动步骤可重新运行。

## 完整测试 run1（2026-10-19 启动）

输出目录：[`test_rgb_droid_20261019_run1/`](outputs/test_rgb_droid_20261019_run1/)。
**已于 2026-10-20 07:47（北京时间）完成全部 24 条，实际耗时约 9 小时 9 分。**
成功 0 条、超时 19 条、停止位置不符合要求 5 条；成功率 0%，平均 SPL 为 0，碰撞率 0%。
24 条视频和真实轨迹均已导出；提交文件哈希、初始状态一致性、动作互斥和首/中/末帧抽查已核对。
结果表明当前迁移版本尚未达到任务要求。

汇总见 [`summary.json`](outputs/test_rgb_droid_20261019_run1/summary.json)，
逐条指标见 [`per_episode_metrics.csv`](outputs/test_rgb_droid_20261019_run1/per_episode_metrics.csv)，
产物校验见 [`artifact_validation.json`](outputs/test_rgb_droid_20261019_run1/artifact_qa/artifact_validation.json)。

固定原 `test_same_layout` 的全部 24 条任务（fridge 2、toaster 9、sink 7、microwave 3、stove 3），每条上限 120 秒仿真时间。
沿用当前 Depth Pro＋DROID、五类检测及六动作参数，不在测试期间调整阈值。
每条记录一次试验；策略异常计为失败并保存错误信息，失败任务不重新挑选结果。

`full_test.py` 使用独立后台进程逐条执行，每条启动一个新的 fyp Isaac 实例，逐条保存轨迹并导出视频，最后汇总完整测试。
进程锁和提交文件支持恢复时跳过已完成的试验；所有未提交片段保留归档。
`supervisor.json` 是推荐的只读进度入口，`summary.json` 在全部完成前不提供完整成功率。

```bash
cat kitchen_adapter/outputs/test_rgb_droid_20261019_run1/supervisor.json
tail -f kitchen_adapter/outputs/test_rgb_droid_20261019_run1/supervisor.log
```

本轮已经完成，无需重复执行。以下命令仅在未完成的运行中用于恢复，完成后会跳过已有结果：

```bash
.venv/bin/python -m kitchen_adapter.full_test \
  --evaluation kitchen_adapter/outputs/test_rgb_droid_20261019_run1
```

每条结果位于 `episodes/<id>/`，含 `result.json`、`trajectory.csv`、`trajectory.npz`、
`observations.jsonl`、RGB PNG 和 `front_rgb.mp4`；汇总指标在 `per_episode_metrics.csv`、`summary.json`。
此前 20 秒仿真耗时约 273 秒；若所有剩余任务均跑满 120 秒，预计总实际时间约 11 小时，进度文件会更新预计完成时间。

## 可视化回放与失败诊断

完整测试的交互报告位于
[`index.html`](outputs/test_rgb_droid_20261019_run1/index.html)。
24 条原始 MP4、图表数据和 72 张关键帧热图均直接嵌入 HTML；单独复制此文件即可离线播放，无 CDN 或外部媒体依赖。
视频合计约 359 MiB，经 Base64 编码后单文件报告约 490 MiB；浏览器按当前任务解码，切换时释放上一条视频。
原始 CSV、JSONL 等附件下载链接仍需原结果目录，报告查看及媒体播放不依赖这些附件。
任务切换、视频时间轴、真实／专家／预测轨迹、原输出语义评分和动作原因支持联动。
逐条诊断见 [`ANALYSIS.md`](outputs/test_rgb_droid_20261019_run1/analysis_assets/ANALYSIS.md)，
统计表见 [`diagnostics.csv`](outputs/test_rgb_droid_20261019_run1/analysis_assets/diagnostics.csv)。

原始日志未保存像素掩码和完整语义地图：沿途热图只使用原输出的 BLIP-2 ITC 分数；像素热图是固定权重的离线关键帧复算，页面明确区分来源。
位置对齐只使用初始刚性变换，无全轨迹拟合。重建锁定终点与前进／倒车对齐模式均标为源码规则反推。
19 条超时的主要行为分组为：无路径后停滞 6、短航点停滞 4、原地振荡 4、平移受阻 2、转向受阻 2、锁定终点不一致 1。
5 条错停的定位漂移小于其停止位置误差，尚不能将失败单独归因于定位。

复现报告（只增加分析产物，不重跑或修改原测试）：

```bash
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 .venv/bin/python -m kitchen_adapter.replay_semantics \
  --evaluation kitchen_adapter/outputs/test_rgb_droid_20261019_run1
MPLCONFIGDIR=/tmp/navigation_report_matplotlib .venv/bin/python -m kitchen_adapter.analysis_report \
  --evaluation kitchen_adapter/outputs/test_rgb_droid_20261019_run1
```

离线关键帧复算会复用已生成记录；`semantic_replay/manifest.json` 保存其来源、RGB 哈希和模型权重记录。
单文件浏览器验收记录在 `analysis_assets/embedded_browser_validation.json`：将 HTML 单独复制到空目录，已验证全部 24 个原始 H.264 视频、72 张图片、拖动、播放联动、视频下载和窄屏布局；无外部资源请求或页面错误。
原目录版本的早期验收记录保留在 `analysis_assets/browser_validation.json`。
内嵌媒体清单及逐视频 SHA-256 在 `analysis_assets/embedded_media_manifest.json`。
`analysis_assets/embedded_media_validation.json` 记录从 HTML 解码的每条视频与原始文件逐字节一致。
无需重算诊断即可重新生成内嵌媒体 HTML：

```bash
.venv/bin/python -m kitchen_adapter.report_media \
  --evaluation kitchen_adapter/outputs/test_rgb_droid_20261019_run1
```

## 方案 A：控制稳定性与恢复（2026-10-20）

独立配置为 `config/kitchen_l1_scheme_a.json`（当前 `scheme_a_v3`），产物目录为 `outputs/scheme_a_20261020/`。
原完整测试的 38 个封存源码已按原 SHA-256 保存到该目录的 `baseline_sources/`，原结果和视频保留。

本版保持六动作、动作速度、制动、RGB 输入和原评分标准，增加以下行为：

- 路径段内保持前进／倒车选择；后方安全距离不足时暂停，不因距离波动反复改变期望朝向。
- 对 ±π 朝向边界保持转向方向，朝向进入／退出对齐采用不同门槛。
- C++ 规划器保持经过当前地图验证的剩余路径及版本；新障碍、明显目标变化、对应探索前沿失效和恢复请求可释放路径。
- 跟踪终点、终端朝向及到达确认使用同一规划终点；终点改变后重新积累独立视觉确认。
- 专用扫描单独计角度，正常路径／终端对齐不消耗扫描预算；只有执行过平移且估计位移足够时，才获取新位置的观察预算。持续对齐的恢复计时不受视觉位置抖动重置。
- 持续无路径、短航点、安全门控或无位移会触发有限次恢复：请求重规划、探索前沿重新选择、有界观察、通过安全检查的短距离后退。
- 重规划强制刷新同帧视觉感知；不清空地图来绕过障碍。无路径、无前沿和恢复耗尽均不能触发 ARRIVE。

每帧 `observations.jsonl` 新增 `controller_state` 和 `planner_state`，包括方向保持、航点、终点版本、
扫描角度、恢复阶段、请求次数和前后安全距离。每次规划的 400×400 占据／膨胀图、路径、预测位姿和前沿中心
保存为 `planner_snapshots/<session>/plan_*.npz`；地图轴序为 `(x,y)`，占据值 0 未知、1 自由、2 障碍。

验证命令：

```bash
.venv/bin/python -m pytest kitchen_adapter/tests -q
.venv/bin/python -m kitchen_adapter.manage build
.venv/bin/python -m kitchen_adapter.prepare_scheme_a_validation \
  --output kitchen_adapter/outputs/scheme_a_20261020/validation_sink_v3 --max-seconds 20 --categories sink
.venv/bin/python -m kitchen_adapter.full_test --validation \
  --evaluation kitchen_adapter/outputs/scheme_a_20261020/validation_sink_v3
```

每类选择原验证集中按 ID 排序的第一条，选择不依赖运行结果。按用户要求收敛到三次验收短测：
v2 sink、v2 stove，以及释放失效探索目标后重新执行的 v3 sink；每条最多 20 秒。
其他类别已取消，v2 的原冻结清单不改写，取消范围记录在 `validation_20s_v2/scope_change.json`。
短测及不同版本不能混合作为完整测试成功率；原完整测试与本版短测的任务集合和时长不同。
同初始状态的旧版 sink 20 秒短测保存在 `outputs/migration_20261019/isaac_smoke_r3/`，可单独作配对比较。
`validation_20s/` 保留首版完成的一条诊断结果；随后修复了视觉位置抖动误判进展的问题，版本更新为
`scheme_a_v2`。地图日志又确认旧探索目标已失效但仍保持路径，因此增加前沿有效性检查并更新为 v3。
这项释放规则使用实际 1s／2s 地图前沿记录做 C++ 回归，记录在 `frontier_retirement_regression.json`。
三次验收短测报告位于 [`方案 A HTML`](outputs/scheme_a_20261020/index.html)，原始指标位于
`outputs/scheme_a_20261020/validation_summary.json`；视频与轨迹图直接嵌入该 HTML。

本轮验收：36 项 Python 回归及实际地图记录的 C++ 前沿释放回归通过。三次 20 秒验收短测均超时、无碰撞，
初始化和动作轴互斥检查通过；日志中未发现同一路径段内的前进／倒车模式切换。
最终 v3 sink 的路径 0.512m、原地转动 12.19s、终点误差 0.710m；中间 v2 为 0.181m、17.36s、0.773m，
旧版相同初始状态及 20 秒时长为 0.865m、11.73s、0.082m。
控制机制回归通过，当前短测尚未证明整体导航性能提升；保持实验状态，未重跑完整 24 条测试集。
本次模型服务、规划容器和 fyp 专用 Isaac 实例均已停止，清理记录在 `cleanup_validation.json`。
