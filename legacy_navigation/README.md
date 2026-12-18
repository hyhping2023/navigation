# Lightwheel 厨房与 L1 Air 导入场景

已在本机 Isaac Sim 6.1.0-rc.26 中加载并验证。场景使用米、Z 向上。

## 四张 RTX 4090 训练入口（2026-10-18）

首版训练**目标类别条件化 RGB-D 循环行为克隆模型**：ImageNet ResNet18 提取 RGB 特征，
深度与有效值掩码由独立 CNN 编码，融合五类目标嵌入及上一时刻实际下发的速度指令，再由两层 GRU
输出线速度 `v`、角速度 `ω` 和停止概率。约 1,223 万参数；默认输入 224×224、连续 16 帧（10 Hz），
GRU 隐藏维度 256。RGB 主干学习率为其余参数的 0.1 倍；固定 BatchNorm 统计量。
该数据没有可部署的局部子目标字段，因此本轮以类别找物体导航为基线；原计划的地图子目标模型仍属后续路线。

直接从以下真实 `/data2` 路径读取，训练器不会复制或修改数据：

```text
/data2/share/huangyehua/Kitchen-FYP-Data/l1_navigation_rgbd_v1/training_exports/hybrid_random200_20261017_mp4_depth_v1
```

保持原家族切分：训练 143 条/47,031 帧，验证 22 条/6,982 帧，测试 24 条/7,596 帧。
训练入口检查提交标记、标签校验和、帧对齐和家族跨切分泄漏；预检实际解码 MP4 首尾帧并核对深度尺寸。
预检不重新哈希约 36 GiB 图像数组，完整导出完整性由原有 `training_export_validation.json` 记录。
真值位姿不进入模型；上一动作是指令历史，并非真实里程计。

实现与使用计划：

1. 先使用本轮 RGB-D＋GRU 行为克隆基线，验证训练与数据闭环；初始设为 50 epoch，以验证指标选择权重。
2. 四卡默认 ZeRO-2＋BF16，无 CPU/NVMe 参数卸载；每卡 8 个片段、累积 2 次，有效批量 64，约 90 次更新/epoch。
3. 同一入口提供 DDP 对照。该基线主要占用视觉激活显存，ZeRO-2 节约优化器和梯度显存；吞吐优劣需四卡实测。
4. 后续将策略接入同一物理场景闭环，用未参与训练的全部计划测试任务统计成功率、碰撞和超时，再补采困难状态。
   当前离线测试只包含专家成功的 24 条轨迹，不等于全部计划测试任务；同布局验证也不代表跨场景泛化。

| 文件 | 用途 |
| --- | --- |
| `scripts/setup_navigation_training.sh` | 创建独立 Python 3.12 环境，安装 CUDA 12.8 PyTorch 与固定版本训练依赖 |
| `scripts/launch_navigation_training.py` | 默认四进程 torchrun；支持预检、命令预览和卡数检查 |
| `scripts/train_navigation.py`、`training/train.py` | ZeRO-2/DDP、梯度累积、验证、日志与续训 |
| `training/data.py` | MP4/NPY 片段加载、家族切分校验、固定增强种子与无重复验证分片 |
| `training/model.py`、`training/objective.py` | RGB-D GRU、归一化动作损失与稀疏停止监督 |
| `training/runtime.py`、`training/inference.py` | 全 rank 检查点、FP32 策略导出及可重置的逐帧记忆接口 |
| `scripts/evaluate_navigation.py` | 独立加载导出策略，进行保留集离线评测 |
| `config/navigation_rgbd_gru.json`、`config/deepspeed_zero2.json` | 模型、训练超参数与 ZeRO-2 配置 |
| `tests/test_navigation_training.py`、`tests/check_navigation_distributed.py` | 数值、解码、切分与四进程中途续训回归 |

在能看到四张卡的容器外环境执行；工程实际位于 `/data2/share/huangyehua/navigation`：

可用以下入口在后台安装依赖、预检并启动正式训练；保留默认的四卡 ZeRO-2、BF16、50 epoch 和有效批量 64：

```bash
cd /data2/share/huangyehua/navigation
bash scripts/start_navigation_training.sh
```

需要 Python 3.12；可通过 `PYTHON_BIN` 指定其路径，通过 `CUDA_VISIBLE_DEVICES` 指定四张卡。
已有 conda `train` 环境时可直接使用该环境：

```bash
conda activate train
bash scripts/start_navigation_training.sh --python "$(command -v python)"
```

`--python` 不创建额外 venv，需先在该环境安装下文固定版本的训练依赖。
启动器打印日志路径和 PID，保存在 `outputs/training_logs/`，训练指标写入运行目录的 `metrics.jsonl`。
启动器进入后台后先安装缺失的环境并预检，实际开训以日志中的 `start`/`train` 事件为准。
恢复默认运行使用 `bash scripts/start_navigation_training.sh --resume`；新运行可指定 `--run-dir PATH`。
当前执行环境不能访问 NVIDIA 设备时会直接退出，不创建训练进程。

若需手动逐步执行：

```bash
cd /data2/share/huangyehua/navigation
bash scripts/setup_navigation_training.sh
.venv-train/bin/python scripts/launch_navigation_training.py --preflight
CUDA_VISIBLE_DEVICES=0,1,2,3 .venv-train/bin/python scripts/launch_navigation_training.py \
  --nproc-per-node 4 --strategy zero2 \
  --run-dir /data2/share/huangyehua/navigation/outputs/training/rgbd_gru_zero2_run1
```

`--data-root` 可显式替换为另一个兼容导出路径；默认就是上述 `/data2` 目录。
安装器固定 PyTorch 2.7.1＋torchvision 0.22.1（cu128）、DeepSpeed 0.19.7、Decord 0.6.0，
与 Isaac 录制环境独立。首次正式训练由 rank 0 下载 ImageNet 权重后共享缓存；离线测试可用 `--no-pretrained`。
上游 Decord 的 py3 wheel 内部 WHEEL 标签写为 cp36，因此部分 pip 版本会单独报告平台标签警告；
预检只在实际视频解码通过后接受这一条已知警告，其他依赖冲突仍会失败。

先试运行有限步数可增加 `--max-steps 20`；命令预览可用 `--dry-run`。
切换 DDP 用 `--strategy ddp` 并指定新的运行目录。
显存不足可用 `--override micro_batch_size=4 --override gradient_accumulation_steps=4` 保持有效批量 64；
数据加载进程默认每卡 4 个，可通过 `--override num_workers=8` 调整并比较日志吞吐。
`input_frames_per_second` 仅统计训练更新，不包含验证和检查点时间，也包含用于上下文的帧。

恢复同一运行时保留原超参数、数据和卡数，并追加：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 .venv-train/bin/python scripts/launch_navigation_training.py \
  --nproc-per-node 4 --strategy zero2 \
  --run-dir /data2/share/huangyehua/navigation/outputs/training/rgbd_gru_zero2_run1 \
  --resume latest
```

每 100 次优化更新及每次验证保存检查点；默认训练尾部不足一个完整累积批量的片段丢弃，数量记录在日志中，
每 epoch 重新打乱。检查点保存下一个 epoch/更新位置、优化器、调度器、各 rank 随机状态和数据指纹，支持中途续训。
`--max-steps` 指累计优化步数；短测后继续时移除或提高此值。
ZeRO-2 必须由全部 rank 保存/加载各自分片；本实现等待全部 rank 完成后发布 `latest.json`。
异常中断恢复到最近已提交检查点。检查点随训练保留，应按实际 epoch 数预留磁盘空间。

运行目录中 `policy_latest.pt` 与 `policy_best.pt` 为独立 FP32 模型与预处理配置，单卡/CPU 推理不依赖 DeepSpeed；
`PolicyRunner.step()` 接收 RGB、毫米深度、上一指令和类别 ID，在每帧之间保留 GRU 状态，任务开始或目标改变时调用 `reset()`。
该接口输出模型建议速度，物理闭环控制与安全限速接入仍待实现。

```bash
.venv-train/bin/python scripts/evaluate_navigation.py \
  --policy outputs/training/rgbd_gru_zero2_run1/policy_best.pt \
  --split test_same_layout --output outputs/training/rgbd_gru_zero2_run1/test_metrics.json
```

动作监督使用归一化 Smooth L1；停止正例按训练集统计加权，上限 200，避免使用验证/测试分布。
验证按原始帧计数一次，并报告 `v`/`ω` MAE 与停止 precision/recall/F1。
选模分数为 `0.5×(vMAE/0.18＋ωMAE/0.6)＋0.2×(1−stopF1)`，越低越好。
验证是窗口内使用历史专家指令的离线评测；成功率必须通过后续仿真/真实环境闭环测量。

10 项训练回归、四进程 CPU Gloo 中途续训、单张 4090 的 ZeRO-2/BF16 与 DDP/BF16 短测均通过。
四进程续训最大参数误差为 `1.49×10⁻⁸`；默认 224 分辨率、每卡批量 8 的真实数据测试完成两次更新（含恢复），
每次验证完整计入 6,982 帧，并成功导出独立 FP32 权重。
训练阶段 PyTorch 已分配显存峰值约 2.06 GiB，不包括 Isaac、CUDA 上下文和保留未分配内存；这不是四卡吞吐测试。
GRU 在 DDP 下使用 FP32 递归计算，在 ZeRO BF16 验证下使用原生 PyTorch 递归路径，以兼容当前混合精度环境。
训练脚本验收结果见 `outputs/training_validation/rgbd_gru_20261018/validation_summary.json`。
上述实现验收报告保留短测时的状态。50 epoch 正式训练已于 2026-10-18 20:25（Asia/Shanghai）
在宿主机新建的 conda `train` 环境启动，使用 GPU 0–3、ZeRO-2/BF16 和有效批量 64。
四卡 BF16/NCCL all-reduce、真实数据预检、首轮 6,982 帧验证、四 rank 检查点保存和 FP32 权重导出均已通过。
运行目录为 `outputs/training/rgbd_gru_zero2_run1/`，进度见其中的 `metrics.jsonl`；
启动记录见 `outputs/training_validation/rgbd_gru_launch_20261018/launch_summary.json`。
后台运行日志为 `outputs/training_logs/rgbd_gru_zero2_run1-ada5e954655b-20261018_202518.log`。
此次运行需要恢复时，保留同样四张卡及原配置：

```bash
conda activate train
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3 \
  bash scripts/start_navigation_training.sh --python "$(command -v python)" --resume
```


## 学习策略闭环测试（2026-10-18）

`scripts/evaluate_navigation_sim.py` 提供独立的测试集准备、Isaac 调度、状态查看、产物校验和轨迹导出入口。
当前正式运行目录为 `outputs/evaluation/rgbd_gru_test_20261018/`；结果以该目录的 `summary.json` 为准，
图表和视频打包进度见 `report_status.json`。`rgbd_gru_test_smoke_20261018` 是 1 秒链路测试，排除在正式成绩之外。

测试清单严格读取训练导出的 24 条 `test_same_layout`，不重新采样起点，也不根据测试结果调整模型或停止阈值。
冻结的 `policy_best.pt` 来自训练第 4,320 步；保留场景、源物理轨迹和评测代码的 SHA256 与代码快照。
每条任务恢复专家物理轨迹首帧的实际位置、四元数、线/角速度及轮关节位置/速度，
位置误差须小于 10 微米、角度误差须小于 0.0001 rad，才允许开始计时。
初始化后不再写机器人位姿，轨迹来自 PhysX 轮驱动下实际测得的状态。

模型仅使用实时 RGB-D、目标类别和上一条实际下发指令；GRU 只在任务开始时重置。
仿真为 120 Hz，轮速控制为 30 Hz，策略和 RGB-D 为 10 Hz；
使用原采集的 2560×1920 RGB 空间重建、640×480 光轴深度、4 spp / 8 子帧配置。
Isaac 和固定 PyTorch 推理环境通过本机私有 Unix socket 通信，避免修改 Isaac 的 Python 依赖。
模型触发停止后锁存零速并模拟 0.6 秒；没有碰撞、目标位置误差不超过 0.08 m、
朝向误差不超过 0.12 rad、目标在 320×240 语义图中至少 25 像素且实际车速已稳定，才算成功。
没有模型停止则最多运行原定 120 秒；碰撞、非目标处停止、超时等失败轨迹均保留。
真值目标和静态地图只用于评分与碰撞判定，不用于给模型规划或修正方向。

复现时先在训练宿主机准备一个新的输出目录：

```bash
conda activate train
python -m pip install -r config/navigation_evaluation_requirements.txt
python scripts/evaluate_navigation_sim.py prepare \
  --output outputs/evaluation/rgbd_gru_test_new
```

再通过 `ssh fyp` 操作 `/home/ubuntu/isaacsim`，启动专用无窗口进程（端口只绑定 loopback）：

```bash
ssh fyp 'python3 /data2/share/huangyehua/navigation/scripts/launch_navigation_sim.py \
  --log /data2/share/huangyehua/navigation/outputs/evaluation_logs/isaac_test_new.log'
# 等日志出现 app ready 后提交闭环任务。
ssh fyp '/tmp/navigation-train-tools/bin/python \
  /data2/share/huangyehua/navigation/scripts/evaluate_navigation_sim.py run \
  --evaluation /data2/share/huangyehua/navigation/outputs/evaluation/rgbd_gru_test_new --quit-app'
```

`run` 复用已有本机 Isaac Python 控制接口；默认 8226 端口可通过 `--port` 改变。
重新调用 `run` 会跳过已提交任务，未提交的中断目录移至 `interrupted/` 后从原始初始化重做；
它不会重试已经提交的模型失败任务。输出目录中的 `STOP` 文件会请求保存现场并停止。
默认推理解释器为 fyp 已验证的 `/tmp/navigation-train-tools/bin/python`，可通过 `--policy-python` 指定其他兼容环境。

```bash
python scripts/evaluate_navigation_sim.py status --evaluation outputs/evaluation/rgbd_gru_test_new
python scripts/watch_navigation_sim_evaluation.py --evaluation outputs/evaluation/rgbd_gru_test_new
# 或在仿真完成后手动校验与生成图表、视频：
python scripts/evaluate_navigation_sim.py verify --evaluation outputs/evaluation/rgbd_gru_test_new
python scripts/evaluate_navigation_sim.py report --evaluation outputs/evaluation/rgbd_gru_test_new --plots --videos
```

每条任务输出 `trajectory.npz` / `trajectory.csv`（120 Hz 实测状态与指令）、
`aligned_comparison.csv`（相同仿真时间的专家/策略误差）、RGB-D PNG、策略概率日志、结果与提交标记。
`expert/` 保留同一初始化的原始专家物理轨迹；`plots/` 包含逐条和全部轨迹对照图，
`front_rgb.mp4` 使用 10 Hz 仿真时间编码。`evaluation_results.tar.gz` 汇集轨迹、图表、视频与源代码快照；
原始 PNG 和模型权重留在原目录中，不重复装入压缩包。
共同时间 ADE 同时报告参考轨迹时间覆盖率，避免早停的短前缀被误读为整条导航表现良好。
该测试只有同一厨房内的 24 条专家成功导出，不等同于原计划全部测试任务或未见场景泛化。

现有 `scripts/evaluate_navigation.py` 仍用于窗口内离线动作误差；
`scripts/evaluate_navigation_streaming.py --evaluation <目录>` 另行检查整条专家观测上的 GRU 连续推理。
这些离线分数与实际闭环成功率分别报告。

排查原地打转时，可在同一组专家 RGB-D 上对比专家历史指令、模型自身历史指令和全零历史指令：

```bash
python scripts/diagnose_navigation_feedback.py \
  --evaluation outputs/evaluation/rgbd_gru_test_20261018 \
  --case task_000011_a00 --case task_000023_a00 --case task_000028_a00 --frames 100
```

结果写入 `diagnostics/feedback_replay.json` 和逐帧 CSV。该诊断固定相机画面，只有历史指令输入不同；
预测动作不会改变下一帧画面，因此它只用于定位历史指令敏感性，不能当作物理闭环成功率，
也不用于选择模型或调整正式测试协议。`diagnostics/physical_spinning.json` 和
`task_000011_a00_spinning.png` 另外保存前三条已完成物理轨迹的打转统计与速度对照，属于中途诊断快照。

## 纯 RGB 六动作重录（2026-10-19，已启动）

按双轮差速底盘移除左移、右移，正式批次为
`/home/ubuntu/data/l1_navigation_rgbd_v1/batches/discrete6_random200_20261019_rgb_v1`。
入口为 `scripts/discrete_navigation_collection.py`，配置为 `config/discrete_collection.json`。
200 条主任务的起点、朝向随机，五类目标各 40 条；主任务近／中／远分别 40／80／80。
另准备 200 条同类别替补候选，最多两次物理尝试，失败记录保留，达到 200 条合格轨迹后停止。
训练／验证／测试按原空间家族固定划分，补录后的最终分布以已提交记录为准。
`random_initializations.png` 展示本批次的实际 200 个主任务初始位姿。

动作版本为 `differential_six_v1`，ID 连续且固定：

| ID | token | 动作 |
| --- | --- | --- |
| 0 | TURN_LEFT | 左转 |
| 1 | TURN_RIGHT | 右转 |
| 2 | FORWARD | 前进 |
| 3 | BACKWARD | 后退 |
| 4 | PAUSE | 暂停／制动 |
| 5 | ARRIVE | 到达终点 |

原八动作试录保留为历史验证数据，排除在正式训练数据之外；新入口拒绝用旧标签版本启动。
物理步进 120 Hz，电机控制及加减速限制 30 Hz；token 决策和 RGB 同为 10 Hz。
转向和平移分段执行，换轴先制动并等待实测残余速度降低；不下发混合 v、ω 指令。
前进／后退目标速度 ±0.18 m/s，左右转 ±0.4 rad/s，通常保持至少 0.2 秒，
允许必要制动和终止提前中断；实际位移、转角和机械漂移均保存在物理轨迹中。

只导出 RGB，学习输入为 RGB、目标类别和上一 token。
专家使用静态安全地图、实测位姿和仿真语义可见性，不使用深度，目标确认前不使用隐藏目标坐标。
沿用 2560×1920、4 spp、8 子帧、原滤波重建为 640×480、10 Hz、PNG 压缩等级 6。
MP4 与原训练导出一致：H.264 High / Level 3.1、CRF 16、固定 GOP 16、无 B 帧、
BT.709 颜色转换、有限色阶、时间基 1/10000。
先用轮速目标物理执行，再按实测位姿回放生成图像；回放不计作新试验。
沿用位置／朝向误差、目标可见、稳定停止、无障碍接触及重叠的物理验收标准。

输出包含 `trajectory.npz`、30 Hz `actions.jsonl`、10 Hz `labels.npz`、`frames.jsonl`、
RGB PNG、`rgb.mp4`、质检和哈希。初始上一 token 为 PAUSE=4，成功最后一帧为 ARRIVE=5，
终止状态精确落在 10 Hz 图像时钟上。
写入先使用 fyp 本地 SSD，按条校验后提交到共享数据目录；图像每 16 帧保留续录检查点。

`supervise_discrete_navigation.py` 在后台管理独立 Isaac 实例和批次独占锁。
意外退出时保留已提交数据，最多自动重启五次并续录；确定性的质检或配置错误会记录报告后退出。
`supervisor.json` 包含物理通过数、已导出数、各动作计数、当前任务、进程和渲染阶段 ETA。
正式启动和验证记录保存在 `outputs/recording_validation/discrete6_20261019/`。

在 fyp 查询、停止或恢复：

```bash
cd /home/ubuntu/hyh/navigation
/tmp/kitchen-nav-tools/bin/python scripts/discrete_navigation_collection.py status \
  --batch /home/ubuntu/data/l1_navigation_rgbd_v1/batches/discrete6_random200_20261019_rgb_v1

# 在物理或图像检查点停止并保留数据
touch /home/ubuntu/data/l1_navigation_rgbd_v1/batches/discrete6_random200_20261019_rgb_v1/STOP

# 明确恢复已停止批次时，先移除该批次 STOP，再启动其冻结版本看护入口
/tmp/kitchen-nav-tools/bin/python \
  /home/ubuntu/data/l1_navigation_rgbd_v1/batches/discrete6_random200_20261019_rgb_v1/runtime_snapshot/supervise_discrete_navigation.py \
  --batch /home/ubuntu/data/l1_navigation_rgbd_v1/batches/discrete6_random200_20261019_rgb_v1 \
  --port 8229 --detach
```

旧 RGB-D 模型测试切换前保留了 9 条已提交结果和当前任务的实测轨迹快照；
`outputs/evaluation/rgbd_gru_test_20261018/recording_handoff.json` 记录了可恢复状态。

## 200 个随机任务录制（2026-10-18，已完成）

已完成批次 `/home/ubuntu/data/l1_navigation_rgbd_v1/batches/hybrid_random200_20261017`：200 个任务、189 条合格轨迹、61,609 帧 RGB-D；另 11 个任务重试后仍未找到目标。
原运行入口为 `batch_navigation.py launch --phase all --limit 200`。
起点和朝向随机，五类目标各 40 个任务并随机打乱顺序；目标物体位置沿用当前厨房。
任务包含近距离 40 条、中距离 80 条、远距离 80 条。
先用两个环境执行物理采集和质检，再由单环境自动导出 10 Hz、640×480 RGB-D。
失败尝试独立记录并按配置有限重试，最终有效数量以质检为准。

[实时进度](/home/ubuntu/data/l1_navigation_rgbd_v1/batches/hybrid_random200_20261017/live_status.json)
运行期间每约 10 秒更新；现在保留最终完成状态，包含合格任务数、失败原因和图像导出计数；
[批次入口](/home/ubuntu/data/l1_navigation_rgbd_v1/manifests/latest_active_batch.json) 保存路径与查询命令。

启动前的单任务验证完成 136 组 10 Hz RGB-D，PNG 完整性、物理位姿对齐和学习输入字段检查通过。
受控停止后续录保留原有前帧；完整序列再次续录时新增图像数为 0、物理尝试没有增加。
已复验匿名及文件场景恢复；原 RGB-D 场景、相机、暂停状态和前墙均正确恢复，组合错误为零。
验证记录见批次 `startup_validation.json`，验证样例排除在正式 200 任务之外。

## MP4 与深度数组训练导出（2026-10-18）

正式源批次的 PNG 已完成；独立训练副本保存在
`/home/ubuntu/data/l1_navigation_rgbd_v1/training_exports/hybrid_random200_20261017_mp4_depth_v1/`。
已完成全部 189 条、61,609 帧；8 项回归、全文件校验和独立元数据审计通过。
最终验收见该目录的 `training_export_validation.json`，完整索引为 `index.json`。
本次为离线转换，原 PNG、物理轨迹和冻结录制器均保留。每条轨迹独立提交，可中断后复用已核验结果。

| 内容 | 格式与用途 |
| --- | --- |
| `episodes/<id>/rgb.mp4` | H.264 High / avc1、Level 3.1、8 位 yuv420p、10 Hz、CRF 16、veryfast；GOP 16、无 B 帧、BT.709、有 faststart 索引 |
| `episodes/<id>/depth.npy` | `[T,480,640]`、小端 uint16 毫米深度，0 为无效值；支持 `np.load(..., mmap_mode="r")` |
| `samples.jsonl` | 保留动作、类别、停止与仿真时间；增加视频及深度帧索引，路径指向同轨迹的 MP4/NPY |
| `privileged_frames.jsonl` | 保留物理步与真值位姿用于监督及评测，读取器不向模型暴露这些字段 |
| `calibration.json`、`episode.json` | 标定、轨迹来源及用途信息 |
| `validation.json`、`complete.json` | 全帧校验、图像误差、目的端文件摘要和提交标记 |
| `index.json` | 相对路径索引，保留原有轨迹家族切分，支持复制到容器外 |

深度逐值无损；RGB 为有损训练副本，不能声称与原 PNG 像素相同。
每条轨迹独立以 PyAV 完整解码并核对 PTS，再以 Decord 完整解码、乱序及重复索引复核。
RGB 整轨迹 PSNR 至少 32 dB、平均绝对误差不超过 3/255，实际数值保存在验收记录中。
共享盘在 `.incoming` 完成文件同步与 SHA-256 校验后，再原子提交到 `episodes/`。

转换前比较 4/8/16/32/64 进程，每个编码器 2 线程，滤镜和解码器各 1 线程；
耗时包括 PNG 读取、编码、完整质检和 NFS 校验提交。基准结果见 `concurrency_benchmark.json`。
基准只扫一轮且包含进程启动，文件系统缓存未清空；该结果不能作为多卡或冷缓存的线性扩展承诺。
测速视频和数组完成后回收，仅保留报告，正式训练索引排除这些样例。

`--keep-local` 另外保留 `/home/ubuntu/navigation_spool/training_export_hybrid_random200_v1/cache/`，
可直接作为读取器根目录；其中深度原始数组约 35.3 GiB，比压缩 PNG 更大，但减少逐帧文件操作。
Decord 0.6.0 CPU 与 PyAV 是实际测试后端；CUDA/NVDEC 版 Decord 需在目标训练环境单独配置和验收。

在 navigation 工程中可安装独立 Python 3.12 环境，避免修改 Isaac 的依赖：

```bash
python3.12 -m venv .venv-export
.venv-export/bin/pip install -r config/training_export_requirements.txt
.venv-export/bin/python scripts/export_navigation_training.py convert \
  --batch /home/ubuntu/data/l1_navigation_rgbd_v1/batches/hybrid_random200_20261017 \
  --output /home/ubuntu/data/l1_navigation_rgbd_v1/training_exports/hybrid_random200_20261017_mp4_depth_v1 \
  --spool /home/ubuntu/navigation_spool/training_export_hybrid_random200_v1 \
  --workers 64 --keep-local
```

本机实际选择 64 个转换进程、每个编码器 2 线程；全量转换耗时 400.49 秒，约 153.84 帧对/秒，另计选型与独立复核。
`scripts/navigation_training_dataset.py` 的 `NavigationClipReader.read_clip()` 使用一次 Decord `get_batch()`
读取连续片段，再按相同索引读取深度及动作；每个 DataLoader 进程独立持有有界解码器缓存。
`scripts/benchmark_navigation_training_io.py` 比较原 PNG、NFS 视频/数组和 SSD 副本的相同 16 帧片段。

实测 4/8/16/32/64 并发的端到端选型吞吐分别约为 53.0、76.0、100.2、102.9、109.7 帧对/秒。
全部 18,926,284,800 个深度像素与源数据一致，Decord 和 PyAV 全帧 RGB 解码差异为 0。
有损 RGB 的整轨迹 PSNR 范围 38.92–41.47 dB，平均绝对误差约 1.87/255；原 PNG 保留。
训练读取的图像/数组文件数从 123,218 个降为 378 个；RGB MP4 共约 1.21 GiB，深度 NPY 共约 35.25 GiB。

8 个加载进程、相同 128 个 16 帧片段、正反顺序各一轮的中位读取结果如下：

| 读取方式 | 帧/秒 | 相对 PNG |
| --- | --- | --- |
| NFS 原 PNG | 333.2 | 1.00× |
| NFS MP4 + NPY | 834.7 | 2.50× |
| SSD MP4 + NPY | 964.4 | 2.89× |

此测量包含进程/解码器启动和深度哈希，未清空文件系统缓存，不含模型计算；不能据此推算完整训练等比例加速。
[最终验收报告](/home/ubuntu/data/l1_navigation_rgbd_v1/training_exports/hybrid_random200_20261017_mp4_depth_v1/training_export_validation.json)
与 `consistency_audit.json`、`loader_benchmark.json` 保存在训练副本根目录。

## RGB-D 异步保存（2026-10-18，已实现并通过验收）

新准备的批次默认启用 `config/bulk_collection.json` 中的 `io.mode=async_ssd`。
渲染端复制独占的 RGB/深度数组及标签后继续下一帧，后台重建、编码并写本地 NVMe，
独立进程将质检通过的轨迹复制到 NFS 临时目录，核对哈希后原子提交到 `renders/`。
最终数据仍保存在 `/home/ubuntu/data/l1_navigation_rgbd_v1/batches/<batch_id>/`。
该 200 任务曾从验证检查点恢复，现已完成；全程继续使用自己的原冻结版本。

| 配置 | 当前默认 |
| --- | --- |
| 渲染并发与观测 | 1 路；10 Hz 仿真观测；RGB 内部 2560×1920、输出 640×480，深度原生 640×480 |
| 原始内存缓冲 | 最多 32 个在途帧包，队列和工作线程共用 1 GiB 字节额度；Kit 本体和历史元数据不计入此原始数组额度 |
| 编码/本地写入 | 4 个专用线程；保留原有空间滤波、8 子帧、4 samples/pixel 与 PNG 压缩级别 6 |
| 深度协议 | uint16 毫米 PNG，0 表示无效，量程 0.2–8 m |
| SSD 暂存 | `/home/ubuntu/navigation_spool/<batch_id>.<manifest_sha12>/`；可配置 `io.spool_root` |
| SSD 背压 | 128 GiB 暂停、降至 96 GiB 恢复；保留至少 80 GiB 磁盘余量 |
| 持久检查点 | 每最多 16 帧或 2 秒；先同步图像和目录，再提交本地 SQLite FULL/WAL 事务 |
| 正式完成条件 | NFS 文件哈希全部匹配并提交 `complete.json`，随后才允许回收 SSD 图像 |

`status` 分开报告采集、本地持久化、在途缓冲和共享盘归档，原有 `rendered_*` 计数仍只统计正式提交。
`stop` 对异步批次先写本地控制文件，再排空内存到 SSD；NFS 暂不可用时保留本地数据与 `archive_pending` 状态。
本地生产者、写入者和归档器均有独占保护；后台错误会传回主流程。没有 `io` 配置的旧实现继续走同步路径。

新增组件：

| 文件 | 职责 |
| --- | --- |
| `scripts/navigation_async_writer.py` | 独占数组、帧/字节额度、编码线程池、本地确认日志、恢复、质检与排空 |
| `scripts/navigation_async_runtime.py` | 接入回放、缓存冻结输入、SSD 背压、阶段进度与独立归档调度 |
| `scripts/navigation_io_utils.py` | 原子持久文件、SHA-256、安全相对路径与本机控制目录登记 |
| `scripts/archive_navigation_spool.py` | 无 Isaac 依赖的归档进程、目的端校验、提交回执与 SSD 回收 |
| `scripts/benchmark_navigation_async.py` | 相同物理步、相同画质的同步/异步真实相机基准 |
| `tests/test_navigation_async_writer.py`、`tests/test_navigation_async_runtime.py` | 缓冲、恢复、错误传播、归档与控制接口回归 |

保留原有 `prepare/launch/resume/stop/status/verify` 入口，新增单独处理待归档数据的命令：

```bash
/tmp/kitchen-nav-tools/bin/python /home/ubuntu/hyh/navigation/scripts/batch_navigation.py archive \
  --batch /home/ubuntu/data/l1_navigation_rgbd_v1/batches/<batch_id>
```

`prepare` 仍只生成清单和冻结快照；使用新批次目录后，再显式 `launch` 才会启动。
归档结束会将已退出生产者的 `archive_pending` 归并为 `phase_complete`，正常 STOP 不会被改成完成。

真实 RTX 4090 测试使用近/中/远三条已质检物理轨迹，每种方式 100 帧、3 次重复，合计 900 帧；
耗时计入回放、读回、重建、PNG、元数据、质检及 NFS 校验提交。
最终在同一工作实例内暂停原导出后测试，单独新实例存在本机开发版的视口启动等待问题。

| 方式 | 中位吞吐 / RGB-D 对·秒⁻¹ | 相对同步 |
| --- | --- | --- |
| 同步 NFS、PNG 6 | 1.177 | 基线 |
| 异步 SSD、PNG 6（默认） | 1.443 | +22.6% |
| 异步 SSD、PNG 1 | 1.449 | +23.1% |

低压缩相对异步 PNG 6 仅约快 0.4%，图像文件约增大 16.3%，因此默认保留 PNG 6，PNG 1 可按后续负载配置。
22 项离线回归通过，包含数组复用、乱序、按字节限流、满盘时 STOP、进程退出、坏帧、损坏文件、重复生产者、
清单摘要登记、复制中断及归档后丢失回执。最终复核修正过一处控制登记中的清单摘要变量覆盖，修订和控制元数据修复有审计记录。
900 帧深度及标签/位姿与原生产相同物理步一致；另一次 135 帧真实续录保留 12 帧、补录 123 帧，重复续录新增 0 帧。
同一传感器输入的 RGB-D 编码做了 81 帧逐像素对照；独立 RTX 重渲染的 RGB 存在少量随机采样差异。
原批次 160 个已有提交标记的哈希未改变；暂停处 642 个图像文件的字节与修改时间未改变，冻结源哈希未改变。

[完整验收报告](/home/ubuntu/data/l1_navigation_rgbd_v1/validation/async_ssd_20261018T023857Z/validation_summary.json)、
[吞吐图](/home/ubuntu/data/l1_navigation_rgbd_v1/validation/async_ssd_20261018T023857Z/throughput_comparison.png)、
[原图与异步 RGB-D 对照](/home/ubuntu/data/l1_navigation_rgbd_v1/validation/async_ssd_20261018T023857Z/rgb_depth_consistency_preview.png)
均已保存；测试数据标记为 `smoke` 或 `benchmark_only`，不进入正式训练样本。
本轮验证了单路渲染的异步保存链路，未宣称完成千任务长期运行或多相机并发验收。

## 批量录制脚本新增说明（2026-10-17，准备阶段）

本节保留批量脚本准备阶段说明；当前已启动上方的 200 任务批次。默认配置仍为 1,000 个逻辑任务，
此前另行准备了一个未启动的 15 任务验证清单，
状态为 `prepared`、物理尝试数为 0、图像输出数为 0。
该验证清单位于 `/home/ubuntu/data/l1_navigation_rgbd_v1/batches/hybrid_readiness_20261017`，
按 `smoke` 用途创建，排除在正式训练数据之外。
启动验证已通过；长期批量稳定性仍在当前 200 任务运行中验证，未宣称完成全部生产验收。

### 新增与修改文件

| 文件 | 内容 |
| --- | --- |
| `scripts/batch_navigation.py` | 命令入口：准备、启动、续录、停止、状态和完整性检查；直接导入不会启动录制 |
| `scripts/navigation_batch_store.py` | 随机任务采样、运行代码/地图/机器人快照、提交标记、校验和、物理与图像质检、容量限制 |
| `scripts/navigation_exploration.py` | 深度视野覆盖记忆、动态观察目标选择，以及可选人工速度指令复用接口 |
| `scripts/bulk_navigation_runtime.py` | Isaac Sim 内的双环境物理执行、有限重试、图像回放导出和场景快照恢复 |
| `scripts/cleanup_navigation_data.py` | 仅针对明确旧实验图像的清理工具；默认预览，显式 `--apply` 才删除 |
| `config/bulk_collection.json` | 批量规模、搜索预算、采样频率、存储上限、人工接管开关和五类目标 |
| `tests/test_bulk_navigation.py` | 遮挡覆盖、遥控超时、未提交尝试恢复和数据损坏检测的四项离线测试 |
| `scripts/parallel_navigation_capture.py` | 增加可选探索/控制/停止回调和场景复用；默认行为继续服务此前试录和测速 |
| `scripts/random_navigation_plan.py` | 沿用碰撞轮廓、安全地图和冻结机器人资产生成，统一了代码格式 |

原实现备份位于 `generated/bulk_capture/backups/`；旧参考批次的 `source_snapshot/` 保留当时的实测代码。
当前状态和实测明细见 [准备检查记录](outputs/bulk_capture/preparation_status.json)。

### 搜索与任务采样

自动专家采用以下流程：

`安全出生 → 有限转向观察 → 更新深度视野覆盖 → 选择新的安全观察位置 → 边移动边检测 → 确认目标 → 接近并稳定停车`

- 转向预算为 30°–100°，依据新增可见区域提前结束，单次最多约 4.5 s，不要求每次起步完整转一圈。
- 观察目标由当前覆盖记忆在线选择，不再使用旧试录中写死的五个观察点坐标。
- 深度观测用于判断哪些区域已经进入视野；检测前选择观察位置时不使用隐藏目标坐标。
- 确认目标仍使用 320×240 仿真语义真值，要求至少 25 个像素且连续两次观察；确认后使用专家已知停靠点。
- 专家安全规划仍读取已知静态碰撞地图和仿真位姿。这里实现的是在线视野覆盖记忆，尚未实现未知地图重建或学习型视觉感知。
- 出生点从整机碰撞体膨胀后的安全连通区域采样，朝向随机；保留目标起初不可见的任务，不强制目标出现在初始画面。
- 水槽、炉灶、冰箱、面包机、微波炉按数量均衡采样，并区分近、中、远路径距离。
- 同一布局、目标类别和约 0.5 m 出生区域构成一个任务家族，重试与相似起点归于同组，避免直接按帧划分数据。

现有 `train`、`validation_same_layout`、`test_same_layout` 都来自同一厨房，
不能用它们的成绩宣称已泛化到未见布局；跨布局评测仍待补充。

### 两阶段采集与数据协议

阶段 A 运行轮关节驱动，保存实际物理轨迹；阶段 B 根据合格轨迹生成 RGB-D。
回放渲染不增加导航尝试数或成功数。

| 项目 | 默认值 |
| --- | --- |
| 逻辑任务数 | 1,000，仅为配置；尚未生成或启动正式千任务批次 |
| 物理 / 控制 / 在线语义与深度 | 120 Hz / 30 Hz / 5 Hz |
| 物理执行并发 | 2 个环境；任务组之间复用已加载场景 |
| 图像导出 | 单环境，10 Hz 仿真时间采样；单任务 136 帧导出验收通过 |
| RGB | 2560×1920 内部渲染，空间重建为 640×480 |
| 深度 | 原生 640×480、光轴 Z 距离；uint16 毫米 PNG，无效值为 0，有效范围 0.2–8 m |
| 高画质参数 | 4 samples/pixel、8 子帧，保留此前窗户优化参数；批量输出不保存俯视图 |
| 单任务预算 | 最多 120 s 仿真；每个逻辑任务最多两次终止性尝试，中断单独记录 |
| 存储预算 | 批次上限 200 GiB，剩余空间低于 20 GiB 时停止继续写入 |
| 人工接管 | 默认关闭 |

10 Hz 表示仿真时间采样频率，不表示真实输出速率。此前三模态高画质测速约为 0.75 组/s，
本次双模态导出器已完成单任务验证，不能据小样本承诺整个批次的完成时间。

每条物理尝试保存 `trajectory.npz`、语义可见性记录、控制来源、搜索事件及专家覆盖诊断。
质检检查时间戳、动作/状态有效性、碰撞、目标误差和真实轮驱动标记；合格与失败尝试分别索引。
每条图像序列计划保存以下字段：

| 产物 | 用途 |
| --- | --- |
| `rgb/`、`depth_mm/` | 模型输入图像 |
| `samples.jsonl` | 图像引用、目标类别、上一条实际指令、专家动作及动作来源 |
| `privileged_frames.jsonl` | 对应物理步、仿真真值位姿等专家/评测信息 |
| `calibration.json` | 当前冻结资产的理想针孔内外参，未作实机标定 |
| `qa.json`、`complete.json` | 完整性结果及最后写入的提交标记 |

图像断点逻辑按已提交帧恢复，保留同一物理轨迹和画质配置；只有经过最终检查的数据才提交为完整序列。
任务清单、关键源文件、地图和冻结机器人资产附有校验和，防止恢复时混用这些文件的不同版本。
这不等于已经递归锁定全部材质、贴图和外部资产依赖。

### 续录与未来人工接口

每次尝试在执行前写入 `attempt_intents/`，完整写入数据和质检后才发布 `complete.json`。
恢复时核对已提交数据，跳过合格任务，并保留碰撞、超时、找不到目标及中断等记录。
未提交尝试不会被当作成功；异常重试和中断续录的完整运行链仍需实际验证。

人工输入预留为 `teleop_command.json`，包含 `task_id`、`takeover`、`valid_until_unix_s`、
`v_m_s` 和 `w_rad_s`。启用后，仅接收指定任务的新鲜指令，速度限幅为 0.18 m/s 和 0.6 rad/s；
接管指令过期或消失时停车，显式释放接管后才交回自动专家。
人工动作与自动动作共用记录格式，接管事件单独计数，不把人工辅助成功算作纯自动成功。
目前只有协议与复用器，尚未接入键盘、手柄、ROS 或实际操作者。

### 验证状态与当前限制

| 项目 | 状态 |
| --- | --- |
| 四项离线测试 | 已通过：深度遮挡、遥控超时停车、中断尝试记录、已提交数据损坏检测 |
| 关键新增脚本语法 | 已通过离线检查 |
| 早期版本六任务物理试录 | 6/6 合格；覆盖五类目标，其中两条触发动态观察位置选择 |
| 五类目标停靠位置 | 实际语义可见性和碰撞预检通过 |
| 已准备的 15 任务验证批次 | 清单和冻结文件校验通过；包含近、中、远距离，尚未执行 |
| 修订后的场景恢复 | 匿名及原文件场景恢复均已复验通过 |
| 图像 STOP/续录与 10 Hz 导出 | 136 帧导出及受控停止续录通过；物理故障重试仍需批量观察 |
| 长期无人值守和千任务吞吐 | 200 任务批次运行中，千任务批次未启动 |

早期六任务的物理数据位于 `batches/hybrid_smoke_20261018`；该目录后缀是任务种子标识，
运行日期仍为 2026-10-17。六条任务主要覆盖近距离和一条中距离，不能代替远距离和长期稳定性测试。

该次任务结束时出现场景恢复异常，随后恢复操作期间 Isaac 进程退出。
已通过现有启动器重启，当前默认 RGB-D 厨房处于暂停状态。
恢复代码已改为恢复时重新获取有效图层，并根据本地接口将 Stage 对象用于匿名场景附加。
本次 200 任务启动前，相关恢复路径和图像续录已通过实际复验；故障历史保留供排查。

### 旧数据清理结果

已删除 1,528 个旧图像/数组文件，共约 603.3 MiB 逻辑大小，范围为：

- 最早一次修墙前 Demo 的原始 RGB、深度和俯视图；保留物理轨迹及完整视频。
- 优化版历史 Demo 的高分辨率俯视帧；保留其前视 RGB-D、物理记录和视频。
- 已完成并发渲染测速的临时模态图像；保留测速报告和位姿元数据。
- 被替代的 DLAA 回放和窗户扫参中间图像；保留测量、对照视频及六倍参考帧。

刚才的六条参考轨迹及其原始数据、合集视频、标定和场景快照均保留。
清理记录包含逐文件路径、大小、原因和删除前 SHA-256，入口为
`/home/ubuntu/data/l1_navigation_rgbd_v1/manifests/latest_data_cleanup.json`。
旧小节中的图像数量和存储占用代表当时实验状态；已裁剪目录带有 `retention.json`。

### 命令入口与使用方式

准备环境需要 numpy、scipy、Pillow、OpenUSD；本机当前可用解释器为
`/tmp/kitchen-nav-tools/bin/python`。运行环境为已启动且开放本地 Python 控制接口的 Isaac Sim。
当前未增加新的独立无窗口进程启动器。

以下命令只查看当前预备清单，不会启动录制：

```bash
/tmp/kitchen-nav-tools/bin/python /home/ubuntu/hyh/navigation/scripts/batch_navigation.py status \
  --batch /home/ubuntu/data/l1_navigation_rgbd_v1/batches/hybrid_readiness_20261017

/tmp/kitchen-nav-tools/bin/python /home/ubuntu/hyh/navigation/scripts/batch_navigation.py verify \
  --batch /home/ubuntu/data/l1_navigation_rgbd_v1/batches/hybrid_readiness_20261017
```

后续正式批次须使用新的输出目录；`prepare` 只生成清单、配置和快照，不启动任务。
`launch --phase record|render|all` 才会请求当前 Isaac 进程运行相应阶段，`--limit` 限制本次处理的任务数量。
`stop` 写入停止标记；`resume` 显式清除标记并继续；`status` 查看计数，`verify` 检查关键源文件与已提交产物。
`launch` 和 `resume` 会切换当前场景；当前已有 200 任务运行，应通过原批次的状态与停止入口管理，避免重复启动。

## 随机起点轨迹试录与并发实测（2026-10-17）

已完成 6 条参考轨迹：水槽直达、背向起步找冰箱、绕岛台到炉灶、另一侧到水槽，
以及相同起点和面包机目标的“先转向”“先移动”对照。全部成功，位置误差约 5.1–5.4 cm，
未记录厨房障碍接触或整机代理碰撞体重叠；保存 408 组 RGB-D、19,406 条物理状态。
数据位于 `/home/ubuntu/data/l1_navigation_rgbd_v1/batches/random_pilot_20261017`，
[81.6 秒视频合集](/home/ubuntu/data/l1_navigation_rgbd_v1/batches/random_pilot_20261017/reference_all.mp4)、
[六条视频索引](/home/ubuntu/data/l1_navigation_rgbd_v1/batches/random_pilot_20261017/videos.json)、
[完整实测报告](/home/ubuntu/data/l1_navigation_rgbd_v1/batches/random_pilot_20261017/batch_report.json)、
[效率图](/home/ubuntu/data/l1_navigation_rgbd_v1/batches/random_pilot_20261017/concurrency_efficiency.png) 均已输出。

建议先看 `episodes/pilot_02/videos/trajectory_demo.mp4`（绕岛台），
再比较 `pilot_04` 和 `pilot_05` 下的同名视频。每个组合视频包含前视 RGB、俯视、深度、实际路径和控制阶段；
`front_rgb.mp4` 保留 640×480 前视。物理执行为轮关节驱动，执行期间没有写底盘位姿；
高画质 RGB-D 随后按记录位姿回放生成，参考图像为 2.5 Hz，视频为 2 倍播放。
这些回放没有计作新的导航成功次数，当前批次排除在正式训练数据之外。

同一起点的面包机对照中，先转向在 11.4 s 发现目标，41.3 s 完成；
先移动在实际位移约 1.41 m 后、19.2 s 发现目标，37.43 s 完成。
稀疏 12 朝向探测漏掉了一个窄可见窗口，因此先转向也能发现目标，不能称为“必须移动才能看到”。
该单次对照同时说明，发现更早不一定完成更早，尚不足以确定通用最优搜索策略。

单张 RTX 4090、一个 Isaac 进程、环境相隔 100 m、关闭视口更新；相同四个任务分别测试一次：

| 并发环境数 | 建场景 / s | 执行采集 / s | 合计 / s | 执行吞吐 / 条·分钟⁻¹ | 成功 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 12.22 | 123.56 | 135.78 | 1.94 | 4/4 |
| 2 | 33.57 | 93.07 | 126.64 | 2.58 | 4/4 |
| 4 | 113.87 | 95.65 | 209.52 | 2.51 | 4/4 |

这里的执行耗时包含物理、320×240 的 5 Hz 语义可见性、控制、碰撞质检和状态落盘，
不包含后续高画质图像。双环境执行吞吐提高约 33%，计入建场景后，本轮四任务总吞吐只提高约 7%；
四环境建场景成本明显增加。并发任务结束较早时，当前同步调度仍保留其渲染产品到该组结束。

同画质渲染以 1、2、2、1 的顺序各测 24 组 RGB-D 加俯视图，包含读取、重建与三张 PNG 落盘。
单环境速率中位数为 0.752 组/s，双环境为 0.775 组/s，约提高 3.1%。
RGB 原生 2560×1920 缩小到 640×480，深度原生 640×480，均使用既有窗户优化参数。
这些是实测输出吞吐，不代表 10 Hz 实时采集；建场景与预热耗时另外记录。
当前建议双环境采物理轨迹、单环境输出高画质图像。样本规模小，不作跨场景性能或成功率保证。

路径规划使用按整机碰撞体半径 0.3756 m、额外 0.05 m 余量膨胀后的静态地图，
通过 A* 和安全线段检查生成路径。起点在选定任务区域内按固定种子扰动，并非任意位置均可出生。
目标判定使用仿真语义真值、至少 25 个可见像素且连续两次观察，尚未接入学习型检测器。
搜索阶段使用地图和与目标位置无关的观察点；检测后，专家才使用该目标的已知停靠点。
保存的 `controller_source=automatic_expert`、`human_takeovers=0` 只记录本次控制来源，人工遥控接口仍待接入。

本轮解决了 SDK Physics 变体被运行时切换、重新激活上半身物理的问题：
批次 `assets/l1_pilot_frozen_visual.usdc` 固化 `Physics=none` 的上半身外观，并保留独立底盘驱动。
初始化故障探测和成功冒烟运行在 `preflight/`，均不进入并发测速分母。
批次 `source_snapshot/` 保存实测版本和运行入口，`artifact_sha256.json` 保存关键产物校验和。
每条参考轨迹含 `calibration.json`、`provenance.json`、`trajectory.npz`、5 Hz 可见性记录及事件。
已检查图像/状态同步、模态完整、MP4 完整解码，固定种子任务可重建；场景已恢复单厨房并暂停。

后续新批次可先在带 numpy、scipy、Pillow、OpenUSD 的 Python 中调用
`scripts/random_navigation_plan.py` 的 `prepare_plan(workspace, new_batch_path, seed)`，
其同时生成独立任务文件和稳定机器人资产。不要把已完成批次目录作为新输出目录。
然后在 Isaac Sim 中运行以下异步入口（将路径替换为新批次）：

```python
import runpy
from pathlib import Path
module = runpy.run_path('/home/ubuntu/hyh/navigation/scripts/parallel_navigation_capture.py')
pilot = module['ParallelPilot']('/home/ubuntu/hyh/navigation', new_batch_path)
try:
    result = await pilot.record_physics(concurrency=2)
    sources = [Path(item['directory']) for item in result['results'] if item['outcome'] == 'success']
    await pilot.render_sequences(sources, 1, Path(new_batch_path) / 'episodes')
finally:
    pilot.clear_sensors()
    pilot.timeline.pause()
    pilot.timeline.set_auto_update(True)
```

此入口会切换当前场景；本次操作前已把根层和会话层备份到批次 `session_before_batch/`。
离线视频入口为 `scripts/navigation_batch_video.py --batch <批次> --workspace <工程> --ffmpeg <编码器>`。
`scripts/summarize_navigation_batch.py` 复核并发实验和六条参考样例，适用于本轮固定布局。

## 缓存清理与前墙恢复（2026-10-17）

已清理约 1.1 GB 的 pip 下载/轮包缓存、索引缓存和 Conda 下载归档。
清理记录位于 `outputs/maintenance/cache_cleanup.json`；模型、录制数据及运行中的渲染依赖保留。

缺失前墙为 `/World/Kitchen/Kitchen_Wall002`，源场景将其设置为 `active=false`。
已在共享基础场景 `scenes/kitchen_l1_navigation.usda` 中恢复原网格、原材质和静态碰撞，
保留约 0.795 m 宽的原门洞；没有用整块新墙封住入口。
`config/kitchen_nav.json` 新增 `close_front_wall=true`，`scripts/build_scene.py` 已加入对应构建逻辑，
防止重新生成场景时再次出现同一缺失。默认 RGB-D 和录制场景均继承此修复。

五个墙面位置、门楣及门洞的 PhysX 射线检查全部通过。
已更新 `maps/` 中的碰撞地图，出生点与全部五个样例目标仍连通；该地图仍未进行底盘膨胀。
独立 OpenUSD 进程重新打开四个场景，均确认前墙可见、碰撞启用、组合错误为零。
当前视口为 `/World/Cameras/WallRepairInspection`；机载相机安装位姿保持原值。

修复前后图片为 `outputs/maintenance/front_wall_before.png`、`front_wall_after.png`；
完整检查记录为 `outputs/maintenance/wall_repair.json`、`wall_reload_validation.json`。
修复前的基础层、现场层和地图保存在数据目录的 `snapshots/before_front_wall_restore_20261017T104437Z/`。
已有 Demo 与窗户画质测量使用修复前的环境，索引已补充当时的基础层校验和及快照位置；
后续录制使用恢复前墙后的环境，应重新验证画质。当前环境版本见数据目录的 `manifests/environment_current.json`。

## 窗户时序画质检查（2026-10-17）

已完成六组相同位姿的渲染对照、固定机位重复采样，以及独立的六倍分辨率参考帧。
百叶片间距约 1.6 cm，在终段转向画面中约为 2.8 像素；缝隙和细边更窄，容易出现混叠。
窗户网格没有顶点动画；环境灯对照没有证明两盏 DomeLight 是主要原因。
一根拉绳上有 16 个同材质、同朝向的重复面，隔离对照没有显示它们能解释整片窗户的异常。

当前录制参数为 RGB 内部 2560×1920、输出 640×480、关闭额外的时间抗锯齿，
4 samples/pixel、8 子帧；先作面积积分缩小，再作 sigma=0.6 输出像素的空间低通重建。
重建由 `scripts/rgb_capture_quality.py` 统一处理，不混合相邻 RGB 帧，且不是实机光学标定。
深度继续使用独立 640×480 渲染产品和原始米制值，相机安装位姿和输出内参未因采样改变。

同机位对照的窗区静态噪声标准差由 0.630 降至 0.381（下降约 40%）；
25 组转向相邻帧中，运动补偿后大幅变化像素占比由 0.590% 降至 0.347%（下降约 41%）。
相对未低通的六倍参考，窗区 RGB 平均误差由 11.161 降至 5.621（下降约 50%）；
相对采用相同低通的参考，误差由 8.822 降至 0.831。
低通会衰减接近采样极限的细条纹，原始帧间残差还受清晰度和插值影响，不能单独作为通过标准。

新的完整物理录制为 `/home/ubuntu/data/l1_navigation_rgbd_v1/episodes/demo_20261017T102323Z`，并非位姿回放：
17.2 秒仿真、173 帧 RGB-D，位置误差 0.0340 m，朝向误差 2.21°；
未记录障碍接触或重叠，图像与物理状态对应、连续编号和 MP4 完整解码检查通过。
两次独立运行的物理位姿逐帧一致；173 帧原生深度 PNG 也逐文件一致。
停车后十帧窗区标准差从 0.943 降至 0.481，降低约 49%，仅适用于该近静止片段。
录制循环实际耗时约 310.8 秒；10 Hz 是仿真观测频率，不代表实时吞吐。
组合演示和前视视频位于该 episode 的 `videos/`，最新入口为 `manifests/latest_demo.json`。
组合视频的 320×240 前视展示面板也采用面积缩小及轻度低通，避免展示缩放重新引入混叠；
`front_rgb.mp4` 按原始 640×480 采集图像编码，适合检查窗户细节。

窗户并排对照位于 `validation/window_flicker/far_ab/videos/window_ab.mp4`，
该对照单独使用原物理轨迹位姿回放，以控制相机运动变量，不计作新导航试验。
`validation/window_flicker/status.json` 及 `far_ab/` 保存测量、参考帧和适用范围；
`generated/window_flicker/` 保存本轮分析脚本。此前双倍 DLAA 回放 `quality_v2` 仅保留历史元数据，
原始回放与扫参中间图像已按本文开头的清理说明裁剪。

结论是已减轻所测转向片段的窗户混叠，并非所有速度、距离和照明下均已消除闪烁。
当前 Demo 继续排除在正式训练数据之外；正式自动采集还需跨场景画质和导航成功率验证。
当前会话 `/ngx/enabled=true`；本文后面较早的 NGX 初始化失败记录不代表本轮状态。

## 物理驱动录制 Demo（2026-10-17）

已在独立场景 `scenes/kitchen_l1_recording_demo.usda` 中完成一次短任务：
从出生位置转向，行驶到岛台前，再调整朝向并停车。运动由两个车轮关节的速度驱动产生，
执行期间没有写入机器人底盘位姿；专家控制器读取实际位姿进行反馈控制。
这次任务使用预先选定的开阔路线，不代表已经完成通用路径规划或动态避障。

结果：17.2 秒仿真、173 帧 RGB-D、2065 条物理状态；位置误差 0.0340 m、
朝向误差 2.21°。控制为 30 Hz、状态为 120 Hz、RGB-D 为 10 Hz。
相邻图像时间间隔为 0.1 s，图像元数据与物理状态对应检查通过。
收到 16512 条接触报告，未记录到厨房障碍接触或重叠；地面支撑接触不计为障碍碰撞。

数据位于 `/home/ubuntu/data/l1_navigation_rgbd_v1/episodes/demo_20261017T084332Z`：

- `videos/l1_recording_demo.mp4`：第三人称、前视 RGB 和深度组合演示。
- `videos/demo_preview.gif`：动图预览；`videos/front_rgb.mp4`：完整前视视频。
- `rgb/`、`depth_mm/`、`third_person/`：连续编号的原始图像。
- `trajectory.npz`：实际位姿、速度、轮关节状态和控制指令。
- `frames.jsonl`、`events.jsonl`：图像时间戳、控制阶段和事件。
- `episode.json`、`calibration.json`、`videos/video_validation.json`：任务结果、相机信息和验证结果。

轮径约 0.06494 m、轮距约 0.3260 m，来自 CAD 几何测量。
质量、惯量、摩擦和驱动增益为估计值；脚轮使用低摩擦支撑球近似。
CAD 车轮外观仍固定在主体上，独立车轮碰撞刚体产生实际牵引力。
这条记录标为演示数据，尚不纳入正式训练数据集。

源码为 `scripts/l1_recording_demo.py`，提供 `build_demo(workspace)`、
`test_drive(workspace)` 和 `record_demo(workspace)` 异步入口；
`record_demo` 会重置演示场景，然后生成带唯一时间戳的新 episode。
视频合成使用 `scripts/l1_demo_video.py --episode <路径> --ffmpeg <编码器路径>`，
可在 Isaac Sim 的 `python.sh` 环境运行。
原 RGB-D 场景和默认启动配置保留，当前编辑器停在演示任务结束状态。

## 机载 RGB-D 场景（2026-10-17）

默认启动场景现为 `scenes/kitchen_l1_rgbd.usda`，原组合场景保留。
新增传感器为
`/World/L1Air/CombinedModel/SDKModel/Geometry/xarm_body_link0/NavigationRGBD`，
跟随机器人机身。默认视口使用独立的 `/World/Cameras/NavigationPreview`；
拖动这一预览视角不会移动训练传感器。原有 Robot、Interior、Overview 观察相机继续可选。

原 CAD 有相机外观，但原组合场景没有机器人搭载的可采集 Camera。
供应商 `multi_realsense/config/cam_chest.yaml` 给出了胸部 D435、640×480、30 Hz 的配置。
本次增加的是理想针孔 RGB-D 仿真相机，安装位置、87° 水平视场和 15° 俯角均为明确记录的估计；
没有声称已复现实机标定、立体匹配误差或深度噪声。传感器配置频率为训练计划要求的 10 Hz。

| 检查项 | 结果 |
| --- | --- |
| 当前机器人高度 | 1.0344 m |
| 相机光心高度 | 0.9800 m |
| 岛台顶部 / 主橱柜包络顶部 | 0.8584 m / 0.8361 m |
| 相机高于最高台面 | 0.1216 m，通过本次设置的 0.10 m 余量检查 |
| 房屋整体位移 | 0 m；当前视野足够，不需下移地板 |
| RGB 与深度 | 640×480，共用一个相机和 RenderProduct |
| 深度 | NPY 为米制 float32；PNG 为毫米 uint16，无效值为 0，有效范围 0.2–8 m |
| 图像验证 | 保存后重新打开场景，三帧静态 RGB-D 输出有效，深度有效比例 100% |

独立数据根目录为 `/home/ubuntu/data/l1_navigation_rgbd_v1`，由 `config/collection.json` 配置。
其中 `calibration/front_rgbd.json` 保存内外参和坐标约定，`validation/` 保存 RGB、原始深度、
深度预览和验证报告，`snapshots/` 保存修改前的根图层、会话图层和串流配置。
快照根图层中的相对引用以原 `scenes/` 目录为基准；恢复时须复制回该目录或重定位引用。
`episodes/` 保存早期 Demo；本轮随机起点试录保存在 `batches/`，`failed/`、`replay/` 预留后续扩展。

该小节记录早期相机准备状态；目前已另行完成估计底盘的轮驱动、速度控制、
仿真状态记录和有限静态任务的专家自动采集，详见本文开头。轮式里程计与正式训练仍待完成。
保留了本次运行现场的 SDK `Physics=physx` 选择；这不代表 CAD 底盘已能物理行驶。
当前高位前视相机在平地上的近端可见距离约 0.81 m，闭环避障还需验证近场覆盖，
必要时补充低位深度或距离传感器。

复现入口为 `scripts/prepare_navigation_camera.py`，在已暂停且打开原组合场景或 RGB-D 场景的
Isaac Sim Script Editor 中执行：

```python
import runpy
module = runpy.run_path('/home/ubuntu/hyh/navigation/scripts/prepare_navigation_camera.py')
await module['prepare']('/home/ubuntu/hyh/navigation')
await module['validate']('/home/ubuntu/hyh/navigation')
```

配置见 `config/sensors.json`。初次准备拒绝覆盖已有的另一份 RGB-D 场景。
原有场景、串流性能和装配说明保留在下面，相关测量代表各次检查时的状态。

## 打开

默认启动时加载 `scenes/kitchen_l1_rgbd.usda`，显示前视预览；当前会话已恢复单厨房录制场景，
暂停并显示 `WallRepairInspection`，可查看恢复后的前墙。
远程桌面的浏览器已连接 WebRTC 串流，入口为 **http://127.0.0.1:5173/**。
该地址在远程桌面中使用；已验证视频帧持续更新，当前显示机器人近景。
组合版连接状态记录在 `outputs/combined_streaming_check.json`，
此前组合场景的浏览器截图为 `outputs/combined_streaming_browser.png`，视口截图为 `outputs/kitchen_l1_combined.png`。

2026-10-17 已修复串流清晰度与交互性能。使用桌面的 Isaac Sim 快捷方式或
`/home/ubuntu/.local/bin/isaacsim-xfce` 启动，会自动加载组合场景与渲染配置。
原先本地 NVIDIA 580.105.08 图形运行库缺少 `libnvidia-ngx.so.1` 链接；
补齐后 NGX、DLSS Super Resolution 和 Ray Reconstruction 库已成功加载，
Isaac 报告 DLSS 支持可用。保留宿主机原有驱动。

1920×1080 的远程桌面中，扣除窗口边框和页面状态栏，当前串流为 **1920×1000**，
与视频显示区域保持 **1:1**。窗口变化会调整串流尺寸；扩大到超过会话协商上限时自动重新连接。
视口本身也按其面板尺寸渲染，当前约 1285×647，避免将整幅 GUI 或视口拉伸放大。
采用 RTX Real-Time 2.0、DLSS Quality，保留原有 3 次光线反弹。
连续拖动时测得约 **59.05 个不同渲染帧/秒**，此前约 25.41；
WebRTC 接收约 60 FPS，采样期间网络丢包与解码丢帧均为零。
XFCE/XRDP 的当前虚拟显示为 **50 Hz**，浏览器呈现仍受此刷新率限制，
这些数据不代表用户本地屏幕端到端已达到 60 FPS。

配置位于 `config/streaming.json`，启动器与页面源文件位于
`scripts/launch_streaming.py`、`scripts/streaming_bootstrap.py` 和 `scripts/streaming_viewer.html`。
修复前备份、实测数据和最新截图保存在 `outputs/performance/`，
其中 `fixed_motion.json` 记录拖动测试，`fixed_browser.png` 是当前浏览器画面。
渲染选项参考 [NVIDIA RTX Real-Time 2.0 文档](https://docs.omniverse.nvidia.com/materials-and-rendering/latest/rtx-renderer_rt.html)。

以后可用 **File → Open** 打开该文件，在视口相机下拉菜单选择：

- `/World/Cameras/Overview`：厨房俯视，查看通道和机器人出生点。
- `/World/Cameras/Interior`：厨房内部。
- `/World/Cameras/Robot`：底盘、机身和双臂近景。

也可以在 Isaac Sim 的 Script Editor 运行：

```python
import runpy
runpy.run_path('/home/ubuntu/hyh/navigation/scripts/open_in_isaac.py', run_name='__main__')
```

场景按相对路径引用 `assets/` 和 `generated/`，移动项目时请保留整个目录。

## 文件

| 路径 | 内容 |
| --- | --- |
| `assets/lightwheel/Collected_KichenRoom/` | 解压的原始厨房，保留原包目录拼写与贴图结构 |
| `assets/l1_air/l1_air_sdk_v1.2.0/` | 解压的完整 L1 SDK |
| `assets/l1_air/mechanical-files/L1/STL/l1.stl` | 官方 L1 整机参考 STL，组合版底盘几何的来源 |
| `generated/kitchen/` | 修复失效墙体与水粒子材质引用的派生图层 |
| `generated/l1_air/l1_air.urdf` | 从双臂 XACRO 展开的 URDF，25 个 link |
| `generated/l1_air/usd/l1_air/l1_air.usda` | 机器人 USD，默认 `Physics=physx`，19 个刚体、18 个关节 |
| `generated/l1_air/chassis_audit.json` | 完整压缩包、原始 XACRO、展开 URDF 与底盘固件的核对记录 |
| `generated/l1_air/version_research/version_assessment.json` | 官方 SDK 版本对比、机械资料来源和底盘缺失原因 |
| `generated/l1_air/combined/l1_air_combined.usda` | CAD 底盘与 SDK 机身、双臂组合资产，静态预览模式 |
| `generated/l1_air/combined/l1_air_combined.urdf` | 组合 URDF：27 个 link、26 个 joint，保留全部原始 SDK 关节 |
| `generated/l1_air/combined/assembly_report.json` | 装配变换、垫块尺寸、外形包络、零位姿 footprint 与限制 |
| `scenes/kitchen_l1_combined.usda` | 当前带底盘的厨房场景 |
| `scenes/kitchen_l1_navigation.usda` | SDK 原始机身与双臂的厨房基线场景 |
| `config/kitchen_nav.json` | 源资产路径、出生位置与静态化选项 |
| `config/l1_combined.json` | 底盘提取、配准及组合场景参数 |
| `maps/kitchen.yaml`、`maps/kitchen.pgm` | 供 ROS 地图服务读取的原始占据地图 |
| `maps/map_report.json` | 地图分辨率、检测高度带和样例目标点 |
| `outputs/validation.json` | Isaac Sim 加载、物理与地面碰撞验证结果 |
| `outputs/combined_validation.json` | 组合版加载、地面检测和出生点底盘障碍重叠检查 |
| `outputs/kitchen_*.png` | 仿真视口预览和地图预览 |

## 底盘组合版

组合版从整机 STL 中选取 150 个完整连通部件，共 469,942 个三角面，
包含底盘外壳、驱动轮和相机。CAD 中的双臂与立柱不重复加入。
原始 CAD 使用毫米、Y 向上，转换为米、Z 向上后，通过共同双臂的表面几何进行刚性配准；
不对机器人形状进行缩放。表面采样匹配距离中位数约 1.9 mm，95% 分位约 8.4 mm，
这是采样间的几何匹配指标，不是厂家装配公差或实机标定精度。

SDK 根节点抬高约 0.2524 m。其底面与 CAD 底盘顶盖之间的约 13.1 mm 间隙，
由一个程序生成的装配垫块连接；该垫块属于仿真装配假设，非厂家提供的零件。
SDK 的机身、双臂和夹爪保持原始尺寸、关节及零位姿，组合外形约为
长 0.576 m、宽 0.475 m、高 1.025 m；底盘自身横向包络为 0.576 × 0.456 m。

组合 USD 当前选择 SDK 的 `Physics=none`，并补充底盘包络和装配垫块的碰撞。
它是供导航开发使用的几何装配版本，**还没有配置底盘惯量、车轮驱动、速度指令、里程计与 TF**。
组合 URDF 保留原始 25 个 link 和 24 个 joint，增加 `base_link`、装配垫块及两个固定关节；
底盘和垫块的惯量未填写，不能直接当作已校准的动态整机模型。

在 Isaac Sim 中运行了超过 3 秒的 PhysX 模拟，组合依赖错误为零；
地面射线命中厨房地板，出生点的底盘包络未与厨房障碍重叠。
零位姿 footprint 保存在 `assembly_report.json`，包含夹爪略宽于底盘的投影；
改变机械臂姿态后需重新计算。现有地图仍为原始占据地图，未按该 footprint 膨胀。
CAD 的 L1 与实际 L1 Air 硬件修订版的对应关系仍需核对。

## 原始场景导航基线

厨房固定了 154 个原始动态物体，并停用了 85 个厨房关节。
墙体补充了静态碰撞，原始薄地板下面增加了实心地面碰撞。
导航版本中的静态网格使用三角网格碰撞，避免物品的 SDF 烹饪开销。
天花板在该版本中隐藏，便于俯视检查。

L1 位于 `[-0.9, -0.95, 0.0]` 米、偏航角 90 度。
组合场景选用 `Physics=none`，以 SDK 零位姿固定展示机身和双臂；其碰撞网格保留为静态碰撞。
独立机器人 USD 保留 PhysX 刚体与关节，尚未验证驱动控制。

**本地完整 SDK 没有提供移动底盘的几何、轮关节及可直接使用的完整轮参数。** 当前不假定底盘尺寸，
也未连接 `/cmd_vel`、里程计、传感器、TF 或 Nav2 控制器。
需要补充真实底盘尺寸和运动方式，才能配置完整 footprint、代价地图膨胀及速度控制。

地图来自实际 PhysX 碰撞查询，分辨率为 0.05 米，检测高度带为 0.05–1.4 米。
白色是从出生点连通且有地面支撑的空闲格，黑色是障碍，灰色是未知区域。
地图排除了机器人自身，**尚未按 footprint 膨胀**；样例目标点通过了原始栅格连通性检查，
不代表真实底盘一定能够通过对应通道。最终应按真实整机高度重新确定检测高度带。

## 移动底盘缺失原因

核查对象是完整的 `l1_air_sdk_v1.2.0.tar.gz`，不是只包含小文件的 Git 仓库。
压缩包中 204 个普通文件均与解压文件的 SHA-256 一致；未发现解压遗漏。
三个版本的 `xarm_chassis/*/mini_car.zip` 也已检查，里面是固件工程，没有底盘模型文件。
后续已核对官方 Release 附件公布的 SHA-256，本地 v1.2.0 压缩包也与官方值完全一致。

`xarm_description` 的双臂 XACRO 只有机身支架、机械臂和夹爪。
机身由 `urdf/body/xarm_body_macro.xacro` 的 `body_link0.dae` 提供，
没有独立的移动底座、驱动轮或轮关节；MoveIt 入口中的 `<link name="base_link"/>` 也只是空坐标节点。
重新展开原始 XACRO 并逐 link 对照后，原始 26 个 link 与导入前 25 个 link 的差异
仅为移除了不含视觉或碰撞几何的 `world`；23 处视觉网格引用全部保留，
所有保留 link 的视觉与碰撞定义一致。完整核查结果见 `generated/l1_air/chassis_audit.json`。

底盘控制软件单独放在 `xarm_chassis`。其中 V1.2.0 固件的
`mini_car/User/app/chassis_task.c` 第 162、205 行使用 `vy` 和 `vw`，
按 `(vy + vw)`、`(vy - vw)` 混合成两个电机通道，未将 `vx` 用于轮速分配。
这份固件表现为差速驱动逻辑，不能仅凭协议含有横移字段，就假定底盘支持横移。
用于核查的原文副本位于 `generated/l1_air/firmware_inspection/`。

2026-10-19 再核对：厂商 [L1 产品页](https://vlai.cn/l1.html) 明确标注“双轮差速底盘”，
与 fyp 上直接读取的 V1.1.0、V1.1.1、V1.2.0 三份原始固件一致；上位机的 `left/right`
只改变转向量 `vw`，所有动作均令 `vx=0`。使用文档中关于 `vx` 横移的表述与所附固件
不一致，不能据此推断支持直接横移。正式六动作采集符合此底盘类型。
差速底盘物理上允许同时前进和转向；本批次将两者分段是用户的离散采集要求。
底盘类型的确认不等同于轮径、轮距、质量、摩擦参数已完成实机标定。
本次核验记录见 `generated/l1_air/chassis_verification_20261019.json`。

代码中的里程计常量 `L=0.375` 还伴随额外的角度比例系数，
不能直接当作已确认的实测轮距；实机所刷固件、轮径、轮距及速度单位仍需确认。

目前能确认的是：这份完整 SDK 发布包没有提供所需底盘描述；发布方未在所查说明中解释省略原因。
场景选择 `Physics=none` 是保持机器人姿态的独立设置，不会隐藏底盘几何。

### 版本核查与独立机械资料

已下载官方 v1.0.0 完整 SDK，并验证其压缩包 SHA-256 与官方公布值一致。
两个完整 SDK 的全部 45 个模型及描述文件逐字节相同，`xarm_description` 中的全部
68 个文件也完全一致。公开 Git 仓库仅有 `v1.0.0`、`v1.2.0` 两个 tag，
当前 `l1_air` 分支指向 v1.2.0；两个 tag 的描述包没有差异。
因此回退到公开旧版 SDK 不会补出底盘；官方版本记录中的变更集中在 CAN/ROS 控制和固件。

官方发布记录标注该 SDK 基于 X1 v1.4.0。
对照另一个官方 `x_air_release` 仓库后，模型入口、两份机身 XACRO 及机身碰撞网格
均与本地 L1 SDK 字节一致。这支持 SDK 沿用了上半身模型描述的判断，
不能将有底盘控制模块等同于 URDF 已包含整机底盘。

另一个官方仓库 [mechanical-files](https://github.com/VLAIRobotics/mechanical-files)
在 2026-07-28 独立发布了 `L1/STL/l1.stl`。
已下载到 `assets/l1_air/mechanical-files/L1/STL/l1.stl`，保留其 README、LICENSE 和校验和；
文件为 55,330,784 字节，SHA-256 与官方值一致。
对 STL 表面进行独立检查后确认可见底盘和车轮，预览为 `outputs/l1_official_stl_inspection.png`。
这补充了前面的结论：**SDK 没有底盘描述，但厂商另有整机参考几何可用。**

该 STL 没有关节、驱动器、惯量或与 SDK 的装配变换；官方标注尺寸通常按毫米理解。
其 L1 与用户 L1 Air 具体硬件修订版的对应关系尚未确认。
组合版已从该 STL 提取底盘并补充简化碰撞，见上面的装配说明；速度控制和里程计尚未接入。

Isaac Sim 的固定/移动底座选项改变根 link 的固定关系，不会生成源 URDF 中不存在的底盘。
这次无需靠更换 Isaac 版本解决几何缺失；本次也没有对不同 Isaac 版本重复运行导入。
完整依据、校验和、Git 对比及来源链接见 `generated/l1_air/version_research/`。

## 验证与显示限制

加载后运行了超过 3 秒的 PhysX 模拟，组合依赖错误为零；地面射线确认命中厨房地板，约为 z=0。
地图由厨房碰撞体直接生成，并检查了出生点与样例目标点的原始栅格连通性。

当前主机会话的 NGX/DLSS 初始化失败，RT2 视口存在颗粒噪点。
USD、碰撞和地图验证不依赖这一降噪能力。用于 RGB 导航数据采集前，需要解决主机渲染降噪问题。

### XFCE 串流清晰度与帧率核查

`outputs/performance/diagnosis.json` 记录了本机会话的分层测量。
当前视频源为 1280×720，1920×1080 的 XFCE 桌面中实际被放大约 1.39 倍，
会使整个 Isaac 界面的文字和细节变软。启动日志显示 NGX context 初始化失败，
运行时 `/ngx/enabled=false`；缺少 DLSS Ray Reconstruction 时，RT2 光追画面还有明显颗粒。

客户端 HTML 虽请求 `fps:30`，服务端实际目标和 WebRTC 接收统计均为 60 FPS，
RTP 丢包为零；不能将这个客户端参数直接视为本次 30 FPS 瓶颈。
真实视口在默认 3 次光追反弹时约为 25.25 FPS，而应用更新约为 60 Hz。
在同一场景、同一相机、同一分辨率下，仅临时将最大反弹次数改为 1，
视口 FPS 统计约为 59.83，按不同渲染帧 ID 计数得到约 53.93 FPS。
这一对照表明光追负载是主要帧率瓶颈，减少反弹会降低间接光照和反射的保真度。
测试后已恢复最大反弹次数为 3，没有持久修改渲染配置。

Chrome 当前带有 `--disable-gpu`，XFCE/XRDP 显示模式为 50 Hz，
软件显示合成和外层远程桌面也有开销，但不是约 25 FPS 渲染结果的唯一解释。
后续优化应先排查 NGX/Vulkan 初始化，再匹配原生串流分辨率及交互渲染质量；
不能只提高分辨率或只改客户端 FPS 参数就期待同时获得清晰度和 60 FPS。

## 重新生成

`scripts/prepare_l1.py` 依赖 Python 的 `xacro`、`PyYAML`；
`scripts/build_scene.py` 依赖 OpenUSD 的 `pxr`；
`scripts/combine_l1.py` 还依赖 `numpy`、`scipy`、`trimesh`。
本次使用的临时工具环境位于 `/tmp/kitchen-nav-tools`。

```bash
cd /home/ubuntu/hyh/navigation
/tmp/kitchen-nav-tools/bin/python scripts/prepare_l1.py
/tmp/kitchen-nav-tools/bin/python scripts/build_scene.py
/tmp/kitchen-nav-tools/bin/python scripts/combine_l1.py
```

首次或重新转换机器人时，在 Isaac Sim Script Editor 通过 `runpy.run_path` 执行
`scripts/import_l1.py`，然后再执行场景构建脚本。导入器若发现已有输出，会创建带编号的新目录；
脚本会将新转换结果写入 `config/kitchen_nav.json`。
每次修改场景碰撞后，需通过 `scripts/scene_runtime.py` 的 `generate_map` 重新导出地图。

## 来源

- [Lightwheel Kitchen](https://github.com/LightwheelAI/Lightwheel_Kitchen)：CC BY-NC 4.0；本项目增加了导航所需的派生图层。
- [VLAIRobotics L1 Air SDK](https://github.com/VLAIRobotics/l1_air_release)：v1.2.0；保留原 SDK 的版权与各文件许可说明。
- [VLAIRobotics Mechanical Files](https://github.com/VLAIRobotics/mechanical-files)：L1 整机机械参考模型；保留原仓库 LICENSE。
