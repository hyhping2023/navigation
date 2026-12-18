# Navigation · L1 Air 厨房导航与操作评测

L1 Air 在厨房里依次前往案板、洗手台，再返回案板。第二次找案板时，机器人可以根据长期地图规划返回路线，复用上次成功进入工作区的位置，再用当前的 RGB-D 观测确认目标、对正和停靠。

这个仓库包含 L1 Air 的室内导航、仿真场景、厨房操作评测和模仿学习代码。**复现自主导航请从 V5 开始，研究相机升降和跨高度感知请从 V6 开始。**

[深度导航架构与运行方式](depth_method/README.md) · [V6 回放报告](depth_method/releases/v6-sim/evidence/index.html) · [厨房任务与评分](kitchen_benchmark/kitchen_eval/README.md)

## 当前版本

| 版本 | 用途 | 已验证范围 |
|---|---|---|
| [v6-sim](depth_method/releases/v6-sim/README.md) | 肩高相机自适应升降、逐帧外参补偿、SAM3 物体记忆 | 沿 V5 底盘轨迹重新渲染 905 帧 RGB-D，完成 61 次巡查，保留 22 条记忆，其中 15 条有地图坐标 |
| [rgbd-v5final](depth_method/releases/rgbd-v5final/README.md) | 根据长期记忆在工作区之间往返 | 仿真 case12 案板 → 洗手台 → 案板，三段均通过使用验收，耗时 180.9 仿真秒，碰撞接触 0 次 |
| [rgbd-v4final](depth_method/releases/rgbd-v4final/README.md) | V5 复用的定位、路径规划和近距停靠 | 案板和洗手台通过使用验收，冰箱横向偏差超限 |
| [v8final](our_method/README.md) | 独立的雷达导航方案 | 使用 C1 激光雷达定位建图，结合 RGB 语义识别目标 |

**V6 多目标回放使用了 V5 的底盘轨迹和定位估计。** 单独使用 V6 RGB-D 定位时，机器人在起步转向的第 1.4 秒首次[丢失跟踪](depth_method/releases/v6-sim/evidence/localization_probe.log)。升降与底盘联动的自主闭环、跨场景稳定性和实机表现仍待验证。

## 快速开始

以下操作均从仓库根目录开始，无需 GPU、模型权重或 Isaac Sim。克隆时请保留 Git 符号链接，V4 的发布入口通过链接引用冻结源码。

### 查看完整回放

下载 [HTML 报告](depth_method/releases/v6-sim/evidence/index.html) 后用浏览器打开，视频已嵌入。也可以直接查看[目标切换和相机高度记录](depth_method/releases/v6-sim/evidence/approach_validation.json)与[物体记忆](depth_method/releases/v6-sim/evidence/semantic_memory.json)。

### 运行 V6 单元测试

在 Linux 和 Python 3.12 下运行以下命令。8 项测试覆盖升降限速、曝光时刻的高度插值、点云坐标变换、地图更新、深度配色与物体记忆。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==1.26.4 scipy==1.13.1 opencv-python-headless==4.10.0.84
python -m unittest discover -s depth_method/releases/v6-sim/source/tests -v
```

### 试用厨房任务评分器

评分器只需 Python 标准库。下例先列出 20 个操作任务，再对一条出现失误并成功恢复的示例轨迹评分。

```bash
cd kitchen_benchmark
python3 -m kitchen_eval list
python3 -m kitchen_eval score --example recover
```

## 仿真与开发

完整回放使用 Isaac Lab 3.0、Isaac Sim 6.2 和 RTX 相机。仓库保留了源码、配置和 V6 回放样例。SAM3.1 权重、第三方运行库、大型 USD 场景和纹理需要另行准备。请按[深度导航运行说明](depth_method/README.md)核对依赖后再启动仿真。

| 目录 | 内容 |
|---|---|
| [depth_method](depth_method/README.md) | RGB-D 导航、长期地图、历代候选与冻结版本 |
| [classroom_scene](classroom_scene/) | 扫描厨房场景与 [20 个导航任务](classroom_scene/tasks/scanned_kitchen_blackboard_v2/cases20.json)，含 8 个冷启动和 12 个连续转移任务 |
| [kitchen_benchmark](kitchen_benchmark/kitchen_eval/README.md) | 厨房操作任务、仿真执行和离线评分 |
| [kitchen_bowl_data_v1](kitchen_bowl_data_v1/README.md) · [kitchen_bowl_pitch35_v1](kitchen_bowl_pitch35_v1/README.md) | 小碗示范采集、相机角度实验与 [B1 模仿学习](kitchen_bowl_data_v1/training/b1_il_20261216_r1/README.md) |
| [vlm_memory_lab](vlm_memory_lab/README.md) | VLM 选择分段动作、几何验证和记忆实验 |
| [our_method](our_method/README.md) · [apexnav](apexnav/kitchen_adapter/README.md) | 雷达导航与 ApexNav 厨房适配 |
| [three_room_scene](three_room_scene/README.md) · [legacy_navigation](legacy_navigation/README.md) | 三房间场景与早期 RGB-D 导航训练 |
