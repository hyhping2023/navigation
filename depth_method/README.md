# RGB-D 深度导航

[返回项目首页](../README.md) · [V6 仿真定版](releases/v6-sim/README.md) · [V5 自主导航](releases/rgbd-v5final/README.md) · [V4 定位与停靠](releases/rgbd-v4final/README.md)

## 从发现目标到再次到访

以案板 → 洗手台 → 案板为例，V5 在同一轮导航中保留地图和物体记忆。V6 在这条路线的回放中验证相机升降后能否继续把观测投到同一张地图上。

| 环节 | 处理方式 | 实现 |
|---|---|---|
| 调整视角 | V6 搜索时把肩部相机升至 1.50 米。接近时根据目标高度和水平距离调整光心，最低约 0.959 米，最大升降速度 0.03 米/秒。 | [LiftProfile](releases/v6-sim/source/rgbd_v6/lift.py) |
| 对齐 RGB 与深度 | 深度相机下俯 35°，RGB 相机下俯 29°。分别按两路曝光时间插值升降反馈，用各自外参把观测转换到底盘坐标系。 | [曝光与坐标变换](releases/v6-sim/source/rgbd_v6/lift.py) · [点云融合](releases/v6-sim/source/rgbd_v6/perception.py) |
| 建立物体记忆 | SAM3 每 3 秒按[提示词表](releases/rgbd-v5final/source/depth_method/rgbd_v5/survey.json)巡查。深度足够时保存目标坐标，深度不足时保留观察位置和方向。 | [物体记忆](releases/rgbd-v5final/source/depth_method/rgbd_v5/memory.py) |
| 返回工作区 | V5 优先尝试已知观察位或上次成功进入的位置。到附近后重新确认目标和实测前缘，再对正并接近。 | [转移策略](releases/rgbd-v5final/source/depth_method/rgbd_v5/policy.py) |

在 [V6 回放记录](releases/v6-sim/evidence/approach_validation.json)中，机器人在第 30 秒已有洗手台的方向线索，第 63 秒得到带坐标的候选。第 70 秒切换到洗手台时，两条记录都可用。第 130.8 秒返回案板时，也已有第 81 秒记录的案板坐标。

## 选择运行入口

| 目标 | 版本登记 | 启动脚本 |
|---|---|---|
| 复现肩高相机与语义地图回放 | [v6-sim](v6_sim_selection.json) | [run_v6_sim.py](scripts/run_v6_sim.py) |
| 运行带记忆的自主导航 | [rgbd-v5final](v5_final_selection.json) | [run_v5final.py](scripts/run_v5final.py) |
| 检查定位、规划和停靠基线 | [rgbd-v4final](v4_final_selection.json) | [run_v4final.py](scripts/run_v4final.py) |

定版入口读取 `releases/` 中登记的源码。开发时可在 [rgbd_v6](rgbd_v6/) 和 [rgbd_v5](rgbd_v5/) 中迭代。修改开发目录不会自动改变定版入口加载的代码。

## 复现 V6 回放

从仓库根目录运行。仅使用 Git 中的文件也可执行[离线单元测试](../README.md#运行-v6-单元测试)。完整回放还需准备以下环境。

- **导航环境**需要 Python 3.11 或更高版本、适配 GPU 的 PyTorch 和[导航依赖](../our_method/requirements.txt)。示例中的 `python` 指已激活的导航环境。
- **共享文件**包括 SAM3 源码、SAM3.1 权重、场景层和纹理。[发布清单](releases/v6-sim/release_selection.json)的 `dependencies` 字段列出路径及 SHA-256。缺失或内容不符时，`verify` 会报告首个异常文件。
- **渲染环境**使用 Isaac Lab 3.0、Isaac Sim 6.2 和 RTX。启动器通过 Docker 调用容器，默认容器名为 `team-gpu7`，可用 `--container` 指定。容器需要能访问相同的项目路径，并提供[启动脚本](releases/v6-sim/source/scripts/run_v6.py)中 `container_command` 使用的环境文件和 Python 解释器。

```bash
python depth_method/scripts/run_v6_sim.py verify
python depth_method/scripts/run_v6_sim.py transfer --recorded-odometry \
  --output depth_method/run/v6_sim_case12 --gpu 0 --sam-gpu 1
```

每次运行请指定一个尚不存在的输出目录。`--gpu` 选择渲染设备，`--sam-gpu` 选择分割设备。结果包括逐帧记录 `approach_validation.json`、物体记忆 `semantic_memory.json` 和栅格地图 `semantic_map.npz`。

`transfer` 始终沿已记录的底盘轨迹取景。`--recorded-odometry` 使用 V5 的定位估计，去掉该参数可以测试 V6 独立定位。独立定位在本次[起步转向测试](releases/v6-sim/evidence/localization_probe.log)中于 1.4 秒首次失跟。需要由策略实时控制底盘时，请使用 [V5 闭环入口](releases/rgbd-v5final/README.md)。
