# v6-sim

V6 仿真定版，供后续 Reality 接入对照。发布包冻结升降感知、SAM3 低频巡查、长期物体记忆、深度配色、肩高相机资产和 case12 回放输入。共享厨房 USD、纹理、V4/V5 源码和 SAM3.1 权重通过 SHA-256 绑定。运行需要当前工作区的共享资产、导航 Python 环境和支持 RTX 的 team-gpu7 容器。渲染环境为 Isaac Lab 3.0 / Isaac Sim 6.2。

## 仿真参数

| 参数 | 定版值 |
|---|---|
| 相机安装 | 光心与双肩轴心平齐 |
| 下俯角 | 深度 35°，RGB 29° |
| 光心范围 | 0.959422～1.500 米 |
| 搜索光心高度 | 1.500 米 |
| 升降限速 | 0.03 米/秒 |
| SAM3 场景巡查 | 每 3 秒 |
| 深度图 | 光轴 Z 深度，固定 0.25～2.88 米，黄色近、紫色远、黑色无效 |

## 运行

在工作区根目录执行。复跑使用新的输出目录，GPU 参数可按当前资源选择。

```bash
our_method/.venv/bin/python depth_method/scripts/run_v6_sim.py verify
our_method/.venv/bin/python depth_method/scripts/run_v6_sim.py transfer --recorded-odometry --output depth_method/run/v6_sim_case12 --gpu 0 --sam-gpu 1
```

`transfer` 沿原连续底盘轨迹生成新的 V6 RGB-D。加 `--recorded-odometry` 后，地图使用原 V5 的传感器定位估计。还可运行 `capture`、`evaluate` 和 `approach` 验证升降取景和单段接近。

## 验证结果

原 case12 案板 → 洗手台 → 返回案板的完整回放包含 905 帧、61 次巡查和 22 条最终物体记忆，其中 15 条带坐标。两次切换各有一条带坐标的目标记忆。独立 V6 RGB-D 定位在起步转向 1.4 秒首次失跟。自主底盘转移与升降联动仍待闭环验证。[完整报告](evidence/index.html) · [失跟记录](evidence/localization_probe.log)

## Reality 接入的数据边界

- `Exposure.from_feedback` 消费同一时基的 RGB、深度和两组柱位反馈。每组反馈须夹住对应曝光时间。线性插值的最长反馈间隔为 0.10 秒。
- `Exposure.depth_to_base` 和 `Exposure.rgb_to_base` 提供曝光时刻的相机外参。Reality 需要实测两路相机内外参、立柱反馈与光心高度的映射，以及装机状态下的升降限位。
- `HeightAwareSemanticMemory.observe_survey` 使用对应曝光的图像掩码、柱高和底盘位姿。带有效深度的条目存地图坐标，远处条目存观察位和朝向。输出使用 `semantic_memory.json` 和 `semantic_map.npz`。
