# V6 下俯相机仿真资产

本目录保存横装 Femto Bolt 的 V6 配置。深度光轴下俯 35°，RGB 光轴下俯 29°，固定角度闭环的光心高度为 0.98 米。升降实验从同一装配层出发，按每帧柱位更新上身和相机位置。

| 文件 | 用途 |
|---|---|
| `mount.usda` | 在最强子层覆盖两支相机和外壳代理的安装角度 |
| `camera.json` | V6 运行时外参配置 |
| `self_depth.npy` | 35°、0.98 米固定姿态的自遮挡深度模板 |
| `self_depth_source.json` | RTX 标定输入、范围与来源 SHA-256 |

固定角度 case12 以已验证的 v5final 导航栈运行，使用 V6 装配层与同角度的自遮挡模板。正式闭环入口为 `depth_method/scripts/run_v6_angle_case.py`。独立 V6 升降取景入口为 `depth_method/scripts/run_v6.py`。
