# RGB-D v5 最终版

`rgbd-v5final` 固定 2026-11-19 实跑通过的 v5。发布包包含 7 份 v5 运行源码与配置及原启动器。整车运动、定位和规划继续使用按 SHA-256 固定的 rgbd-v4final。新任务准备后每次启动都会核对冻结源码。[发布登记](release_selection.json)

Isaac Lab 3.0 与 Isaac Sim 6.2 RTX 的 case12 从原始起点连续执行案板 → 洗手台 → 案板。三段分别在 69.8、130.7、180.9 仿真秒通过使用验收，碰撞接触 0 次。返回时机器人沿记忆路线行驶，重新确认当前目标和实测前缘，并从上次成功使用的进入位继续对正和近距接近。[完整闭环报告与视频](../../outputs/v5_service_staging_20261119/index.html)

本次定版复用上述闭环，覆盖一个仿真场景。跨场景与实机验收待做。

## 使用

```bash
our_method/.venv/bin/python depth_method/scripts/run_v5final.py --mode verify
our_method/.venv/bin/python depth_method/scripts/run_v5final.py --mode prepare \
    --case-id kitchen20_12 --output depth_method/run/v5_final_case12
```

用 Sim 6.2 环境中的 `depth_method/compat/isaaclab3_sim62/scene_adapter.py` 为新输出解析场景，再用最终版入口的 `--mode check --output <单任务目录>` 校验。实际执行使用同一入口的 `--mode worker --output <评测目录> --gpu <语义卡号>` 和 `--mode native --output <单任务目录>`。历史开发版准备的输出由对应的开发入口读取。
