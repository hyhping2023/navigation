# 深度导航最终版 rgbd-v4final

2026-11-18 固定最后实跑的 v38 `guarded_fridge_offset`。`run_v4.py`、`run_v4final.py` 和 Sim 6.2 入口都使用同一份[发布登记](release_selection.json)。566 份源码、2671 项已通过的工程结果和实跑调度适配器按 SHA-256 固定。

冰箱 SAM 提示词为 `white mini fridge`，阈值 0.45。阶段二优先选择正对停靠位，只有正对候选均受通行条件阻塞时，才允许在靠近中心的位置偏置停靠，再执行阶段三。冻结仿真使用 Isaac Lab 3.0、Isaac Sim 6.2、RTX 相机和 PhysX。

连续 case12 从同一初态依次前往案板、洗手台和冰箱。前两段通过使用验收。冰箱在 185.7 仿真秒降级停稳，横向偏差 21.39 厘米，超过 15 厘米上限。整例使用验收 0/1，接触 0 次。[完整闭环报告和内嵌视频](../../outputs/v4_three_goal_20261118_v38_guarded_offset/index.html)。

## 入口

```bash
our_method/.venv/bin/python depth_method/scripts/run_v4.py --mode verify
our_method/.venv/bin/python depth_method/scripts/run_v4.py --mode prepare \
    --case-id kitchen20_12 --output depth_method/run/final_case12
```

单独指定 case12 默认准备三目标连续任务。加 `--original-case12` 可以准备原案板→洗手台任务。批量准备保留登记中的原任务序列。

新任务完成场景编排后，可用 `run_v4final_sim62.py --check-output <单任务目录>` 校验源码、配置和仿真准入。准备与静态校验都不会启动仿真、模型或运动。实际执行使用 Sim 6.2 环境，在相机和语义服务就绪后以 `run_v4final_sim62.py --output <单任务目录> --device cpu` 运行。发布登记记录了实跑使用的相机模板、工程回执、原始结果和适配器指纹。

[原 v17 最终版归档](history/v17-final-20261113/archive_sha256.json)保留定版前的登记、入口及报告。
