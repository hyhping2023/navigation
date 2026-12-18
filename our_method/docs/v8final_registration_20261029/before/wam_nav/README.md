# WAM-Nav 研究实验归档

完整实验与结论见 [详细 HTML 总报告](../reports/wam_nav_20261026/WAM_Nav_Experiment_Report.html)，工作区索引见 [AGENTS.md](../AGENTS.md)。总报告包含基础适配、1000 条并发补录与训练、两轮 RGB 闭环、四轮雷达融合、倒退诊断，以及末端精调 12 次有效执行；旧视频报告和数值证据集中保存在同一个归档目录。

当前证据支持保留 R16 SLAM 导航主线，先完善工位交接、几何精调与自主停车，暂缓继续训练精调模型。WAM 两轮 RGB test3 均全碰撞；雷达四轮尚无严格成功；精调几何伺服成功 1/3，学习 seed17／18 各 0/3。这些是反复使用旧厨房案例的开发证据，不是独立新场景测试。

本地实现仅复用冻结 DINOv2-small／SD1.5 VAE，导航模块最初本地初始化，没有加载作者 WAM-Nav 导航权重。InternData-N1 未获文件访问授权，当前训练基于自有数据。有效划分为 1149 train／原 27 val／原 24 test，与保留旧样例有 26 个空间 family 重叠。

## 保留的资产

- `wamnav/`、`scripts/`、`tests/`、`config/`：源码、检查与配置。归档源快照另在 `../reports/wam_nav_20261026/evidence/structured_evidence.zip`。
- `weights/dinov2_small/`、`weights/sd15_vae/`：固定版本的预训练主干。
- `weights/experiments_20261026/`：保留的研究 checkpoint、适配器及探针；完整 SHA256／旧新路径见归档 `archive_manifest.json`。旧加载位置有兼容软链接，严格父权重链保留。
- `data/kitchen_windows_v1/`、`data/kitchen_recollection_train1000_v1/`：原有效窗口导出与划分；外部原始 200＋1000 条录制不受清理影响。
- `data/policy_visits_round2_train_v1/`、`data/recovery_round3_v1/`、`data/recovery_round4_v1/`：实际 train 访问状态和专家恢复录制，从旧实验目录迁入，旧路径兼容。
- `sources/`、`recording_contract.md`：论文／发行核查回执、数据约定。

## 结果清理与复现

旧 `outputs/` 中逐帧评测渲染、复制场景、重复优化器状态和大体积可重建特征已清理；外置 WAM 训练工作目录亦按明确清单清理。原 R16 源码、结果和原始录制保留。历史完整视频仍可在归档 `history/` HTML 内离线播放，轨迹与命令日志保存在压缩证据中。原始逐帧评测 RGB／扫描已不逐文件保留，不能假定旧图表生成器可直接再跑。

重新训练先从保留的窗口／RGB 重新提取特征，使用新的缓存和输出目录；不要覆盖归档。正式基础策略仍可由原路径 `/home/data/huangyehua/navigation_training/wam_recollection1000_20261025/training_run/full/best.pt` 加载，SHA256 为 `a645b878ef8e195ab1485608180d177a8402b98931ceba0d8b869f0d3b69ee2b`。它属于尚未通过避障验收的研究模型。

在本目录运行 `.venv/bin/python scripts/status.py` 可查看归档状态；`PYTHONPATH=. .venv/bin/python -m pytest -q tests` 检查保留源码。重建总报告用 `scripts/build_experiment_archive_report.py`，只读取归档证据，不运行模型或改动旧评分。

具体删除清单、空间变化和验证见归档 `inventory_before.json`、`cleanup_receipt.json`、`disk_usage_before_after.json`、`report_browser_validation.json`。旧 README 与工作流配置原文已保留在归档 `evidence/previous_wam_README.md`、`previous_workflow.json`。
