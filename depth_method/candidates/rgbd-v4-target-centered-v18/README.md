# 停稳完整观测更新与阶段 2 后退：v18 候选版

这是从最终版 v17 分出的独立候选，不修改 `rgbd-v4final` 的默认选择。

实现的变化：

- 检测接近画面任一边缘时只提供方向线索，不建立正式目标几何；复用原有的小角度转向、短距离补看及恢复预算。
- 停稳后，两次独立且一致的完整观测提交目标。一个停稳窗口只提交一次，避免逐帧跳动。裁切旧参考不能以距离偏差阻止首次完整重建；已有完整参考继续执行原实例关联检查。
- 目标几何发生实质变化时，同时释放旧观察位、前缘和待执行恢复动作，保留已消耗的恢复预算。阶段 3 已提交的局部进场参考仍保持。
- 阶段 2 的短路径可以倒车，复用原小范围距离和探索速度。运动检查沿用整机包围体、4 厘米余量、定位交接、执行时限与所有提前制动分支。
- 规划和运动检查使用同一套近期／长期地图证据及原始时间。长期地图无需每次重新扫描；当前障碍、未知区、过期证据和待校正格仍不可通行。

未新增数值配置项，未训练／接入 VLM。修改清单和来源见 `release.json` 与 `source_sha256.json`。

验证与任务准备（在项目根目录执行）：

```bash
our_method/.venv/bin/python depth_method/candidates/rgbd-v4-target-centered-v18/run.py --mode verify
our_method/.venv/bin/python depth_method/candidates/rgbd-v4-target-centered-v18/check.py --output <新的工程检查目录>
our_method/.venv/bin/python depth_method/candidates/rgbd-v4-target-centered-v18/run.py --mode prepare --case-id kitchen20_12 --gate-receipt <检查目录>/engineering_gate.json --output <新的任务目录>
```

Sim 6.2 显式执行入口为 `run_sim62.py --output <任务目录>/runs/kitchen20_12`，使用原 Sim 6.2 环境，并按已有流程准备场景、相机和语义服务。共享批处理器仍是 v17 入口，不能直接用它发起 v18。

本轮完整工程检查 2324/2324 通过；case12 原始观测回放验证了裁切参考可被停稳完整观测更新。已准备一份新 case12，但尚未执行完整闭环，不将离线回放记为导航成功。

报告：`depth_method/outputs/v4_view_refresh_20261116_v18/index.html`。
