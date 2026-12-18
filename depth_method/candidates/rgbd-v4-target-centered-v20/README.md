# v20：近处前缘确认与受限退让

独立候选 `rgbd-v4-target-centered-dev-v20`，继承 v19。默认最终版仍为 v17；v19 失败结果、来源和报告保持。

本次针对 case12 暴露的两处问题：案板使用有偏差的旧前缘误判到达；当前位置外接圆受阻后，重观测请求被同一检查拒绝，仍连续消耗恢复次数。

- 前缘拟合复用已有深度表面法线／不连续点过滤，排除水平桌面内部点。地图和碰撞检查仍使用全部原始有效深度。
- 临近工作区后，两份独立停稳观测确认局部前缘；一个有效窗口内保持参考，原 2 秒时效到期后重新确认。旧地图方向不能单独授权到达，原 5°／间距／居中／停稳评分保持。
- 阶段 2 当前外接圆受阻时，先停车，再检查最长 24 cm、速度 3 cm/s 的短直线前移或后退。目标位置必须恢复原外接圆净空，沿途使用原整机包围和连续覆盖余量；每个非零指令仍通过当前地图、原定位交接以及全部提前制动检查。普通通行继续要求外接圆。
- 被拒绝的重观测请求不消耗恢复次数；短途动作首次发出认证非零指令记一次。转向超时不再标为完成。原恢复次数和无进展时间限制保持。

无新增数值配置项；复用原距离／速度上限，未改深度量程、地图生成、4 cm 机身余量、定位门限、场景／材质或任务初态。没有模型训练或 VLM 接管。

## 验证与入口

496 份登记来源；完整工程检查 **2391/2391**（原 2353 项与新增 38 项），原测试逐字保持，无过滤、跳过或豁免。实际旧记录的组件验证及限制见 [实现报告](../../outputs/v4_edge_recovery_20261116_v20/index.html)。未新增导航或模型调用，完整闭环及后退实际执行尚未验收。

```bash
our_method/.venv/bin/python depth_method/candidates/rgbd-v4-target-centered-v20/run.py --mode verify
our_method/.venv/bin/python depth_method/candidates/rgbd-v4-target-centered-v20/check.py --output <新的工程检查目录>
our_method/.venv/bin/python depth_method/candidates/rgbd-v4-target-centered-v20/run.py --mode prepare --case-id kitchen20_12 --gate-receipt <检查目录>/engineering_gate.json --output <新的任务目录>
```

Sim 6.2 显式执行入口为 `run_sim62.py --output <准备目录>/runs/kitchen20_12`；仍须启动相机与语义服务并通过实际运行预检。共享默认批处理保持 v17。

未来运行审计必须显式识别 v20：局部到达方向来自 `local_surface_edge`，短途退让权限由 `body_recovery` 界定，反向指令另受 `stage2_reverse` 约束，仍需重放全部原生整机／提前制动分支。不能直接使用写死 v19 并对每个阶段 2 动作强制外接圆的旧独立审计器。
