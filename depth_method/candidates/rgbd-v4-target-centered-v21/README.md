# v21：目标表面关联、统一几何与恢复生命周期

独立候选 `rgbd-v4-target-centered-dev-v21`，继承 v20。默认最终版仍为 v17。修复 v20 审查发现的六项问题，历史候选、场景和导航结果保持。

1. 前缘只能来自已通过原深度聚类与实例关联的目标表面，并由当前深度支持；保留语义采样时间和图锚点，拒绝邻近无关联平面作为后备。地图仍接收全部原有效深度。
2. 局部对正与后续观察位规划共用同一前缘参考。实质几何修订释放依赖它的路径和恢复动作，已执行进场轨迹保留用于退出。两次独立停稳深度及原 2 秒时效保持。
3. 阶段 2 裁切补看、重观测和整机脱困共用动作生命周期；选中、发出、接收器实际应用和结束分开记录。认证请求之后收到匹配非零应用反馈才计一次，等待与拒绝不计数；原三次预算和无进展终止保持。阶段 3 已执行轨迹退出沿用原有控制。
4. 整机脱困按原 1.5 cm 终点容差依次检查最短可行长度，最大仍 24 cm，前移或后退速度仍 3 cm/s；终点要求外接圆恢复净空。
5. 运动执行统一使用原全高度整机包围、4 cm 余量、连续覆盖和全部提前制动认证。外接圆用于选路、观察位和脱困终点，不再额外否决已经认证的小角度动作；未知、过期、待校正、障碍、定位交接和倒车权限保持。
6. 当前控制入口直接继承 `WorkareaControl → TargetCenteredPolicy`，移除 v18→v19→v20 的观察覆盖链；删除两个闲置计数字段及八个失效补看／深度桥接配置。旧实现仅保留用于历史版本复核。

没有新增数值配置项、训练或 VLM。深度量程、评分、任务预算和定位门限保持。

## 验证

502 份登记来源；完整工程检查 **2434/2434**，包含原 2391 项和新增 43 项。旧测试逐字保持，无过滤、跳过或豁免。历史数据回放与限制见 [独立实现报告](../../outputs/v4_unified_rules_20261116_v21/index.html)。本轮导航 0、模型调用 0；尚未验收 v21 完整闭环、实际后退、实时或硬件运行。

```bash
our_method/.venv/bin/python depth_method/candidates/rgbd-v4-target-centered-v21/run.py --mode verify
our_method/.venv/bin/python depth_method/candidates/rgbd-v4-target-centered-v21/check.py --output <新工程目录>
our_method/.venv/bin/python depth_method/candidates/rgbd-v4-target-centered-v21/run.py --mode prepare --case-id kitchen20_12 --gate-receipt <工程目录>/engineering_gate.json --output <新任务目录>
```

Sim 6.2 显式入口为 `run_sim62.py --output <准备目录>/runs/kitchen20_12`。任务准备后须用 `depth_method/compat/isaaclab3_sim62/scene_adapter.py` 在 Sim 6.2 Python 环境完成离线 USD 组成，再通过运行预检、相机及语义服务接入。共享批处理仍指向 v17。

下一次闭环审计必须显式识别 v21：检查 `surface_association` 的语义与当前深度来源、`geometry_version` 和 `geometry_events`、`recovery` 的应用反馈计数及 `stage2_reverse` 的短途倒车权限，并重放全部原生整机／提前制动。旧审计器对每个动作强制外接圆或将“发出请求”当“实际执行”的假设不适用于此候选。
