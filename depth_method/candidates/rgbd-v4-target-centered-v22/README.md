# v22 连续补看与工作面观测候选

独立候选；默认最终版仍为 rgbd-v4final / dev-v17。继承 v21 的目标关联前缘、统一几何参考、实际接收器反馈计次、短途前后脱困及原整机连续覆盖与全部提前制动检查。

本次修复：

- 工作面提取统一用于裁切、中心与表面深度。裁切把手不能自行证明工作面完整：需要此前原始实例完整观测的范围投影覆盖检查，并保留当前深度、原实例关联和两次停稳一致确认。真实工作面裁切、上下边界裁切、没有完整祖先的裁切仍不提交几何。裁切来源不能反向缩小完整范围祖先；不写自由地图。
- `view_turn` 改为一次有界连续补看。到观察位后保留计划朝向，整次操作首次被接收器实际应用才计一次。原角速度上限 0.2 rad/s、三次恢复总次数保持；操作使用已有 24 秒局部操作上限，普通 `reobserve` 仍为 3 秒。到达朝向但没有新鲜有效工作面观测会记录未解决，不能标为补看成功。
- 等待前缘时也开放实际停稳窗口。观察位置已到达后的几何刷新撤销旧规划，保留就地观察阶段。等待恢复冷却时保持停车，不掉入毫米级 XY 重规划。
- 计划朝向只用于补看；最终进场和到达仍要求原两份独立停稳深度与原 2 秒前缘有效期。原量程、定位门限、4 cm 机身余量、地图时间与到达评分保持。新增数值配置项 0。

当前单一控制类 `rgbd_v4.observation_policy.ObservationPolicy` 直接继承 `WorkareaControl`；没有叠加旧补看控制继承链。旧版本模块与原测试保留供回归。

## 验证与入口

506 份登记来源，完整工程门 2469 / 2469（原 2434 + 新增 35），原测试逐字保持，无过滤、跳过或豁免。

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 our_method/.venv/bin/python depth_method/candidates/rgbd-v4-target-centered-v22/run.py --mode verify
```

准备新输出须显式指定 `--mode prepare --case-id kitchen20_12 --gate-receipt depth_method/outputs/v4_observation_episode_20261117_v22/engineering_01/engineering_gate.json --output <新目录>`，并绑定当时最新运行登记。当前准备目录 `depth_method/outputs/v4_observation_episode_20261117_v22/prepared_case12/` 已完成 Sim 6.2 离线场景组成，原 case12、RTX / PhysX、240 秒总预算。`run_sim62.py` 为候选独立执行入口；共享批处理仍为 v17。

[修复证据与限制](../../outputs/v4_observation_episode_20261117_v22/index.html)。本轮只有工程测试、旧帧模块回放、独立旧状态动作检查和离线准备；没有执行新导航或模型调用。旧状态中返回的动作未执行，后续旧帧不是新动作结果。v22 完整闭环、实际后退、到位精度、实时与硬件仍未验收。实际导航审计器必须显式支持 v22 的连续补看、工作面完整祖先与接收器反馈计次，不能按 v21 的每段 0.22 rad / 3 秒视图动作作判据。
