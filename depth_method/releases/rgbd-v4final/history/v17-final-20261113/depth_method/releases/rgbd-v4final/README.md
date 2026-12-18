# 深度导航最终冻结版 rgbd-v4final

用户于2026-11-13指定当前 v17 为最终版。485份运行源码、全部参数与原2284/2284工程回执固定，源码 SHA256 清单与原候选相同。最终登记为 [v4_final_selection.json](../../v4_final_selection.json)，入口 [run_v4final.py](../../scripts/run_v4final.py)；原 run_v4.py 同样进入此最终版。

当前 v17 已通过完整工程检查，尚无完成的导航结果。唯一一次启动在导航帧0、运动0、SAM推理0时因仿真机临时启动 Python 缺失失败；本次定版没有追加导航，也未把初始化失败改成成功。该启动环境已恢复，未来运行仍需新目录及匹配来源的工程回执。

上一版 v16 的同一 case12 案板→洗手台三次冻结运行按当前工作面合同3/3、原实用3/3、原严格0/3，接触0；耗时204.6／172.9／175.9仿真秒。它们是上一版且只有1个初态，不是 v17 或20例验证。[三次完整视频、SAM、点云与地图](../../../classroom_scene/evaluations/kitchen20_v4_operable_20261113_v16_stability/index.html)。

机器人采用单固定Femto RGB-D、SAM3.1、实测IMU／轮编码器辅助的平面关键帧SLAM。41.321～1035毫米实体高度区间内的实测终点构成障碍；射线穿过柱体而终点在外构成自由观测，形成5厘米单2D图，保留4厘米水平余量，未知不自动通行。当前地图 scanned_kitchen_v1、任务 scanned-kitchen20-v2、17灯EV+6保持。

阶段一默认起点证书允许环视；阶段二按整车外接圆快速接近，首次承诺正式预停靠终点后普通路线重连只修路线，临时补看位另行管理，选点联合考虑实测目标视野与进场；阶段三在停稳观测与当前深度支持下短距离进场，保持前缘近似正对、图像居中、间距15～30厘米及0.5秒停稳。转移按认证的实走轨迹返回宽裕观察位再接续目标。单目标120秒、双目标240秒、启动45秒；碰撞、定位、制动及各原评分均保持。实时、硬件、机械臂与广泛初态稳定性尚未验收。

运行及核验：

```bash
our_method/.venv/bin/python depth_method/scripts/run_v4final.py --mode verify
our_method/.venv/bin/python depth_method/scripts/run_v4final.py --mode prepare --output depth_method/run/final_case12 --case-id kitchen20_12
```

verify 和 prepare 不启动模型或运动。最终入口实际调用原已冻结 v17 入口，避免重命名破坏来源／工程回执绑定；releases/rgbd-v4final/source 是该固定源码的引用。旧 depth_method/final_selection.json 和 rgbd-v2final 入口仅为冻结继承依赖及历史复现保留，不代表当前 V4 最终选择；雷达 v8final 独立保持。

按本次用户要求清理旧深度教室实验中的大体积视频、逐帧RGB-D／点云／地图及重复运行快照。历史成绩、失败与来源摘要保留；已清理实验不可重放。当前地图预检、v17完整工程与初始化失败、v16三次完整证据、冻结算法源码、原始场景／模型、雷达、memory 和 WAM 不在清理范围。[清理计划](cleanup_plan.json)与[实际回执](cleanup_receipt.json)记录精确范围和数量。
