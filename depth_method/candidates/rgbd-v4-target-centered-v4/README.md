# rgbd-v4-target-centered-dev-v4

工作区区域保持、关联前缘近似正对、实时与长期射线地图、统一有界恢复、RGB-D与原始IMU／编码器测量融合。当前为开发候选。

统一入口 `depth_method/scripts/run_v4.py`；冻结入口本目录 `run.py`。配置 `source/depth_method/config/femto_depth_v4_target_centered_v4.json`。前缘偏航初始验收5度、目标主体水平中心5%、实体间距15～30厘米、期望20厘米、停稳0.5秒。独立工作区域审阅与原严格／实用评分分别记录。

`rgbd_v4/operable.py`编排阶段；`task_region.py`分离长期任务身份与当前测量；`edge_reference.py`选择关联工作区前缘；`dual_map.py`复用投影并管理近期证据、长期地图和逐高度清除；`recovery.py`记录失败方向和有界补看；`fusion.py`融合实测惯性／轮编码器且复核深度；`native_motion.py`提供仿真传感器边界，禁止导出世界位姿、绝对方向或命令积分。

原高度41.321～1035毫米、5厘米单图、4厘米余量和所有原生制动保持。单目标120仿真秒、两目标240秒，启动45秒。IMU理想仿真测量不构成硬件标定或实时验收；机械臂工作空间仍单列未验证。当前结果以评测回执为准。
