# v25 水龙头锚点入口修复

继承 v24 水龙头跟踪和停稳交接，实现不变。补齐实际 TargetCenteredPolicy 入口对当前任务、当前图像的独立水龙头观测投递。v24 的首次正式执行因漏传观测而未启用锚点，保留为接线失败；v25 独立登记与执行。

2523 项完整工程检查；原地图、定位、运动认证、数值配置和最终评分保持。显式入口 run.py、run_sim62.py。结果与两次执行说明见 classroom_scene/evaluations/kitchen20_sim62_transfer12_v25_20261117_v1/index.html。默认仍 v17。
