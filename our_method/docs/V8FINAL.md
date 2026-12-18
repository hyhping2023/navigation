# v8final：唯一当前雷达版

2026-10-29 用户将已确认的 `v7.6-r16-targeted-startup-observations-v15` 正式统一命名为 **`v8final`**。唯一当前发布登记为 [final_selection.json](../final_selection.json)；原 v15 仅表示来源修订，不是并列可选的当前版本。

| 用途 | 当前入口 |
|---|---|
| 默认配置 | [config/method.json](../config/method.json) |
| 唯一版本配置 | [config/method_v8final.json](../config/method_v8final.json)，与默认配置逐字一致 |
| 正式启动器 | [scripts/run_v8final.py](../scripts/run_v8final.py)，固定加载此配置 |
| 版本与来源校验 | [v8final_validation_20261029.json](v8final_validation_20261029.json) |
| 原v15选择登记 | [v15_selection_20261028.json](v15_selection_20261028.json)，原样保留 |
| 继承证据 | [2026-10-28四例报告及8段视频](../outputs/startup_information_20261028_v5/index.html) |

## 实现与三阶段

相对 v15，仅把配置中的 `method_revision` 改为 `v8final`。126份冻结运行源码和算法参数保持一致；新启动器仅固定版本入口，复用原开发复测执行器。

1. 起步寻点与完整环视：安全起点直接环视，受限起点停稳读取真实C1观测，联合比较小角度补扫和有界前进／后退，完成环视后交接。
2. 探索与目标导航：C1负责定位、占据图、路径、车体扫掠和制动，RGB语义引导搜索与目标确认；撤销第一阶段的倒车权限。
3. 位置与姿态对齐：使用稳定的目标关联边缘和当前视觉中心，执行有界位置纠正、朝向对齐及停稳复检。

保留30秒启动仿真上限、45厘米半径、60厘米总平移、20厘米倒车、6次补扫／1.6 rad、4次移动及2次倒车机动。原生租约、全部提前刹停检查与禁止将预测可见性写入自由地图的约束保留；搜索软墙钟预算不等于硬实时保证。

## 运行与版本范围

以下在 `our_method/` 中运行。准备任务不启动Isaac Sim或策略推理：

```bash
PYTHONPATH=. .venv/bin/python scripts/run_v8final.py --prepare-only --output outputs/v8final_new
```

完整执行使用全新目录，默认四个策略GPU与四个Isaac Sim GPU：

```bash
PYTHONPATH=. .venv/bin/python scripts/run_v8final.py --output outputs/v8final_new --policy-gpus 0 1 2 3 --sim-gpus 4 5 6 7
```

已准备清单可用 `--execute-only` 执行，但其配置必须与当前 v8final 完全一致。通用策略服务 `python -m rgbnav.server` 默认读取同一份 `config/method.json`。旧启动器、`method_r16_startup_escape.json`、`method_r16_final.json`、旧十例／24例清单及 `our_method_startup_*` 副本只供历史或研究追溯，不能当作另一个当前版本。

## 成绩与来源边界

本次没有新增仿真或重新评分，v8final继承的实现证据仍是 v15 的4个已查看旧起点：完整环视交接3/4，完整导航严格0/4、实用2/4、碰撞0/4。原476项工程测试、570条非零启动指令认证、126份运行源码及8段视频均有原始出处。2026-10-29 更名后的476项回归测试全部通过，正式入口已通过四例任务冻结检查，均未启动新仿真；当前登记检查与来源证据分别记录在新的校验文件。

049后续 `docking_route_blocked`；127启动失败且移动／倒车机动预算已耗尽；009位置8.49厘米略超严格8厘米阈值。原24例严格7/24、实用15/24、零碰撞专属于原R16基线，不能归为v8final新评测。原报告、修订号、失败、评分及冻结源码均不改写。

后续深度相机版以 **v8final** 为基线独立开发、配置和登记。本次没有实现深度导航算法；教室18例RGB-D已知地图参考录制、末端研究控制器与WAM实验均不属于当前雷达版成绩。
