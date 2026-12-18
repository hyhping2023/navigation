# 当前教室导航评测：scanned-kitchen20-v1

最新[五例导航实测报告](evaluations/kitchen20_nav5_20261108_v2/index.html)：01／02／03／09／12已运行，777帧、75次SAM，严格0/5、实用0/5、零碰撞记录，均阶段一定位失败；剩余15例未执行。原1470项全检及五例来源／制动回放通过，旧设置预检不等于导航成功。

当前场景登记：[current_evaluation.json](current_evaluation.json)。后续教室导航评测使用扫描真实教室＋已确认 v4 厨房角落布局；原合成教室退出默认。算法发布仍为深度 rgbd-v2final／雷达 v8final，旧场景成绩不归给新地图。

[交互任务报告与20张真实起点照片](evaluations/kitchen20_v1/index.html) · [20例任务JSON](maps/scanned_kitchen_v1/cases20.json) · [原生起点检查](evaluations/kitchen20_v1/setup_check_v2/native_preflight.json) · [清理回执](evaluations/kitchen20_v1/cleanup_receipt.json)。

8例门／黑板侧随机起步，12例三个工作区全部六个有向转移各两次。随机区域为教室局部 x=7.90～8.75m、y=1.15～2.05m，朝向随机，种子2026110801。整区域外扩0.51m的离地20mm～1.15m净空和真实地面矩形支撑已验证；每个固定起点另通过181朝向的原生重叠检查。预检不等于实际轮驱环视或完整导航通过。

连续转移先由真实RGB-D和SAM3.1自主到达源工作区，再从实际停稳点触发下一目标，保持同次实测地图与定位，不传送、不注入预建地图。源任务失败则整例失败；每例总预算120仿真秒包含源工作区准备，启动预算45秒，原评分和碰撞边界保持。

主评测入口为 `maps/scanned_kitchen_v1/navigation.usda`，环境预览为 `environment_isaac_sim.usda`；high_detail仅为相同布局的画质对照，mobile不参与。17盏灯EV+6，起点采样相机ISO200／f5／1/50秒，关闭自动曝光。评测坐标相对教室坐标做180度刚体换轴以兼容原工作台法线评分，位置、几何和尺寸未改变。

```bash
our_method/.venv/bin/python depth_method/scripts/run_v2final.py --mode verify
# 不传 case-id 即准备当前完整20例，不启动模型或运动。
our_method/.venv/bin/python depth_method/scripts/run_v2final.py --mode prepare --output <全新目录>
# 单例：--case-id kitchen20_01
```

348份冻结策略文件和全部算法参数保持。每次执行通过单独的场景输入工作区接入新图；native仍要求匹配当前来源的严格all_checks回执，设置预检不替代工程门。首次设置预检时20例完整导航执行0次，不继承旧门口09的3/3成绩，不代表实时或实机验收。

旧合成地图的活动文件与三版废弃设计图层已清理；历史结果、图片和视频保留。原冻结深度复现必需的4个小图层归档于 `history/retired_maps_20261108/scenes/`，旧路径仅保留兼容链接。旧36例必须显式 `--suite historical36`，不再作为默认新评测。

---

以下为原18例已知地图参考录制的历史说明，非当前评测配置：

# 教室 RGB-D 导航案例

独立深度策略原型已建立为 [rgbd-v1](../depth_method/README.md)，其[离线检查](../depth_method/outputs/offline_audit_20261029_v2/index.html)只复用本目录RGB-D输入，不读取参考控制器的GT地图、位姿或目标坐标。现有18条参考到达记录不是深度策略自主导航成绩；深度V1尚无完整闭环成绩。

当前场景入口为 `scenes/classroom_v5_rgbd.usda`，冻结任务为 `config/rgbd_cases_v4.json`。

首批任务共 18 例：门口朝内 6 例、课桌通道随机位置与朝向 6 例、三个功能点之间有向切换 6 例。三个目标为冰箱、案板和洗手槽，各组均覆盖三种目标。随机种子为 20261029；原始取样、拒绝原因、目标操作位与已知地图参考路径均在配置内。

房间为 8×6 米，入口位于南墙 x=0.4–1.6 米，窗在西墙，黑板在北墙。保留 6 套课桌椅，两列中心 x 从 4.65／6.60 改为 4.20／6.10 米，空白东墙通道由约 0.95 米扩为 1.45 米，列间净宽 1.0 米，课桌与操作台间约 1.1 米。洗手槽正面调整朝向西侧操作通道。

L1 Air 完整手臂外观保留，导航录制时手臂姿态固定。相机离底座 0.98 米、前偏 0.13 米、下俯 15°、水平视场 87°。原生双轮关节驱动底盘，物理 120 Hz、控制 30 Hz、RGB-D 10 Hz、640×480。深度为光轴距离，以 uint16 毫米 PNG 保存，0 表示无效，有效范围 0.2–8 米。相机为理想针孔模型，硬件参数未实机标定。

这批是**已知地图与真实位姿驱动的参考录制**，用于验证任务可行性和准备深度导航输入。未运行深度导航策略，不能将参考控制器到达数作为策略成功率。相机采样时仿真物理暂停，不代表实机实时性能。

每例保留 `task.json`、`initialization.json`、`observations.jsonl`、`commands.jsonl`、`states.npy`、`state_columns.json`、`rgb/`、`depth_mm/`、`result.json`、`trajectory.png` 和三联画面 `review.mp4`。停止后再次核对操作位误差 ≤7.5 厘米、朝向误差 ≤8°；连续接触报告和底盘／上身几何重叠检查共同记录碰撞。

执行流程：

1. `prepare_rgbd_cases.py` 创建课桌调整版和 18 个冻结任务；已有版本禁止覆盖。
2. `bake_rgbd_visual.py` 将完整机器人外观烘焙为无物理变体的 USD 资产。原 SDK 可动模型仍保留在原工程，导航场景停用该旧子树。随后运行 `build_metric_rgbd_scene.py` 创建 v5 根层，显式声明米制、Z 向上。
3. 在 fyp 用 `launch_rgbd_cases.py --output <全新目录> --gpu <0..7> --group <door|desks|workarea>` 启动。`--case-ids desks_01` 可选择单例。门口组用 GPU 0，六个课桌例分别用 GPU 1–6，操作区组用 GPU 7。各实例使用独立环回端口及缓存。
4. 完成后执行 `freeze_rgbd_evidence.py --output <整批目录>`，然后 `build_rgbd_report.py --output <整批目录>`。前者需要 OpenUSD、NumPy、Pillow，后者需要 NumPy、Pillow、imageio-ffmpeg。

取样先用全高相关碰撞体的保守包围盒膨胀约 0.43 米筛选自由空间，再以原生 PhysX 重叠查询认证每条路线和起点的 25 个朝向；不会在课桌、桌面或无法连通的夹缝中刷新。

历史目录均保留：`rgbd_testcases_20261029_v1` 因 SDK 手臂自动启用嵌套物理而作废；v2 的逐链接元数据清理仍被 Physics 变体自动恢复关节，且新根场景单位未对齐，首帧被拦截；v3 使用烘焙外观解决自动物理问题，但其根层默认厘米单位使深度检查失败；v4 使用米制 Z 向上的 v5 场景重新录制。同一批 18 个起点与目标没有重新抽样。历史结果不改写，不合并为独立策略测试成绩。

当前最终录制目录为 `outputs/rgbd_testcases_20261029_v4/`。它与唯一当前雷达版 [v8final](../our_method/docs/V8FINAL.md)、旧厨房数据及冻结报告相互独立。后续深度相机策略以 v8final 为基线另行开发与登记；这18例仍仅是已知地图参考录制。

最终检查：18/18 条参考路线到达，接触与重叠检查均未报告碰撞；共 5832 对 RGB-D、约 582 秒仿真。8 张卡各运行独立分组，各例在最终批次只执行一次。18 段视频的浏览器加载、分组筛选、尺寸与时长检查均通过。操作位最大位置误差约 4.94 厘米，最大朝向误差约 1.41°。这些是参考控制器录制检查，不是深度导航策略成绩。

[单文件离线回放](outputs/rgbd_testcases_20261029_v4/review_standalone.html) 已内嵌全部 18 段视频与场景图片，约 41 MB；[轻量网页](outputs/rgbd_testcases_20261029_v4/index.html) 使用同目录 MP4。完整逐帧数据保存在录制目录，约 1.55 GB。
