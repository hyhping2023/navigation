# 厨房场景

在 fyp 的 Isaac Sim 中打开 `/workspace/navigation/kitchen_benchmark/scene/kitchen.usda`。本地可用 [完整 USDZ](review/kitchen.usdz) 单文件打开。场景以米为单位，Z 轴向上。摆放坐标在 [layout.json](layout.json)。场景通过本目录的 [房间层](scene/room.usda) 和 [水槽与砧板层](scene/fixtures.usda) 装配，原教室模型和 L1 SDK 仍从 fyp 的共享资产加载。

## 键盘采集示范

本地终端运行 `bash scripts/keyboard_collect.sh`，浏览器打开 <http://127.0.0.1:8767>。页面可以选择任务、开始操作、暂停、结束评分及开始下一轮。程序通过 SSH 使用 fyp 上的大水碗环境，逐轮保存机载 RGB、动作和细粒度评分。[启动方式与按键说明](scripts/KEYBOARD_COLLECTION.md)

## 评测自己的模型

[打开厨房任务与能力评测报告](dashboard/report.html)。报告可离线查看，按类别浏览 20 项任务，还可以逐帧对照长程工单的评分、纠错及最终交付。

在 fyp 的项目根目录运行下列命令。模型实现一个接受观测字典并返回动作字典的 Python 函数，即可运行 20 项任务的三个策略种子。也可通过 `--endpoint` 指向已有的 HTTP 模型服务。

```bash
python3 run_benchmark.py --model /path/to/my_policy.py:act --output runs/my_model
```

浏览器打开 `runs/my_model/index.html`，程序读取 `runs/my_model/summary.json`。项目附带可直接查看的[60 回合验收报告](runs/kitchen_suite_20261206/index.html)。报告包含任务与类别得分、分项条件、逐种子动作、机载画面与物理轨迹。[模型输入输出、默认评测预算与复跑方法](kitchen_eval/README.md#全套评测入口)

[任务与评分可视化](dashboard/index.html)展示 20 项指令和 96 个评分条件。9 项涉及切块，6 项涉及烹饪。D1 和 D3 从炉旁的大水碗向锅中倒入至少 80 mL 清水，实际入锅量达标后才累计煨煮时间。其中 D1 和 D4 给锅里的番茄加盐，D3 给番茄苹果烩菜加入一块冰糖，并盖好糖罐。完整指令和共同开局见[任务设计](TASK_SCENARIOS.md)。加入调料前的 [π0.5 实测](runs/pi05_robocasa_human300_20261206/index.html)和 [B1 正例](runs/suite_b1_reference_20261206/positive/index.html)、[反例](runs/suite_b1_reference_20261206/counterexample/index.html)按各自运行时的指令复算。切块器的压切、六瓣分装和受热继承见[食材物理验收](validation/food_fixture.json)，洗菜盆在槽底和槽沿的对照见[水槽验收](validation/sink_liner_20261206/README.md)。早期驻车模型成绩见[首批试跑](runs/fixed_pilot_20261205/index.html)。

## 桌面布局

冰箱沿 A 桌向远离转角的外端移动了 34 cm，并向操作侧前移 3 cm。砧板、整摞餐具与圆环切块器位于冰箱右手边，靠近操作侧的长边。从操作侧面向另一张白桌时，卡式炉和浅锅在左，苹果和梨在右。水果仍位于原砧板的占地内。餐具由下至上为盘、洗菜盆、大碗、小碗，盘沿比蓝色洗菜盆向外露出约 17 mm。

## 摆放与材质

| 物件 | 数量与初始状态 | 材质与交互设计 |
| --- | --- | --- |
| L1 机器人 | 1 台，停靠在冰箱前 | SDK 双 7 轴机械臂，左右手各一副独立驱动的平行双指夹爪。每手一个主动夹爪通道，两指联动。 |
| 单门冰箱 | 1 台，位于 A 桌，初始关门 | 浅色搪瓷外观、浅色内胆、金属把手。左侧单根竖直转轴，右侧把手直径 24 mm，握持直段 105 mm。冰箱门和把手随同一个刚体运动。 |
| 便携卡式燃气炉 | 1 台，在 B 桌苹果和梨左侧，前面板朝向操作侧 | 单头丁烷卡式炉，红色搪瓷外壳、不锈钢炉面、四爪锅架。侧置横向气罐带弧形开槽盖和前置锁杆，点火旋钮位于锁杆旁。整机以 2.25 kg 冷炉刚体建模。 |
| 双把手铁汤锅 | 1 只，放在 B 桌的炉架上 | 搪瓷铸铁锅，锅身高 68 mm，质量 1.15 kg。开口锅腔、两个带通孔的侧耳，双耳总宽约 319 mm，锅口外径约 198 mm。 |
| 砧板与切块器 | 各 1 件，位于 A 桌冰箱右边 | 木纹砧板上放着手持切块器。PP 圆环外径 148 mm、内径 114 mm、高 18 mm，三片不锈钢刀片横跨直径，分出六个扇形开口。圆环和刀片组成一个可拿起的刚体。 |
| 盘子 | 1 只，直接放在桌面上，承托洗菜盆 | PP 塑料，直径 230 mm，质量 95 g，外沿上翘。 |
| 洗菜盆 | 1 个，底部平放在盘中央，盆里盛放两只碗 | 蓝色 PP 塑料圆盆，口沿外径 196 mm、高约 65 mm、质量 165 g。窄平底落在盘底的平坦区域，盆口两侧有防滑纹。 |
| 碗 | 2 只，大碗置于盆底，小碗叠在大碗内 | PP 塑料，大碗口径 158 mm、质量 85 g，小碗口径 135 mm、质量 62 g。稳定后小碗的碗沿高出大碗约 9.5 mm。 |
| 番茄 | 2 个，分开放在冰箱同一层搁板上 | 带蒂果皮外观，每个约 65 mm 宽、115 g，分别为独立刚体。 |
| 苹果、梨 | 各 1 个，直接放在 B 桌原砧板的位置 | 果皮与果梗外观。苹果约 76 mm 宽、165 g，梨约 67 mm 宽、145 g，梨颈收窄。 |
| 加水用大塑料碗 | 1 只，B 桌炉旁，初始装 200 mL 清水 | 宽口外扩碗身，机器人可夹住加厚的碗沿，倾斜后水从低侧碗沿流出。A 桌的大小餐碗用于装菜。 |
| 长方形调料盒 | 1 个，放在 B 桌操作侧，盐罐与糖罐都立在盒内 | 敞口搪瓷盒，长 306 mm、宽 190 mm，四壁低于夹取位置。 |
| 盐罐 | 1 个，初始直立 | 圆柱陶瓷罐，直径 48 mm，高 105 mm。金属顶盖有七个出盐孔，罐身有 S 标记。 |
| 冰糖罐和盖子 | 各 1 个，开局盖好 | 玻璃罐口内径 130 mm，竹盖上有可供夹爪抓握的横柄。罐壁与底面分别碰撞，盖子可提起、移到一旁、重新放回。 |
| 冰糖 | 3 块，分开放在糖罐底部 | 每块约 24 mm 宽，有相对平整的夹持面。三块分别计碰撞、抓取、支撑及入锅身份。 |
| 水槽、龙头和水槽架 | 1 组，沿用原场景位置 | 直接引用原几何、材质和碰撞设置。 |

盘、盆、碗和糖罐均有可容物的空腔。全套评测在运行时启用压切、倒水、加热和撒盐。冰糖以独立刚体计入锅内；撒盐根据盐罐姿态、余量、出盐口到首个碰撞面的路径和锅内食材判定。

## 白色移动桌

A、B 两张桌子都使用服务器原件 `fyp:/home/ubuntu/fyp_assets/assets/white_mobile_table.usdz`。项目中的[桌子 USDZ](assets/white_mobile_table.usdz)与原件逐字节一致，SHA-256 为 `62aea970aee692d4ccb560f9a61c855239f8e6f5c7289cc0b3d459461cdc8cb8`。两张桌子均按 1:1 放置，圆角台面长 1.60 m、宽 0.78 m，上表面离地 0.75 m。[物理配置层](assets/table_current.usda)在原始网格上添加静态碰撞，脚轮按驻车状态处理。桌上道具按新桌高摆放，独立水槽沿用原始位置。

## 查看与复验

[调料盒初态](review/seasonings.png)和[糖罐开盖特写](review/seasonings-open.png)来自完整厨房。开盖特写把盖子放到旁边，以便查看罐内三块冰糖。所有任务从合盖状态复位。

- [全景](review/overview.png) · [两张白桌](review/worktables.png) · [卡式炉细节](review/cooktop.png) · [冰箱右侧摆放](review/prep.png) · [整摞餐具](review/stack.png) · [盘盆侧视图](review/stack-side.png) · [圆环切块器](review/ring-cutter.png) · [水果位置](review/fruit.png) · [水槽](review/sink.png) · [冰箱内部](review/fridge-open.png)。冰箱内部图为单独设置的展示姿态，默认场景从关门开始。
- [夹爪拉门实测图](review/fridge-grasp.png)与[冰箱内侧视角](review/fridge-grasp-side.png)来自同一个[仿真结束时的物理状态](validation/fridge_held_pose.usda)。在完整厨房中，L1 从预抓取位接近，再用右手夹紧把手，将被动门拉开至 80.29°。拉动的 560 步和保持的 95 步都测到双指接触；两个番茄相对箱体各移动约 0.81 mm。[逐步接触记录](validation/fridge_pull.json)
- [备菜位双臂抓取实测图](review/prep_access/front.png)来自[仿真抓持姿态](validation/prep_held_pose.usda)。L1 在备菜停靠位站定，右手提起切块器，左手从叠放餐具中取出小碗。在 100 步保持阶段，切块器和小碗的最低抬升量分别是 5.75 cm 和 7.55 cm。取碗后大碗的位移为 9.63 mm，抓取中大碗的最大上升量为 0.22 mm。备菜和开冰箱各有一个停靠位，坐标见布局配置。[逐件验证数据](validation/prep_access.json)
- [L1 固定停靠位提盖实测](validation/seasoning_lid_l1.json)使用仿真机器人的右臂和双指驱动，夹住盖柄、提起、保持、放回罐口并松爪。保持 100 个物理步，最低抬升 112.7 mm，全程双指接触盖柄。
- [大水碗近照](review/water-bowl.png)与 [L1 碗沿可达性](validation/bowl_water_reach.json)对应当前炉具桌。加水与煨煮的判据、逐帧回放及实测状态见[任务报告](dashboard/report.html)。
- [调料操作实测](validation/seasoning_fixture.json)记录 120 Hz CPU PhysX 下的全过程。两对校验指垫夹起自由盖子，夹出一块冰糖并松爪落锅，另两块仍在罐内，最后重新盖稳。盐罐由夹具摆成受控姿态，倒置半秒在锅外洒落 0.30 g，在锅内加入 0.30 g；直立时流量为零。[L1 可达性检查](validation/seasoning_reach.json)记录从桌边停靠位接近盐罐、盖柄和三块冰糖的关节解与指尖间隙。整机从标准开局自主完成整道菜仍需单独验证。
- [L1 左手撒盐](validation/seasoning_salt_l1.json)和[右手取冰糖](validation/seasoning_cube_l1.json)分别在固定停靠位测试。左手持罐向装有番茄的锅倒入 0.396 g 盐并放回盒内。右手从已开盖的罐里取出一块冰糖并放入接收碗，另两块留在罐内。锅和接收碗均预置在当前工位可达范围。[标准开局评分及回归记录](RUN_STATUS.md#调味任务复测2026-12-08)
- [整景物理检查](review/scene-check.json)记录 120 Hz CPU PhysX 下的 240 步沉降、机器人躯干高度、各个自由物体的位移与支撑体。
- 使用 `python3 kitchen_benchmark/scripts/assemble.py` 根据摆放配置重新生成场景层。整景检查入口为 `scripts/check_scene.py`，可加 `--render` 生成实景图。离线包由 `scripts/package_scene.py` 从 fyp 的完整源场景生成。
