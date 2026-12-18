# 厨房场景：benchmark / 预训练模型评测 / 自动数据采集 — 先设计，不执行

本文记录旧场景的实验要求。旧布局已退役，现用场景见[当前厨房场景](README.md)。

## 环境

- `ssh fyp`，工程根 `/workspace/navigation`。
- `source /home/ubuntu/isaaclab3-sim62.env`；Python venv `/home/ubuntu/envs/isaaclab3-sim6.2`。
- Isaac Lab 3.0 + Isaac Sim 6.2；8×RTX 4090；GPU2、GPU7 有别人的任务。
- `/workspace` 只剩约 144 GB。

## 现在有什么

**场景**：`/workspace/navigation/kitchen_design_v1/scene/kitchen.usda`（658 prims）
- 两张原工作台（1.8×0.7 和 0.7×1.8，高 0.85 m）、独立水槽架、砧板、桌面小冰箱（门是可动的被动铰链）。
- 15 个按真实采购尺寸建的小件：碗、盘、杯、水瓶、收纳盒、刀、番茄/黄瓜/胡萝卜、冰箱内饮料和保鲜盒。
- 三个现成任务族：开门取物、切菜、pick-and-place。
- 坐标/尺寸在 `layout.json`，采购清单在 `procurement.md`，预览图在 `renders/`（9 张）。

**机器人**：L1 Air，带 **双臂 xArm v10 + xarm_hand 夹爪**。
- 完整 URDF/xacro + mesh 在 `legacy_navigation/assets/l1_air/l1_air_sdk_v1.2.0/publish/modules/src/xarm_description/`：每臂 `joint1..joint7`（revolute），夹爪 `finger_joint1/2`（prismatic，一个 mimic）；bimanual 配置在 `xarm_ros2/xarm_bimanual_moveit_config/`。
- 原始导航场景 `classroom_scene/maps/scanned_kitchen_v1/navigation.usda` 里的 `l1air_femto_frozen.usdc` 把手臂冻成了视觉，物理上只有左右轮；**不能直接拿它做操作**。benchmark scene 需要把完整 URDF/xacro 导入/转成 USD articulation（或等价 articulated asset），验证 14 个臂关节 + 2 个夹爪关节、碰撞、限位、Femto 相机。
- 它**不在** `kitchen_design_v1` 里，后续要拼一个 benchmark scene（引用 `kitchen.usda` + 完整 L1，只读）。
- 打包兜底：`exports/isaac_sim/scanned_kitchen_v1_with_robot.usdz`（注意它同样是导航版，手臂可能是冻结的）。

**已有模型/管线**：
- Qwen3.8-27B-FP8：`/workspace/navigation/Qwen3.8-27B-FP8`，vLLM 启动脚本 `vlm_memory_lab/scripts/serve_qwen38_vllm.py`，API `127.0.0.1:18527/v1`，GPU0/1；当前服务没起。
- Qwen-Drive-1.0-4B、InternVL3.5-4B（`vlm_memory_lab/weights/`，对应 env 在 `vlm_memory_lab/envs/`）。
- SAM3、Grounding DINO、Depth Anything V2、Depth Pro、DROID、MoGe2。
- RGB-D 导航 `depth_method/releases/rgbd-v5final`；雷达 `our_method` v8final；VLM 动作合同/记忆在 `vlm_memory_lab/`。

**已经验证过的**：
- `kitchen_design_v1/scripts/validate_scene.py` → PASS。
- `physics_smoke.py --physics-device cpu` → ok（冰箱 body 固定、门是独立可动 link）。
- `render_preview.py` 能出 9 张图。

## 这次只做设计

**不要写实现代码、不要启动仿真、不要跑模型、不要采数据。** 只做只读检查，然后写设计。

设计要覆盖**操作任务**（双臂 + 夹爪）：

1. **Benchmark**：任务怎么定义（开门取物、切菜、pick-and-place 都可以用双臂做）、场景/起始位姿怎么变、成功怎么判定、指标、难度、切分、episode 长什么样。说明机器人站位、臂展/工作空间、夹爪开合、门把手/刀/蔬菜怎么抓。
2. **预训练模型评测**：选哪些模型、每个模型输入输出什么、prompt/协议、指标和 baseline 怎么设；如果有 VLA/操作策略就评，没有就用 VLM 高层 + 脚本/学习低层。
3. **自动数据采集**：脚本 expert、teleop 还是随机化、怎么标注、数据 schema、大概规模、存哪、磁盘怎么控制。
4. **边界与工作量**：哪些在当前机器人/物理/磁盘条件下能做，哪些做不了；大概需要多少 GPU/时间。

设计写成 `kitchen_benchmark/DESIGN.md`，给我看。**我确认后再让你执行。**

## 硬约束

- 不要改 `classroom_scene/maps/scanned_kitchen_v1/` 和 `kitchen_design_v1/`。
- 导航用的 `l1air_femto_frozen.usdc` 手臂是**冻结视觉**；不要假设它能操作。必须用 SDK 的完整 URDF/xacro（或等价 articulated asset）导入/转换，并在设计里说明 14 个臂关节 + 2 个夹爪关节、碰撞、限位、工作空间。
- 物理统一按 **CPU dynamics** 设计（GPU dynamics 在这个场景有已知崩溃）。
- 不喂 GT 位姿/prim 名/成功标签；不伪造、不过滤失败。
- 不要动 GPU2/7 的任务；数据规模要按 <60 GB 设计。
