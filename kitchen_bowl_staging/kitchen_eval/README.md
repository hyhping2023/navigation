# 固定厨房评测代码

从 `kitchen_benchmark/` 运行以下命令。目录和离线评分器仅使用 Python 标准库；[可视化页面](../dashboard/index.html)可直接用浏览器打开。

```sh
python3 -m kitchen_eval list
python3 -m kitchen_eval show E1
python3 -m kitchen_eval show E4
python3 -m kitchen_eval score --example early-add
python3 -m kitchen_eval score --example two-course
python3 -m kitchen_eval score --example water-retry
python3 -m kitchen_eval score --example dry-pot
python3 -m kitchen_eval score --example recover
python3 -m kitchen_eval score --trace /path/to/episode.json
python3 -m kitchen_eval build-page
python3 -m kitchen_eval build-page --check
python3 -m kitchen_eval build-report
python3 -m kitchen_eval build-report --check
python3 -m unittest kitchen_eval.test_scoring
```

## 全套评测入口

在 fyp 的 `/workspace/navigation/kitchen_benchmark` 运行。场景及机载相机依赖同一服务器的 Isaac Sim 6.2、L1 和教室共享资产。发起命令的 Python 只需要标准库。模型进程可以使用自己的 Python 环境。同一运行的各回合都从标准驻车位置、相同的物体布局及完整食材复位。

```bash
python3 run_benchmark.py --model /absolute/path/submission.py:act --model-python /path/to/model/env/bin/python --model-name MyVLA --revision checkpoint-24000 --output runs/my_vla
python3 run_benchmark.py --endpoint http://127.0.0.1:9000/act --model-name MyVLA --output runs/http_vla
```

第一条命令在独立解释器内导入可调用对象一次，自动启动与关闭回环模型服务。`--model` 同时支持已安装的 `my_package.policy:act`。第二条向给定完整 URL 发送 UTF-8 JSON POST，HTTP 200 响应体直接为动作字典。工作目录为运行命令时所在目录。模型可通过自身环境变量配置权重与推理卡。文件入口会记录入口文件哈希；模块或 HTTP 服务以及独立权重检查点可用 `--revision` 填入不可变版本或权重哈希，以便区分复跑成绩。并发使用同一模型时，按 `episode_id` 隔离模型的历史状态。

默认选择一张空闲仿真卡。每个种子和任务使用独立的 Isaac Sim 进程，夹爪、物体、接触和食材历史都重新初始化。`--gpus 1 3` 可指定两张空闲仿真卡并行。`--tasks A1 E4 --seeds 11` 可选取回合。默认 20 项 × 3 个种子（11、23、47），120 Hz 物理、5 Hz 策略控制，最多 240 秒仿真或 1200 次决策。模型也可主动结束。停止后底盘减速，维持最后的双臂目标再步进 1 秒，让放置物体沉稳。底盘通过受力上限约束的平面速度驱动移动，机身和桌沿有碰撞；底盘质量、摩擦响应与食材加热阈值目前使用仿真参数。各回合的预算和静置时间随报告保存。一次动作预算包含一次完整模型调用。

### 模型接口

每次调用传入 `protocol="kitchen-control-v1"`、`episode_id`、首步标志 `reset`、中文 `instruction`、`episode_seed`、逐步抽样用的 `step_seed`、`step`、仿真时间 `t` 和控制周期 `dt`。模型负责使用种子初始化自己的随机采样器。机载图像 `rgb` 是 Base64 编码的 640×364 JPEG。关节输入为同序的 `joint_names`、`joints`、`joint_limits`。当前机器人有 14 个臂关节和 4 个指爪关节，左右臂在观测中交错排列；请按名称映射模型输出。旋转关节使用弧度，指爪直线关节使用米。`base_pose=[x,y,yaw]` 为厨房坐标系的实测底盘位姿，单位米和弧度。`previous_action` 提供上一步控制输出，首步为空。评测进程独立采集接触、物体身份和熟度。模型侧的 `episode_id` 为不包含任务编号的标识，适合索引历史观测或缓存的动作序列。

动作可含绝对目标 `joints`、机器人自身坐标系的 `base_velocity=[vx,vy,wz]`、布尔值 `done`。关节顺序以当前观测为准。底盘平面速度模长上限为 0.35 m/s，转速上限为 0.8 rad/s。省略关节表示保持实测位置，省略底盘速度表示停止。模型返回 `{"done": true}` 便启动统一静置与终局评分。超范围动作、无效数值或模型异常计入运行错误。下面是可直接运行的静止对照，适合验证接入。

```python
def act(obs):
    if obs["step"] >= 2:
        return {"done": True}
    return {"joints": obs["joints"], "base_velocity": [0.0, 0.0, 0.0]}
```

```bash
python3 run_benchmark.py --model kitchen_eval/examples/hold_model.py:act --output runs/hold --seeds 11
python3 run_benchmark.py --report-only runs/hold
```

### 在当前厨房采集示范

**先走通一条 B1。** 在 fyp 的水碗环境运行以下命令。脚本专家会驾驶底盘到桌前，用夹爪把叠放的小碗取出放到 A 桌，大碗应留在盆中。每次采集使用新的输出目录。正式评测的种子是 11、23、47；这里使用独立的开发种子。

2026-12-09 的[试采样例](../runs/demo_pilot_b1_20261209/episodes/B1/1001/index.html)由脚本专家在种子 1001 下完成。223 张机载 RGB 与 223 次决策逐步对应，末次为停止指令。终局两个评分条件均满足。以下命令另录一个回合。

```bash
cd /workspace/navigation/kitchen_bowl_staging
source /home/ubuntu/isaaclab3-sim62.env
python run_benchmark.py --tasks B1 --seeds 1002 \
  --model /workspace/navigation/kitchen_benchmark/runs/suite_b1_reference_20261206/positive/controller.py:act \
  --model-name B1-scripted-expert --output runs/demo_b1_take02
```

打开 `runs/demo_b1_take02/episodes/B1/1002/index.html` 查看机载画面、动作和评分。在相同初态上，确定性的专家即使换种子也可能走出相同的路线。人为改变抓取、停靠或纠错方式才能采到这些行为的差异。

**人工操作。** 键盘控制页已接入回合录制器。本地运行 `bash scripts/keyboard_collect.sh` 后打开 <http://127.0.0.1:8767>，选择任务并开始一轮。页面支持底盘、左右臂末端平移与旋转、夹爪开合、单关节微调、暂停、结束并评分和下一轮复位。[完整启动及按键说明](../scripts/KEYBOARD_COLLECTION.md)

**入库。** 每回合的 `actions.jsonl` 一行对应一次 5 Hz 决策，`image` 指向操作者做决定前的 JPEG，`observation` 保存指令和实测状态，`action` 保存下发目标。末行若为 `done=true`，单独用作停止标签。`manifest.json` 给出关节顺序和初态，`result.json` 给出整单终局，`episode.json.gz` 保存各条件变化。私有接触、水量与熟度保存在 `physics.jsonl.gz`，只用于打分和事后标注。按采集来源区分脚本专家与人工示范。整单成功、出错后补救成功、未完成三类分别留档，再按完整回合分训练集和验证集。

建议在 B1 上先录顺利完成和重新抓稳后完成两种操作，确认画面、动作和终局能对齐，再开始 D1 整道盐煨番茄。D1 可同时保存一次加水成功和首次偏离后调整碗沿再补水的示范，以评分时间线标记水量达标时刻。

### 成绩与复现

- `index.html` 展示五类任务、8 项诊断和 12 项组合工单的逐项结果。点击种子可以查看控制输出、机载画面、条件首次满足时间及之后的丢失和恢复。初态已经满足的条件单独显示。
- `summary.json` 含逐任务成功、失败、证据不足、运行错误和待运行数、平均终局条件完成率、逐条件计数与逐次判分。已测宏平均为各有可判成绩任务成功率的等权平均。正式宏平均只纳入具备正反参考证据的组合工单；报告同时显示分母。
- `run.json` 保存模型标识、种子、预算、环境文件哈希、协议指纹，以及运行时的任务与评分目录。历史回合按记录的目录或经哈希匹配的归档目录复算。`episodes/<任务>/<种子>/` 保存决策 JPEG、观测与动作 `actions.jsonl`、物理采样 `physics.jsonl.gz`、条件轨迹 `episode.json.gz` 和 `result.json`。汇总时从条件轨迹重算分数，并验证动作、物理轨迹及每张输入图像的哈希。报告另记物体意外落地、重新获得稳定承托和恢复后完成整单的回合数。
- 使用同一组参数追加 `--resume` 可继续已有运行，保留已核验的回合。可更换仿真 GPU；每次续跑的设备和调度脚本版本另行记录。变更物理模型、模型入口、判据或评测预算须使用新输出目录。上次失败或中断的记录归入 `attempts/`。离线复算使用 `--report-only <运行目录>`。部分运行同样生成报告，缺项可在报告中定位。
- 默认协议会核验项目自带的 B1 参考轨迹并在报告中标注；该项目属于诊断组。正式工单参考集可用 `--reference-index references.json` 指定。格式举例为 `{"E1":{"positive":"ref/episodes/E1/11","counterexamples":[{"episode":"miss/episodes/E1/23","criterion":"serve"}]}}`。路径相对索引文件，引用本协议真实运行的回合。也可在回合结束后执行 `python3 run_benchmark.py --report-only runs/my_vla --reference-index references.json` 添加资格核验记录，真实模型回合的终局分数保持原值。入口核对环境、预算、成功例以及反例中指定条件的缺失。未提供参考的任务仍输出本次各项分数，正式均值只采用已验证的工单。 B1 已归档可复算的[公开接口正例](../runs/suite_b1_reference_20261206/positive/index.html)、[共享承托反例](../runs/suite_b1_reference_20261206/counterexample/index.html)和[参考索引](../runs/suite_b1_reference_20261206/reference-index.json)。

## 目录和数据流

| 位置 | 职责 |
| --- | --- |
| [TASK_SCENARIOS.md](../TASK_SCENARIOS.md) · [layout.json](../layout.json) · [scene](../scene) · [robot](../robot) | 现行指令、验收描述、固定开局、场景和机器人资产。 |
| [criteria.json](criteria.json) · [catalog.py](catalog.py) | 按 A1–E4 关联短标题和计分条件。目录加载器直接读取任务规范中的类别、角色、指令和验收原文，并校验编号和事件依赖。 |
| [scoring.py](scoring.py) | 消费按时间排列的物理证据判断值，返回逐帧条件状态和终局判定。 |
| [examples/scoring_traces.json](examples/scoring_traces.json) · [test_scoring.py](test_scoring.py) | A2/A3 的压切和分份、D3 的分段下料、E4 的冷热配餐，以及 E1/E3 的取料和运输示例。输入样例可由 CLI 直接运行。 |
| [dashboard.py](dashboard.py) · [dashboard/](../dashboard) | 用同一个评分器算出示例时间线，生成静态数据供浏览器离线展示。改动任务规范、条件或示例后执行 `build-page`。 |
| [scripts](../scripts) · [validation](../validation) | 现有整景检查、停靠与抓取验证，以及实际物理验证记录。 |
| [runtime/evidence.py](../runtime/evidence.py) | 接触的 found / persist / lost 采集可作为后续 PhysX 适配器的输入。该模块中的旧物件路径映射依赖历史场景，现版要按实际 USD prim 路径映射。 |

新增包 `kitchen_eval` 是固定厨房评测的入口。旧 `tasks/`、`scoring/` 和 `runs/` 中包含此前协议的实现和记录。现行目录与指令通过 `python3 -m kitchen_eval list` 读取。

## 证据接口

每次回合提供任务 ID `task`、结束标志 `ended` 和非空 `frames`。时间 `t` 从零开始严格递增。每帧 `values` 必须包含该任务所有条件 ID；值为 `true`、`false` 或 `null`。缺少通道、无法确认身份或观测中断时填 `null`。给策略的是指令和机载观测；证据通道由私有评测端写入。

```json
{
  "task": "A1",
  "ended": true,
  "frames": [
    {"t": 0, "values": {"pear_a": false, "apple_b": true}},
    {"t": 4.2, "values": {"pear_a": true, "apple_b": true}}
  ]
}
```

- **事件条件**表示上个采样时刻到当前时刻之间是否观测到有效事件。满足后记一次。事件的 `after` 默认要求前置事件已在更早帧中发生。带有 `allow_same_sample: true` 的事件也接受当前帧已确认的前置事件。仅 D1 的有效受热采用这条规则。锅内达到 80 mL 后，该物理步剩余的湿热时间若大于零，加水和受热可以同帧得分。
- **终态条件**读取当前时刻的状态，可以失去和恢复。若有 `after`，须有相应前置证据。诸如“取物后关门”“同一颗番茄”“双手持续握住不同锅耳”等复合条件，由适配器检查动作与物体身份、顺序及连续区间，再写入语义值；单帧门角或物体位置无法证明这些条件。
- **加工证据**。目录的 `requires` 标出切块、烹饪与调味的仿真依赖。压切要绑定原果和六个独立瓣号。烹饪要跟踪炉架支撑、开关、每颗或每瓣的在锅受热历程与终态熟度。D3 的首次下料时机与成品熟度分别计分。E4 的冷盘和热菜可以并行完成。通道契约与反例见[任务规范](../TASK_SCENARIOS.md#食材状态与评分取证)。旧回合须匹配原指令与条件 ID；变更编号下的历史成绩不能合并。
- **加水证据**。D1、D3 使用炉旁装有 200 mL 清水的独立大水碗，锅中达到 80 mL 后才累计该食材的有效受热量。记录在私有物理轨迹的 `facts.water` 中，包含水源刚体 `WaterBowl`、碗内剩余量 `bowl_ml`、锅内及洒出的毫升数和倾倒次数。运行报告分别显示首次达标率、首次不足后补倒达标率，以及补倒后完成整单的回合数；没有可判的分母时显示留空符。模型通过机载图像观察碗内液面和倾倒的水流。
- **调味证据**。D1、D4 分别记录取起盐罐、把盐撒进装有目标番茄的锅、将罐直立放回收纳盒三个条件。D3 记录揭盖、从罐中夹出糖块、恰好一块糖入菜及重新盖稳四个条件。每块糖有独立身份，锅内、罐内以及夹爪接触的证据来自物理子步。在 `physics.jsonl.gz` 的 `facts.seasoning` 中可查看盐的锅内、洒落及去向无法确定的累计量，以及盖子状态、被夹取和入锅的糖块编号。`deposit_food_ids` 记录每块糖释放时和首次获锅内支撑时均已在锅的食材。每回合盐量为 5 g，出盐口朝下、对准目标锅且剂量累计达到 0.12 g 时计入有效撒盐。冰糖始终按独立刚体追踪。详见[调味采集器](seasoning.py)与[物理夹具回执](../validation/seasoning_fixture.json)。
- **整单与部分完成**。各条件等权。全部可判且回合已结束时，全部满足给整单成功，部分满足给整单失败，同时报告达成条件数除以条件总数。阶段值包含当时已满足的保留条件，例如 A1 开局时苹果已在 B 桌。证据有未知项时显示已证实的条件数，完整进度和整单结果为空。未结束回合的 `success` 也为空。
- **错误与纠错**。可用 `incidents: [{"id":"slip-1","phase":"open"}]` 记录一次滑落或错放，用同一 ID 的 `recover` 标注已挽回。重复事件使用新 ID。合法地暂放餐具或改变操作顺序不自动标错。另报出现指定错误的回合数、其中恢复并最终成功的回合数。
- **正式结果汇总**。先报具备可执行性验证的工单数（分母 12），再报每项正式回合的成功数、失败数和无法判定数。对有可判回合的已验证任务，先逐任务算成功率，再对任务作等权平均；同时披露实际参与平均的任务数和各任务可判覆盖率。八项诊断独立列示。构造示例不进入正式结果。

## 首批固定工位试跑

[runner.py](runner.py) 在新的 Isaac Sim 进程中打开当前厨房、复位 L1、校验台面和嵌套接触，再将标定的 Femto RGB、关节位置、中文指令和上一步动作交给策略。驱动在 120 Hz CPU PhysX 下执行。[pilot_evidence.py](pilot_evidence.py) 独立观察受力支撑、容器关系和通过门口的物体身份。当前回合入口覆盖 B1、C1、E1、D1。B1 的备菜位成绩单列为固定工位诊断。

[cooking.py](cooking.py) 在运行时把原炉具旋钮和指针分离为一个被动单轴刚体。每个物理步读取旋钮相对炉体的实测角度，≥45° 开、≤10° 关，中间区间保持原状态。锅须落在至少两个炉架支点上并与炉头对齐。食材须在锅腔内且有通往锅底或锅壁的受力支撑链。只有以上条件与开炉同时满足才累计该食材的受热秒数。停火或端走锅会暂停累计。炉头亮色、指针位置和食材外观向相机呈现状态。整番茄的开发参数为受热 0.25 秒开始升温，8 秒软熟，32 秒过熟。夹具测试覆盖整番茄，果瓣资产及按食材的实物标定仍待补齐。[60/120 Hz 物理验证记录](../validation/cooking_fixture.json)

以下命令在 fyp 的项目根运行。模型服务仅监听回环地址。策略抽样种子为 11、23、47；物体布局、开局姿态与指令固定。先启动模型，再启动回合。GPU 编号可按当时资源替换。

```sh
source /home/ubuntu/isaaclab3-sim62.env
export PYTHONPATH="/workspace/navigation/vlm_memory_lab/vendor/qwen-drive-1.0/src:/workspace/navigation/vlm_memory_lab/envs/qwen-drive-validation/lib/python3.12/site-packages"
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m kitchen_eval.pilot_policy --backend qwen-drive --log runs/pilot_policy_qwen/decisions.jsonl
```

在另一个终端从同一项目目录运行下列命令。

```sh
python3 -m kitchen_eval.pilot_batch controls runs/my_pilot --gpu 6
python3 -m kitchen_eval.pilot_batch model runs/my_pilot --gpu 6
python3 -m kitchen_eval.pilot_batch report runs/my_pilot
```

同工位模型对照使用第二个服务。在 `/workspace/navigation/vlm_memory_lab/envs/vlm-validation` 对应的模型依赖环境中，选定空闲推理卡并设置 `CUDA_VISIBLE_DEVICES`，启动 `python -m kitchen_eval.pilot_policy --backend internvl --port 18780 --model-dir runs/pilot_policy_internvl/InternVL3_5-4B-recovered --log runs/pilot_policy_internvl/decisions.jsonl`，再运行 `python3 -m kitchen_eval.pilot_batch comparison runs/my_pilot --gpu 1`，即可对 B1 的三个配对种子复测。运行命令中的 GPU 指向当前空闲卡。

`--tasks C1 E1` 可选取部分任务。每个回合保存推理请求对应的机载 JPEG、动作与概率、物理证据、终局判分、源码和权重标识。汇总时离线重算每条轨迹并核验输入图像哈希。初态已满足的条件也进入部分分，结果应与静止对照一起读。此节命令复现早期驻车试跑。20 项移动底盘协议使用上方的全套入口。

可用 `--baseline replay --source-episode <原回合目录> --settle-seconds 1` 在同一任务、工位与种子上重新执行已记录的动作，再保持最后的关节目标一秒。该回放同时保存决策结束与静置后的判分，独立于在线模型回合。首批试跑的预设静置时间为零。
