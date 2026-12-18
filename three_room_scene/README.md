# 独立三房间环境 V1

用户要求将一个厨房、一个浴室和一个厕所拼成同一环境，并与原工程场景隔离。本工程位于 `three_room_scene/`，环境标识 `three-room-kitchen-bathroom-restroom-v1`；没有修改默认导航版本或原厨房／教室场景。

- **预览**：[单文件 HTML](index.html)，内嵌 9 个真实 Isaac Sim RTX 视角，可点选房间、切换俯视及相机高度示意。
- **环境入口**：[three_room_v1.usda](scenes/three_room_v1.usda)，在 Isaac Sim 中直接打开。
- **布局记录**：[layout_v1.json](config/layout_v1.json)；构建：[build_scene.py](scripts/build_scene.py)。
- **修改日志**：[CHANGELOG.md](logs/CHANGELOG.md)／[change_events.jsonl](logs/change_events.jsonl)。
- **最终原生检查**：[inspection.json](outputs/scene_review_20261029_v3/inspection.json)，源码和场景快照保留在同一目录。

## 组成与尺寸

| 区域 | 名义范围 XY / m | 名义尺寸 | 内容 |
|---|---|---|---|
| 厨房 | x=0–6，y=0–8 | 6 × 8 m | 原厨房橱柜、冰箱、灶台、洗手池、岛台，新增前区餐桌椅 |
| 中间走廊 | x=6–8，y=0–8 | 2 × 8 m | 南侧入口，连接三个房间 |
| 浴室 | x=8–12，y=3.5–8 | 4 × 4.5 m | 淋浴隔间、花洒、洗手台、镜子、毛巾架；没有马桶 |
| 厕所 | x=8–12，y=0–3.5 | 4 × 3.5 m | 独立马桶、小洗手台、镜子、纸巾架 |

整体名义轮廓 **12 × 8 m**、墙高 **2.8 m**、墙厚 **0.12 m**。三个内部门洞及南侧入口净宽 **1.2 m**、净高 **2.2 m**，当前为开放门洞，不模拟开关门。房间尺寸是名义分区范围，墙体厚度占用部分室内净面积。

厨房家具通过新派生层只读引用已有 Lightwheel 资产，去除原外壳与灯光后放入新墙体；浴室、厕所及新建筑几何为本次原生 USD 建模。打开 USD 时须保留本工作区的共享资产路径；HTML 本身可单独离线打开。

环境本体没有机器人或雷达。9 个相机是场景检查用普通 USD Camera；0.98 m 高度视角只是名义观察示意，不是已标定 Femto 双流传感器。后续可单独挂载机器人与 RGB-D 接收器，不影响原场景入口。

## 已执行验证与范围

使用 Isaac Sim 原生 RTX 保存 9 张 **1440 × 900** PNG：总览、俯视、三个房间、走廊、三个 0.98 m 高度观察视角。

原生 PhysX 检查结果：

- 厨房、浴室、厕所、走廊 4 个地面射线均命中地板。
- 入口→厨房、厨房→浴室、浴室→厕所、厕所→厨房，共 **1177 个离散采样位姿**的静态碰撞探针检查通过。
- 建议起点 `(7,0.9)` 的 **36 个朝向**检查通过。
- 探针基于现有底盘矩形外形、额外4 cm余量，高度0.05–1.15 m；所有家具保持静态，活动动态刚体为0。

这些是场景与静态几何检查，**不是完整机器人连续运动认证，也没有执行 SLAM、场所识别、控制器导航或实机采集**。示意路线和房间／功能位置属于设置端元数据，后续不得直接送给策略当作地图、目标位置或已执行轨迹。

目前记忆模型尚未扩展为“厨房／淋浴浴室／独立厕所”三个独立房间语义；已有 `bathroom` 类别不能视为已区分浴室和厕所。本次只完成环境搭建与检查，后续识别需使用实际观测并单独评测。

## 复现

构建需要 OpenUSD（pxr）；当前可用解释器为 `/tmp/classroom-asset-research-tools/bin/python`。脚本拒绝覆盖既有场景，改版请先使用新的场景文件或保留旧生成物。

```bash
/tmp/classroom-asset-research-tools/bin/python three_room_scene/scripts/build_scene.py
```

已有 V1 可直接打开，重复渲染无需重建。原生预览在已有模拟器主机 `fyp` 上运行，输出目录必须为新路径：

```bash
ssh fyp 'python3 /data2/share/huangyehua/navigation/three_room_scene/scripts/launch_preview.py \
  --output /data2/share/huangyehua/navigation/three_room_scene/outputs/review_new --gpu 0'

/tmp/classroom-asset-research-tools/bin/python three_room_scene/scripts/build_review.py \
  --run three_room_scene/outputs/review_new
```

启动器冻结根场景、派生家具层、脚本与配置，原生进程完成后自行退出。所有预览／修改证据均在独立目录保存，原始失败和中间输出保留，详见修改日志。
