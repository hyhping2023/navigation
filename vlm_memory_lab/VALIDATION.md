# 教室原型首轮验证

后续进度见 [轮驱与运动反馈验证](MOTION_VALIDATION.md)：已新增六段真实小动作、停稳和分段执行检查，PGS 候选 21/21 通过，以及编码器＋IMU 短程回放 3/3。下文保留首轮结束时的状态和失败。

2026-11-14，依据 [实施计划](PLAN.md) 开始 M0、M1 前置验证，并实现 M2 的离线动作合同。当前没有完整导航、到位与退出验收，也没有训练结果。

[机器可读总回执](runs/validation_receipt_20261114.json)记录各项检查、源码指纹与当前里程碑；[VLM 环境版本](runs/vlm_environment_lock_20261114.json)记录独立推理环境依赖。

| 验证项 | 实际结果 | 凭证 |
|---|---|---|
| Python、Sim 和 Lab commit | 匹配计划固定环境，原 12 项关键登记指纹保持；恢复候选的 5 项检查全部通过 | [有效环境记录](runs/m0_effective_environment_20261114_v2.json) |
| 原地图直接组成 | 失败，旧 NFS 入口删除后 6 处引用无法打开，仅 279 prim | 同下方资产记录的 original 字段 |
| 本项目场景适配 | 通过：922 prim，适配 26 个依赖图层、组合使用 23 个图层，一个活动 PhysicsScene；源图层未改 | [资产清单](runs/m0_classroom_20261114_v2/asset_manifest.json) |
| 原教室静止 RGB-D | 11/11 检查通过，240 个控制循环物理步、2.0 仿真秒、轮速请求始终为零 | [原生回执](runs/m1_stationary_20261114_v6/runtime.json) |
| 深度定义与视场 | 3/3 检查通过；原生深度包含 RGB 视场外证据，两路存在重叠 | [几何检查](runs/m1_rgbd_geometry_20261114_v2/rgbd_geometry.json) |
| RGB 对齐深度组件 | 从原生深度重投影和 z-buffer 生成，缺测保持无效，未使用理想 RGB 深度补齐 | [深度数组](runs/m1_rgbd_geometry_20261114_v2/aligned_depth_from_native.npz) |
| 分段动作合同 | 10/10 离线场景测试通过；未接入轮驱或几何安全层 | [测试记录](runs/m2_segment_contract_20261114_v1.json) |
| 原 InternVL 模型文件 | 第二 shard 截断：实际 704,643,072 B，应 4,478,822,080 B；原文件保留 | [原模型检查](runs/m0_classroom_20261114_v1/environment.json) |
| 独立模型恢复 | 两份 shard 完整长度与官方 SHA-256 匹配，旧截断文件未改 | [恢复回执](weights/InternVL3_5-4B-481f6e3-v3/recovery_receipt.json) |
| 单图／多图接口 | 2/2 完成生成并在去除外层 Markdown 围栏后通过 schema；纯原始 JSON 为 0/2 | [实际回复与时延](runs/m0_vlm_interface_20261114_v3/vlm_interface.json) |
| 模型语义审阅 | 未通过可靠性验收：同一画面的两次回复均提到不存在的浴缸，并将场景称为浴室 | [格式与语义复核](runs/m0_vlm_interface_20261114_v3/interface_review.json) |
| 冻结源码保留 | 深度 v17 485/485、记忆 v26 599/599 SHA-256 匹配 | [逐版本核验](runs/frozen_source_preservation_20261114.json) |

实际 RGB 画面：[rgb.png](runs/m1_stationary_20261114_v6/rgb.png)。原生深度预览：[depth_preview.png](runs/m1_stationary_20261114_v6/depth_preview.png)。原始数组：[rgbd.npz](runs/m1_stationary_20261114_v6/rgbd.npz)。

## 本轮已处理的问题

资产路径适配只发生在本项目新生成的图层中，原 USD、历史绝对路径和兼容链接不变。适配将真实依赖解析到当前本地工程，并将内置 `OmniPBR.mdl` 指向当前 Sim 自带模块。冰箱资产附带的 PhysicsScene 在新包装层停用；Lab 运行时另创建唯一活动物理场景，避免旧场景的弱层定义与新 API 初始化冲突。

当前 RTX 适配器在读取欧氏深度时会访问 `cfg.spawn.clipping_range`，即使绑定的是已有相机。新入口从原相机读取相同内参和 clipping，提供描述配置，保留原相机 prim。

RGB 黑屏的原因是第二路 depth-only 相机初始化将 `/rtx/sdg/force/disableColorRender` 全局设为 true。最终入口在相机初始化后显式设为 false，并采用原教室 ISO200、f/5、1/50 秒、关闭自动曝光的设置。最终 RGB 标准差约 30.81，不再是全零。没有为了通过图像检查增加新灯光。

原生深度有效范围掩码使用拟议 0.25～2.88 m，当前帧有效比例约 73.84%；这是理想仿真的帧级诊断，不是实机 Femto 测距验收。停车后 XY 漂移约 0.10 mm，只用于静止物理检查，不代表移动定位精度。

模型固定为官方 `OpenGVLab/InternVL3_5-4B` 的 `481f6e32467eab4e922ccd7fd6cf420441a62331`，来源见[官方模型页](https://huggingface.co/OpenGVLab/InternVL3_5-4B)。仿真环境未安装模型依赖；项目 VLM 隔离环境使用 Transformers 4.53.3、Accelerate 1.10.1、timm 1.0.19，并只读复用既有 Torch 2.11.0+cu130。两次最终生成约 2.57／2.12 秒；这不是受控性能基准。

多图探针使用同一画面的完整图和左侧裁剪，并非两个历史时刻，不能据此认定模型会使用记忆。模型输出的 `bathtub` 和 `bathroom` 已保留。后续需使用独立标注的真实视图检查目标身份、负查询和不确定性表达；本轮没有通过修改提示词掩盖这些误判。

## 保留的失败

- `m0_classroom_20261114_v1`：内置 MDL 解析和额外 PhysicsScene 尚未适配，整体失败。
- `m1_stationary_20261114_v1`：Lab 创建物理场景与弱层已有同路径 prim 冲突，初始化失败。
- `m1_stationary_20261114_v2`：已有相机 `spawn=None` 触发 RTX 深度读取异常。
- `m1_stationary_20261114_v3`：物理和采集已执行，但最终 numpy bool 序列化失败；原始数据与日志保留，不作为完整通过回执。
- `m1_stationary_20261114_v4`、`v5`：黑色 RGB 导致检查失败；v5 已设置原曝光，仍失败，随后定位到全局 color 开关。
- `model_recovery_20261114_v1`：验证大 tokenizer 文件时错误使用 Git blob 校验，修正为 LFS SHA-256 后另建目录。
- `model_recovery_20261114_v2`：顺序下载转为新的并行恢复，部分文件保留，未修改原模型。
- `model_recovery_20261114_v3`：最后几个下载请求停滞，保留恢复前回执，通过独立的稀疏区间续传补齐，最终完整文件 SHA-256 与官方匹配。
- `m0_vlm_interface_20261114_v1`：模型导入缺少 timm；仅在本项目 VLM 环境补齐依赖后另建验证目录。
- `m0_vlm_interface_20261114_v2`：模型已加载，但调用示例与模型封装重复传入 use_cache，首个生成请求失败；去除重复参数后 v3 完成两个探针。

上述失败均有独立目录或日志，未重写成通过；本轮没有自动重跑导航案例。

## 接下来需要验证

M0 的环境、资产、权重和接口前置检查已完成，语义可靠性仍待验证。M1 接下来检查空旷区域的真实正反向轮驱、转向和制动，再接入 IMU、编码器与 RGB-D 运动估计。目前只读到了原生轮关节反馈，尚无这些运动和融合结果。M2 的离线合同尚需接入实际几何门和执行器；M3 近场记忆、M4 VLM 导航和后续训练尚未执行。
