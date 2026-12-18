import hashlib,json,math
from pathlib import Path
O=Path(__file__).resolve().parent;R=O.parents[2];p=R/'AGENTS.md';old=p.read_bytes();read=lambda p:json.loads(p.read_text());sha=lambda b:hashlib.sha256(b).hexdigest()
assert read(O/'delivery_receipt.json')['passed']
probe=read(O/'current_state_probes.json')['probes'];front=probe['fresh_front'];yaw=math.degrees(front['edge']['yaw_error_rad'])
text=f'''<!-- depth-v22-observation-episode-20261117:begin -->
## v22 连续补看与工作面观测修复（2026-11-17，用户授权）

- 用户在 v21 卡死分析后要求“开始修复”。新增独立候选 `depth_method/candidates/rgbd-v4-target-centered-v22/`，506 份登记来源；默认仍为 rgbd-v4final／v17。原 v21 失败、502 份来源、场景／材质／任务及旧报告保持。[修复与证据 HTML](depth_method/outputs/v4_observation_episode_20261117_v22/index.html)。本轮新增导航 0、模型 0，累计仍 **83／19213**。
- 工作面提取统一用于裁切、中心及表面深度。原实例因把手裁切时，当前工作面须与此前原实例完整观测范围的投影相符，再通过原深度／实例关联和两次停稳确认；无完整祖先、真实工作面裁切、上下边界裁切仍无几何提交权限。裁切观测不能逐次缩小完整范围祖先；不生成自由地图。原 4 厘米几何更新阈值、量程和地图证据保持，新增数值配置项 0。此前完整范围仅作额外一致性检查，不是深度或真实物理形状证书。
- `view_turn` 为一个连续有界补看操作，观察位计划朝向保留到操作内，首次接收器实际应用认证非零指令计一次。原 0.2 rad/s 转速与三次实际恢复次数保持；整次补看复用已有 **24 秒局部操作上限**，不再把每段 0.22 rad／3 秒当一次补看；普通 `reobserve` 仍为 3 秒。到朝向但无新鲜有效工作面观测记录为未解决，不能当成功。原计划方向只可引导补看；最终进场／到达仍须两份独立停稳深度前缘与原 2 秒时效。
- 等待前缘时开放实际停稳观测窗口；观察位置到达后的几何更新撤销旧计划、保留就地观察阶段；恢复冷却期间停车，不再掉入毫米级 XY 目标重规划。控制类 `ObservationPolicy` 直接继承 `WorkareaControl`，没有叠加历史补看控制继承链。整机／全部提前制动、阶段 2 后退权限、短途脱困选择和最终对正的六个核心方法与 v21 AST 核验相同（仅修订号文案归一）。
- 原 v21 的 137 次同帧观测模块回放：v21 接受 355／530；v22 另在 **650** 通过 **645／650** 两次停稳来源刷新当前测量，中心变化未超过原实质更新阈值，稳定区域未移动。59.5 秒真实工作面裁切仍拒绝；54.5 秒后的 10 次有效工作面观测恢复表面证据。原 v17 洗手架 197 次回放仍在 1409 更新，注入旧裁切参考亦通过；原 v18 137 次远距回放中的 85 次完整检测仍无有效深度，打断探索 0 次。
- 原 v21 的 **678 帧因果地图**用于独立旧状态检查：59.7 秒原定位转向参考未就绪，返回零指令；59.9 秒原参考实际就绪，连续补看返回 `{probe['view_start']['command']}`，通过原整机和全部提前制动。65.2 秒通过停稳前缘对 `{front['local_front']['sequences']}` 测得剩余偏角 **{yaw:.2f}°**，拒绝到达并返回 `{front['command']}`，通过相同运动认证；67.7 秒冷却等待返回 `[0, 0]`，原 `[0, -0.4]` 不再穿过等待分支。全部新请求未执行，后续旧图像不是新动作结果，不能算新导航、闭环成功或已停正。
- 原 v19 的 1066 帧原因果地图回归继续拒绝 79.2 秒错误到达（约 15.30°，`[0, 0.15]`）；106.5 秒仍选 19.5 cm 前移 `[0.03, 0]`，通过原整机、终点圆及全部提前制动。六帧原生接口探针检查阶段及目标重置，未连接执行器，阶段显式注入不算导航。
- 完整工程检查 **2469/2469**（原 2434＋新增 35），原测试逐字保持，无过滤、跳过或豁免；匹配回执 `depth_method/outputs/v4_observation_episode_20261117_v22/engineering_01/engineering_gate.json`。14 项兼容／准入检查通过；`prepared_case12/` 为原 case12、RTX／Sim 6.2 PhysX、240 秒总预算，离线组成 26 层／923 prim／缺失 0。显式 `run.py --mode verify/prepare` 与 `run_sim62.py` 接通，共享批处理仍为 v17。
- 5929 项保护文件及回放输入指纹保持。独立 HTML 内嵌原 v21 完整 960×360／5fps 视频及右侧深度／SAM／近期和长期二维地图，原 RGB 上的范围框为 HTML SVG 叠加；桌面／手机离线图片、切换、完整播放和尾帧跳转通过。新增测试初次两项测试输入错误、仅修裁切仍不能提交的首轮回放、离线环境文件名错误、首个旧状态探针过早期待转向的失败均保留，见 `audit_tooling_attempts.json`；未放宽控制门限掩盖失败。
- 交付凭证 `delivery_receipt.json`，并有 `current_observation_replay.json`、`current_state_probes.json`、`implementation_validation.json`、`integration_validation.json`、`browser_validation.json`。下一次正式运行需新输出绑定最新登记／506 份来源／2469 项回执，审计器显式支持 v22 的工作面完整祖先和连续补看，不能按 v21 每段小转向计次或期限。v22 完整闭环、实际后退、到位精度、实时和硬件仍未验收。
<!-- depth-v22-observation-episode-20261117:end -->

'''
assert b'depth-v22-observation-episode-20261117:begin' not in old
p.write_bytes(text.encode()+old);new=p.read_bytes();assert new.endswith(old)
(O/'project_notes_update.json').write_text(json.dumps(dict(passed=True,before_sha256=sha(old),after_sha256=sha(new),old_content_preserved_as_exact_suffix=True,new_section_only=True),indent=2)+'\n')
print('Project notes updated; previous content preserved.')
