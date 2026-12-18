import hashlib,json
from pathlib import Path
O=Path(__file__).resolve().parent;R=O.parents[2];p=R/'AGENTS.md'
old=(O/'AGENTS_before.md').read_bytes();assert p.read_bytes()==old,'Concurrent project notes changed; do not overwrite'
block='''<!-- depth-v23-route-continuation-20261117:begin -->
## v23 路径跟踪与脱困续接修复（2026-11-17，用户授权）

- 用户在 v22 失败与修复方案分析后要求“开始修复”。新增独立候选 `depth_method/candidates/rgbd-v4-target-centered-v23/`，511 份登记来源；默认仍 rgbd-v4final／v17。原 v22 失败、候选、场景／材质／任务及旧报告保持。[实现与证据 HTML](depth_method/outputs/v4_route_continuation_20261117_v23/index.html)。本轮新增导航 0／模型 0，累计仍 **84／19426**。
- 选路复用原 1.5 厘米跟踪余量＋2.5 毫米控制间隔覆盖；路径偏离复用原 1.2 厘米重规划阈值，替代当前通行分支硬编码的 4 厘米。短连接按已有控制器停稳、对准、前进，再停稳交接主路线。远段跟路径，进入原前视距离才收敛有限终点；终点容差保持。当前 `RoutePolicy` 直接继承 `WorkareaControl`，没有追加历史控制继承链。
- 移除按终点／12 秒计时封禁；受阻姿态、路径、原因和当前地图诊断保留图坐标锚点，每次候选路线通过当前余量规划及连续线段复核后才接续。历史记录不写占据或自由地图，不永久封禁目标，也不因时间到期授予权限。历史数值配置保持，但原黑名单时长不参与 v23 选路；新增数值配置项 0。
- 有正式目标时，短途整机脱困选择要求终点可连接该目标；当前位置圆恢复可通行后仍检查当前续接路线，实际停稳再交接。没有正式目标时保留原局部脱困。原 4 厘米整机余量、连续覆盖和全部提前制动、阶段 2 后退范围、三次实际应用计次、工作面完整祖先、连续补看、原两份停稳前缘与时效、深度量程和评分保持。
- 完整工程 **2497／2497**（原 2469＋新增 28），原测试逐字不变，无过滤／跳过／豁免。10 项核心方法 AST 核对、原定位融合／地图／目标模块及数值配置核对通过；14169 项保护文件保持。显式 `run.py --mode verify/prepare` 与 `run_sim62.py` 接通；14 项兼容准入和六帧原生接口探针通过。`prepared_case12/` 为原 case12、RTX／Sim 6.2 PhysX、240 秒预算，离线 USD 26 层／923 prim／缺失 0。接口阶段及目标切换是注入覆盖，不算导航。
- 原 v22 **1060 帧因果地图／213 次存档语义观测**用于独立旧状态检查，4 个对应地图快照逐格一致；原 **878 个非零指令及全部提前制动**复核通过。79.9／102.8 秒旧状态返回零指令并保留目标，恢复计数 0。90.9 秒仍选择 21 厘米后退，整段车身路径、终点续接及首条 `[-0.03,0]` 原生认证通过。97.5／100.5 秒各自原正式目标可经约 6 厘米低净空连接后续接；97.5 秒原定位参考未就绪，保留零指令等待；100.5 秒候选转向 `[0,-0.4]` 通过整机与全部提前制动。所有新请求未执行，后续旧帧不是其结果，不能算新闭环或实际续接成功。
- 87.6／105.1 秒定位估计位移 1.11／1.35 厘米，事后物理位移均约 0.39 厘米，编码器亦约 0.39 厘米；作为独立定位异常证据保留，融合参数未改，不宣称定位精度修复。真值不进入策略。
- 独立 HTML 保留原 v22 完整 960×360／5fps 视频，左 RGB、右深度／SAM／近期与长期二维地图；原地图上的候选路线明确标注未执行。桌面／手机离线完整播放、末帧跳转和路线切换通过。凭证见 `engineering_01/engineering_gate.json`、`current_state_probes.json`、`implementation_validation.json`、`integration_validation.json`、`browser_validation.json`、`delivery_receipt.json`。
- 本轮未启动新仿真／模型／执行器，未更新评测累计或默认选择。下一次正式运行需新输出重新 prepare，绑定当时最新登记与本候选完整门；审计须支持 v23 余量路线、图锚定失败记录、实际恢复续接，不能沿用终点黑名单期限。v23 完整闭环、实际续接、定位精度、实时与硬件仍未验收。
<!-- depth-v23-route-continuation-20261117:end -->

'''
p.write_bytes(block.encode()+old)
sha=lambda b:hashlib.sha256(b).hexdigest()
receipt=dict(passed=True,old_notes_sha256=sha(old),new_notes_sha256=sha(p.read_bytes()),previous_bytes_preserved=p.read_bytes().endswith(old),scope='Prepend authorized repair receipt only')
(O/'project_notes_update.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))
