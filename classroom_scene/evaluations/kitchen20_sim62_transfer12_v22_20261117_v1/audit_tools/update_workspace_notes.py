"""Append current-run provenance as a new leading AGENTS section after delivery."""
from pathlib import Path
import hashlib,json
OUT=Path(__file__).resolve().parents[1];ROOT=OUT.parents[2]
read=lambda p:json.loads(p.read_text())
sha=lambda b:hashlib.sha256(b).hexdigest()
def main():
 r=read(OUT/'delivery_receipt.json');assert r['passed']
 verification=read(OUT/'audits/kitchen20_12_lease_replay.json');assert verification['passed']
 count=sum(verification['nonzero_commands_by_stage'].values())
 old=(ROOT/'AGENTS.md').read_bytes();marker='depth-v22-continuous-inference-20261117'
 assert marker.encode() not in old
 note=f'''<!-- {marker}:begin -->
## v22 单次连续闭环执行（2026-11-17，用户新授权）

- 用户在 v22 修复后要求“执行”。仅正式运行原 **case12 案板→洗手架一次**；显式 v22、RTX／Sim 6.2 PhysX、修正场景 `sink-facing-arrival-20261116`、原 WFOV 512×512／120°×120°、240 秒总预算与 45 秒启动预算保持，未调参、未自动重试。[完整 HTML 报告](classroom_scene/evaluations/kitchen20_sim62_transfer12_v22_20261117_v1/index.html)。
- **105.9 秒以 `v4_recovery_budget_exhausted` 结束，整例 0/1**。案板于 **67.5 秒**确认到达，原始 RGB 工作面独立复核与原前缘对正合同通过：偏角 **2.48°**、机身到工作区间距 **22.24 厘米**；包含把手／挂环的资产包围盒中心原始诊断仍保留，未替代原可见工作面评分。67.6 秒进入洗手架段，后者未到达；整例原实用／原严格均 0/1。
- 实际 **1060 帧／213 次 SAM**（案板136、洗手架77），障碍接触0、失跟0帧，事后最大位置误差 **15.27 厘米**；零失跟不代替精度验收。154帧无正式目标且当前检测无有效几何状态中，133帧正向动作，观测逻辑错误停车0帧。
- 案板补看于60.0秒发出、60.1秒实际应用，持续至64.6秒恢复有效观测，估计转角 **41.34°**，只计1次恢复。3次原始实例裁切观测由完整祖先覆盖及当前工作面深度核验；原始mask、工作面、完整祖先与估计图坐标重算通过。案板650／655停稳对刷新测量，最终到位前缘源668／670保留原2秒时效。观察与前缘验证均来自本轮真实动作后的数据。
- 洗手架段88.0秒当前外接圆受阻；88.8秒重观测实际计1次，91.0秒后退脱困计第2次，规划21厘米、原速度−0.03 m/s，**65帧阶段2非零后退**，97.5秒结束，事后物理位移 **18.88厘米**且当前圆恢复可通行。98.3秒第二次重观测计第3次；再次前进后105.3秒又受阻，估计位置距倒车起点 **2.89厘米**，105.9秒预算耗尽。末端存档有2个占据格进入0.4377745608米规划圆，最大4.68毫米；不是实际机身接触。局部脱困实际完成，但后续路线仍回到相近受阻区域，不宣称连续转移成功。
- 506份来源启动前归档并于结束后复核；匹配 **2469/2469** 工程门复用，本轮未重跑完整门。显式v22审计支持工作面完整祖先、连续补看、实际应用计次及阶段2后退；**1060帧因果地图、全部 {count} 个非零指令与全部原生提前制动**回放通过，脱困整段车身路径和终点原圆净空也重新核验，无过滤／跳过／豁免。控制合同通过不表示整例成功。
- 连续交接XY估计差0，偏航观测更新8.96e-6 rad，事后物理XY步差3.84e-6米；原先验／图坐标／深度历史保持，无传送。到达及交接两侧接收器均停稳，新目标首条指令为已认证退出转向。首版继承审计错误要求新目标首条请求也为零，原失败保存于`audit_attempt_01/`；修正只核对实际交接停稳及新目标指令的原退出权限，未修改策略或阈值。其他工具诊断见`audit_tooling_attempts.json`。
- 正式1062次相机请求、另5次预检，每次138个整机后代GPU Fabric矩阵，最大误差9.28e-7；26项材质绑定及39份shader网络保持。HTML直接内嵌960×360／5fps完整视频，左RGB、右深度／SAM／近期与长期二维地图；531个合成帧全部因果对齐，视频106.2秒含末帧显示。完整离线播放、尾段跳转、桌面／手机页面检查通过。
- {r['old_protected_files']}项保护文件中{r['byte_identical_protected_files']}项逐字保持，唯一授权变化为全部核验后更新`classroom_scene/current_evaluation.json`并归档原最新结果；累计 **{r['cumulative_navigation_runs']}次导航／{r['cumulative_SAM_calls']}次SAM**。v22本次正式1份失败，不与v17／v18／v19／v21混算；默认仍v17，原场景／任务／材质、候选来源和历史报告保持。本轮仿真／相机／语义服务退出，其他任务未停止，旧NFS入口未恢复。
- 凭证为本轮`verification.json`、`v4_execution_validation.json`、`v22_behavior_validation.json`、`failure_chain.json`、`continuous_transfer_validation.json`、`near_field_analysis.json`、`browser_validation.json`与`delivery_receipt.json`。原`navigation_stack.json`继承描述限制另列；本轮没有失败后自动修策略或重试。下一次运行须新输出重新prepare绑定最新登记；成功连续转移、广泛稳定性、实时与硬件仍未验收。
<!-- {marker}:end -->

'''.encode()
 (ROOT/'AGENTS.md').write_bytes(note+old)
 assert (ROOT/'AGENTS.md').read_bytes()[len(note):]==old
 (OUT/'workspace_notes_update.json').write_text(json.dumps(dict(passed=True,path='AGENTS.md',before_sha256=sha(old),after_sha256=sha(note+old),prior_content_byte_identical=True,new_section=marker),indent=2)+'\n')
 print('workspace notes updated with prior contents preserved')
if __name__=='__main__':main()
