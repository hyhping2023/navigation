"""Prepend factual current-run notes after verified delivery; preserve all prior bytes."""
from pathlib import Path
import hashlib,json
O=Path(__file__).resolve().parents[1];R=O.parents[2]
read=lambda p:json.loads(p.read_text());sha=lambda b:hashlib.sha256(b).hexdigest()
def main():
 r=read(O/'delivery_receipt.json');assert r['passed']
 v=read(O/'audits/kitchen20_12_lease_replay.json');assert v['passed']
 s=read(O/'summary.json')['run'];b=read(O/'v23_behavior_validation.json');route=read(O/'route_behavior_summary.json');scores=read(O/'v4_task_scores.json')
 camera=read(O/'robot_visual_validation.json');media=read(O/'media_validation.json')['videos'][0];align=read(O/'alignment_validation.json')
 chain=read(O/'failure_chain.json');transfer=read(O/'continuous_transfer_validation.json')
 old=(R/'AGENTS.md').read_bytes();marker='depth-v23-continuous-inference-20261117';assert marker.encode() not in old
 details=[]
 for a in scores['cases'][0]['reviewed_arrivals']:
  independent=a['independent_review'];details.append(f"{a['category']} 于 {a['time_s']:.1f} 秒控制器确认到达；独立前缘偏角 {independent['independent_front_yaw_error_rad']*180/3.141592653589793:.2f}°、间距 {independent['physical_body_to_workarea_gap_m']*100:.2f} 厘米，原可见工作面／前缘评分 {'通过' if independent['success'] else '未通过'}。")
 note=f'''<!-- {marker}:begin -->
## v23 单次连续闭环执行（2026-11-17，用户要求继续）

- 用户在 v23 修复交付后要求“继续”。正式执行原 **case12 案板→洗手架一次**，显式 v23、RTX／Sim 6.2 PhysX、修正场景 `sink-facing-arrival-20261116`、原 WFOV 512×512／120°×120°、240 秒总预算及 45 秒启动预算保持；未调参、未自动重试。[完整 HTML](classroom_scene/evaluations/kitchen20_sim62_transfer12_v23_20261117_v1/index.html)。
- **{r['sim_seconds']:.1f} 秒以 `{r['outcome']}` 结束，原前缘对正整例 {scores['successes']}/1**；原实用／严格分别 {int(s['practical_success'])}/1、{int(s['strict_success'])}/1。{''.join(details) if details else '本轮没有控制器确认到达。'}洗手架段{'已启动' if r['second_leg_started'] else '未启动'}；包含附件的资产包围盒原诊断保留，不替代可见工作面复核。
- 实际 **{r['frames']} 帧／{r['SAM_calls']} 次 SAM**，障碍接触 {r['contacts']}、失跟 {r['tracking_failed_frames']} 帧；事后最大位置误差 **{s['max_position_error_m']*100:.2f} 厘米**。零失跟不代替精度验收。阶段 2 非零后退 {b['stage2_reverse_nonzero_frames']} 帧、实际应用反馈计入恢复 {len(b['actual_recovery_applications'])} 次，各段原预算独立。
- 路线偏离停车重接实际 {len(route['reconnect_events'])} 次；有实际后续路线的脱困完成 {len(route['actual_continuation_events'])} 次。选择路线的原规划圆＋17.5 毫米余量／原增净空连接段、已选脱困终点后续路线和实际续走事件均按原因果地图独立核验；未触发分支不算完成。失败路径记录不生成障碍或自由格，不靠计时到期授权新路线。定位融合未在 v23 修复，实际偏移另列事后证据。
- 本轮洗手架末端原规划圆仍可通行，没有重现 v22 的外接圆受阻链条。108.6 秒前缘更新中断第1次补看，108.8／110.8 秒又实际计入第2／3次；109.7／111.7 秒视图恢复时完整观测仍等待停稳确认，下一帧又转向对正。109.4 秒盆体＋水龙头配对判完整，110.4 秒切换整架主检测并触碰右／下边界；正式目标仍为784来源，仅前缘有两次实质更新。最后表面源112.4秒，终止时7.5秒已过原2秒时效，等待前缘后恢复预算耗尽。原 mask 外接框重算与原 RGB／HTML 框见 `view_conflict_analysis.json`；不把检测范围切换说成目标位置反复提交。
- 511 份来源于启动前归档并在结束后逐字复核；匹配 **2497/2497** 完整工程门复用，本轮未重跑全门。{v['source_frames']} 帧因果地图、全部 **{sum(v['nonzero_commands_by_stage'].values())} 个非零指令和全部原生提前制动**回放通过；无过滤、跳过或豁免。工作面完整祖先、停稳前缘、补看单次计费、原阶段 2 后退与实际交接分别审计；控制合同通过不等于任务成功。
- 正式 {camera['navigation_capture_requests']} 次相机请求、另 {camera['preflight_request_count']} 次预检，每次核验 138 个整机后代 GPU Fabric 矩阵，最大误差 {camera['maximum_matrix_error']:.3g}；26 项材质绑定、39 份 shader 网络保持。独立 HTML 直接内嵌 960×360／5fps 完整视频，左 RGB、右深度／SAM／近期和长期二维地图；{align['checked_frames']} 个合成帧因果对齐，视频 {media['duration_s']:.1f} 秒含末帧展示。桌面／手机离线图片、完整播放、末端跳转通过。
- {r['old_protected_files']} 项保护文件中 {r['byte_identical_protected_files']} 项逐字保持，唯一授权登记变化为核验后更新 `classroom_scene/current_evaluation.json` 并归档旧最新结果；累计 **{r['cumulative_navigation_runs']} 次导航／{r['cumulative_SAM_calls']} 次 SAM**。默认仍 v17；旧来源、场景／任务／材质与报告保留，v23 单次结果不与其他修订混算。本轮自有仿真／相机／语义进程退出，其他任务未停止，未恢复旧 NFS。
- 凭证见 `verification.json`、`route_continuation_validation.json`、`route_behavior_summary.json`、`view_conflict_analysis.json`、`v4_execution_validation.json`、`v23_behavior_validation.json`、`failure_chain.json`、`continuous_transfer_validation.json`、`browser_validation.json` 与 `delivery_receipt.json`。继承元数据限制和本轮工具尝试单列。单次导航不代表广泛稳定性、实时或硬件验收；后续运行须新输出重新 prepare 绑定最新登记。
<!-- {marker}:end -->

'''.encode()
 (R/'AGENTS.md').write_bytes(note+old);assert (R/'AGENTS.md').read_bytes()[len(note):]==old
 (O/'workspace_notes_update.json').write_text(json.dumps(dict(passed=True,path='AGENTS.md',before_sha256=sha(old),after_sha256=sha(note+old),prior_content_byte_identical=True,new_section=marker),indent=2)+'\n')
 print('notes updated; prior bytes retained')
if __name__=='__main__':main()
