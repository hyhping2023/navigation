"""Prepend factual current-run notes after verified delivery; preserve all prior bytes."""
from pathlib import Path
import hashlib,json
O=Path(__file__).resolve().parents[1];R=O.parents[2]
read=lambda p:json.loads(p.read_text());sha=lambda b:hashlib.sha256(b).hexdigest()
def main():
 r=read(O/'delivery_receipt.json');assert r['passed']
 v=read(O/'audits/kitchen20_12_lease_replay.json');assert v['passed']
 s=read(O/'summary.json')['run'];b=read(O/'v27_behavior_validation.json');route=read(O/'route_behavior_summary.json');scores=read(O/'v4_task_scores.json')
 camera=read(O/'robot_visual_validation.json');media=read(O/'media_validation.json')['videos'][0];align=read(O/'alignment_validation.json')
 chain=read(O/'failure_chain.json');transfer=read(O/'continuous_transfer_validation.json')
 old=(R/'AGENTS.md').read_bytes();marker='depth-v27-continuous-inference-20261117';assert marker.encode() not in old
 details=[]
 for a in scores['cases'][0]['reviewed_arrivals']:
  independent=a['independent_review'];details.append(f"{a['category']} 于 {a['time_s']:.1f} 秒控制器确认到达；独立前缘偏角 {independent['independent_front_yaw_error_rad']*180/3.141592653589793:.2f}°、间距 {independent['physical_body_to_workarea_gap_m']*100:.2f} 厘米，原可见工作面／前缘评分 {'通过' if independent['success'] else '未通过'}。")
 direct=read(O/'direct_faucet_validation.json');experiment=read(O/'transfer_observation_validation.json')
 note=f'''<!-- {marker}:begin -->
## v27 下一目标1.5米观察区实验与单次连续闭环（2026-11-17，用户新授权）

- 用户要求尝试先到下一目标1.5米范围内可停放位置、面朝目标、重新观测后再接近，并完成一次闭环。新增独立候选 `depth_method/candidates/rgbd-v4-target-centered-v27/`；仅下一目标转移启用，首段案板控制保持。粗转移不依赖前缘，目标图锚定保持，选点复用原余量路线。到位后原停稳目标对重建近处目标并释放旧前缘，即使中心变化不足原4厘米；前缘仍须原停稳深度对与2秒时效，正常观察不计异常恢复。新增数值项仅用户指定1.5米，其他地图／定位／机身／速度／恢复预算和评分保持。本轮仅正式执行原 **case12 案板→洗手架一次**，显式 v27、RTX／Sim 6.2 PhysX、修正场景 `sink-facing-arrival-20261116`、原 WFOV 512×512／120°×120°、240 秒总预算及45秒启动预算保持；未调参、未自动重试。[完整HTML](classroom_scene/evaluations/kitchen20_sim62_transfer12_v27_20261117_v1/index.html)。
- **{r['sim_seconds']:.1f}秒以 `{r['outcome']}` 结束，原前缘对正整例 {scores['successes']}/1**；原实用／严格 {int(s['practical_success'])}/1、{int(s['strict_success'])}/1。{''.join(details) if details else '没有控制器确认到达。'}洗手架段{'已启动' if r['second_leg_started'] else '未启动'}。包含附件的资产包围盒诊断保持，不替代可见工作面复核。
- 实际 **{r['frames']}帧／{r['SAM_calls']}次SAM**，障碍接触{r['contacts']}、失跟{r['tracking_failed_frames']}帧；事后最大位置误差{s['max_position_error_m']*100:.2f}厘米，零失跟不代替精度验收。阶段2非零后退{b['stage2_reverse_nonzero_frames']}帧，实际应用反馈计入恢复{len(b['actual_recovery_applications'])}次，各段原三次预算独立。
- 新观察区实际停稳面朝目标{experiment['observation_checkpoints']}次、近处目标重建{experiment['near_target_rebuilds']}次、新停稳前缘{experiment['near_front_rebuilds']}次；新前缘建立后洗手架阶段2正向指令{experiment['sink_stage2_forward_after_checkpoint']}帧。完整时序与失败／成功边界见 `transfer_observation_validation.json`，检查点完成不自动代表整例通过。
- 水龙头通过普通目标字段直接定位，实际sink请求{direct['sink_requests']}次，停稳目标提交{direct['sink_geometry_commits']}个窗口；独立重算{direct['sink_geometric_front_sources']}份当前深度几何前缘。盆体／架子配对、偏移标定、独立landmark和中位高度门均未使用。附近几何前缘没有盆体身份保证，其实际选择和停止链条见 `direct_faucet_validation.json` 与 `failure_chain.json`；取消语义依赖未删除真实障碍。
- 路线偏离停车重接{len(route['reconnect_events'])}次，有实际后续路线的脱困完成{len(route['actual_continuation_events'])}次；未发生分支不作验收。原17.5毫米路线余量、原圆、整机连续覆盖、全部提前制动与原定位融合保持。
- 524份来源启动前归档、结束后逐字复核；本次实验完整工程 **2564／2564**（原v26的2541＋新增23）通过，无过滤／跳过／豁免；正式执行使用匹配的新回执。{v['source_frames']}帧因果地图、全部{sum(v['nonzero_commands_by_stage'].values())}个非零指令及全部原生提前制动回放通过，无过滤／跳过／豁免。执行合同通过不表示导航成功。
- 正式{camera['navigation_capture_requests']}次相机请求、另{camera['preflight_request_count']}次预检，每次138个整机后代GPU Fabric矩阵，最大误差{camera['maximum_matrix_error']:.3g}；26项材质绑定／39份shader网络保持。HTML直接内嵌960×360／5fps完整视频，左RGB、右深度／SAM／近期与长期二维地图，{align['checked_frames']}个合成帧因果对齐，视频{media['duration_s']:.1f}秒含末帧展示，离线桌面／手机播放和尾段跳转通过。
- {r['old_protected_files']}项保护文件中{r['byte_identical_protected_files']}项逐字保持，唯一登记变化为全部核验后更新 `classroom_scene/current_evaluation.json` 并归档旧最新结果；累计 **{r['cumulative_navigation_runs']}次导航／{r['cumulative_SAM_calls']}次SAM**。根AGENTS随后仅追加本节，旧内容逐字保留。默认仍v17，场景／任务／材质、旧候选和报告保持；本轮自有服务退出，其他任务未停止，未恢复旧NFS。
- 凭证见 `transfer_observation_validation.json`、`verification.json`、`v4_execution_validation.json`、`v27_behavior_validation.json`、`direct_faucet_validation.json`、`failure_chain.json`、`continuous_transfer_validation.json`、`near_field_analysis.json`、`browser_validation.json` 与 `delivery_receipt.json`。继承元数据和工具尝试另列；失败后没有继续修策略或重试，下次须新输出重新prepare。单例不代表广泛稳定性、实时或硬件验收。
<!-- {marker}:end -->

'''.encode()
 (R/'AGENTS.md').write_bytes(note+old);assert (R/'AGENTS.md').read_bytes()[len(note):]==old
 (O/'workspace_notes_update.json').write_text(json.dumps(dict(passed=True,path='AGENTS.md',before_sha256=sha(old),after_sha256=sha(note+old),prior_content_byte_identical=True,new_section=marker),indent=2)+'\n')
 print('notes updated; prior bytes retained')
if __name__=='__main__':main()
