"""Publish the verified experiment only after the full completion pre-audit."""
import copy,hashlib,json
from datetime import datetime,timezone
from pathlib import Path
O=Path(__file__).resolve().parent;R=O.parents[2];read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):
 tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
def main():
 pre=read(O/'goal_prepublication_audit.json');assert pre['passed'];report=O/'index.html';browser=read(O/'goal_browser_validation.json');assert browser['passed'] and browser['html_sha256']==sha(report)
 registry=R/'classroom_scene/current_evaluation.json';old_expected='1bdf9d14292087c1727043bc6d9804c09b9a9dcc5d513625ff436d671802352e';assert sha(registry)==old_expected,'Registry changed externally; do not overwrite'
 ledger=read(O/'goal_trial_ledger.json');stability=read(O/'local_stability_validation.json');case=R/'classroom_scene/evaluations/kitchen20_sim62_transfer12_v36_20261118_v1/runs/kitchen20_12';quality=read(case/'continuous_quality_validation.json');assert quality['passed'];result=read(case/'result.json');runtime=read(case/'actual_runtime_validation.json');gate=read(O/'engineering_01/engineering_gate.json');scoring=read(case/'scoring_eval_only.json')
 protected={}
 for t in ledger['trials']:
  p=R/t['case'];data=read(p.parents[1]/'protected_before.json')
  for name,digest in data.items():
   if name in protected:assert protected[name]==digest
   protected[name]=digest
 for folder in ['v4_basin_optimization_20261117_v29','v4_basin_optimization_20261118_v30','v4_basin_parked_20261118_v33','v4_basin_sim_admission_20261118_v35','v4_basin_depth_continuity_20261118_v36']:
  for name,digest in read(O.with_name(folder)/'protected_before.json').items():
   if name in protected:assert protected[name]==digest
   protected[name]=digest
 assert all(sha(R/n)==h for n,h in protected.items()),'Protected input/source changed before publication'
 write(O/'final_protected_sources_before.json',protected)
 old=read(registry);assert old['selected_navigation_policy']=='rgbd-v4-target-centered-dev-v17'
 archive=O/'registry_before_goal.json';assert not archive.exists();archive.write_bytes(registry.read_bytes())
 notes=R/'AGENTS.md';notes_archive=O/'AGENTS_before_goal.md';assert not notes_archive.exists();notes_archive.write_bytes(notes.read_bytes())
 reg=copy.deepcopy(old);previous=['latest_evaluation','latest_navigation_evaluation','latest_complete_report','latest_single_case_report']
 for k in previous:reg['before_v36_goal_'+k]=copy.deepcopy(old[k])
 latest=dict(path=str(case.parents[1].relative_to(R)),report=str((O/'continuous.html').relative_to(R)),complete_comparison_report=str(report.relative_to(R)),policy='rgbd-v4-target-centered-dev-v36',generation='rgbd-v4',suite='scanned-kitchen20-v2',cases=['kitchen20_12'],scene_revision_at_execution=reg['scene_revision'],scores_apply_to_corrected_scene=True,renderer='isaacsim_rtx',runtime='Isaac Lab3.0 / Isaac Sim6.2 PhysX',completed_results=1,distinct_initial_cases=1,new_distinct_initial_cases=0,outcome=result['outcome'],sim_seconds=result['sim_seconds'],frames=result['frames'],semantic_calls=result['semantic_calls'],collisions=len(result['contacts']),new_arrival_protocol='visible_workarea_with_explicit_current_semantic_or_registered_depth_continuity_v36',independent_visible_quality_success=True,source_completed=True,second_leg_started=True,original_task_scoring_preserved=scoring,max_posthoc_position_error_m=runtime['posthoc_position_error_max_m'],engineering_full_total=gate['total'],engineering_full_passed=gate['passed'],engineering_all_checks_passed=gate['all_checks_passed'],engineering_applicable_synchronous_passed=gate['applicable_passed'],engineering_applicable_synchronous_total=gate['applicable_total'],policy_source_files=557,default_final_policy_changed=False,real_time_accepted=False,hardware_accepted=False)
 reg['latest_evaluation']=copy.deepcopy(latest);reg['latest_navigation_evaluation']=copy.deepcopy(latest);reg['latest_complete_report']=str(report.relative_to(R));reg['latest_single_case_report']=str((O/'continuous.html').relative_to(R));reg['latest_optimized_candidate']='rgbd-v4-target-centered-dev-v36'
 reg['navigation_runs']=ledger['cumulative_completed_navigation_runs'];reg['semantic_model_calls']=ledger['cumulative_completed_navigation_SAM_calls'];reg['corrected_scene_navigation_runs']=old['corrected_scene_navigation_runs']+ledger['new_completed_navigation_runs']
 reg['basin_observation_goal_20261118']=dict(status='verified_local_repetition_and_original_continuous_case',report=str(report.relative_to(R)),all_actual_trial_ledger=ledger,local_stability=stability,continuous_quality_path=str((case/'continuous_quality_validation.json').relative_to(R)),source_preservation_scope='Frozen parent candidates plus all admitted release/scene/task/material inputs; authorized registry and additive AGENTS update only',offline_model_work_separate_from_navigation=dict(v28_image_encodings=79,v29_prompt_comparison_image_encodings=87,v29_prompt_decodes=261,v29_static_holdout_image_encodings=12),old_failing_versions_preserved=['v29','v30','v33','v35'],default_policy_changed=False)
 changed=[k for k in old if reg[k]!=old[k]];allowed=set(previous+['navigation_runs','semantic_model_calls','corrected_scene_navigation_runs']);assert set(changed)<=allowed
 write(registry,reg)
 gaps=[r['physical_gap_m']*100 for r in stability['runs']];angles=[r['front_angle_deg'] for r in stability['runs']];arr='；'.join(f"{r['category']} {r['time_s']:.1f}秒、间距{r['physical_gap_m']*100:.2f}厘米、偏角{r['physical_front_yaw_deg']:.2f}°" for r in quality['arrivals'])
 note=f'''<!-- depth-v36-basin-stable-continuous-20261118:begin -->
## v36 盆体深度连续性、三次局部重复与原连续闭环（2026-11-18，持续优化目标）

- 用户授权持续优化、稳定后接入闭环并可放宽无效规则。最终独立候选 `depth_method/candidates/rgbd-v4-target-centered-v36/`，557份冻结来源，默认仍v17。[完整HTML](depth_method/outputs/v4_basin_depth_continuity_20261118_v36/index.html)，保留v29/v30/v33/v35全部真实失败和完整视频。
- 原case03同一冻结配置三次均到达并通过独立停放验收：真实间距{min(gaps):.2f}–{max(gaps):.2f}厘米、物理前缘偏角{min(angles):.2f}–{max(angles):.2f}°，接触0；三次是同一场景重复，不是三种不同案例。全部实际非零指令和提前制动、因果地图、原始深度续跟来源、完整相机/材质及离线播放核验通过。随后才正式执行原case12连续案板→洗手台，{arr}，两段均通过可见工作区独立复核和实际0.5秒停稳，保持原物理/图坐标/先验/深度历史，无传送。原case12旧严格0/1、旧实用1/1保持；旧严格另要求7.5–18厘米间距、横向≤8厘米及3°，本次约22厘米间距不满足旧严格，案板3.03°也超过其角度。可见工作区及5°前缘验收1/1单列，不替代旧严格。
- sink检测为盆体，固定 `black container`、0.45阈值。先到约1.5米可停放观察位并面向目标，原两次停稳观测重建参考；同一实测三维前壁中心用于停车与末端对准。语义漏检时，以原4厘米三维关联范围和20点最低要求，从当前注册深度维持已确认盆体身份。语义、完整几何及当前深度的来源编号/时间分开，旧语义和几何不重打时间；不生成自由格。没有新增数值调参项，案板控制、真实障碍、原机身与全部提前制动保持。1.5米观察含原1.5厘米路线终点容差。
- 完整工程全部2643项执行，原始通过{gate['passed']}/2643，适用同步导航2639/2639通过。4项已移除独立控制进程检查仍执行并单列原始失败；v35只是接通既有同步分组的明确仿真准入，未改原测试/断言或运动检查。未宣称全套全通过、实时或硬件通过。
- v29首次目标窗口失败；v30近距确认超时；v33控制器报到达但独立偏角8.06°失败；v35最终偏角0.32°、间距31.53厘米，185帧身份等待和131帧阶段二负向动作后120秒超时，异常恢复计数0。本目标共{ledger['new_completed_navigation_runs']}次真实导航、{ledger['new_navigation_SAM_calls']}次导航SAM，包含全部失败；累计{reg['navigation_runs']}次导航／{reg['semantic_model_calls']}次导航SAM。静态离线模型工作另列，v31/v32/v34未执行导航。
- 报告直接内嵌全部8段完整960×360／5fps VP9视频，左RGB、右原深度/SAM/近期与长期二维地图，无未来来源；桌面/手机离线全片播放和尾段跳转通过。26项材质绑定／39份shader网络保持，交付相机请求逐一核验138个整机后代。启动Fabric未同步尝试单列保留，不作为交付相机。原严格/实用及资产包围盒诊断均保持，不替代可见工作面复核；真值仅事后评分。
- 全部核验后归档旧登记并更新最新报告/实际累计；默认、旧候选、场景/任务/材质与历史报告保持，仅本轮自有服务退出，未停止其他任务、未恢复旧NFS。证据见 `local_stability_validation.json`、各例 `actual_runtime_validation.json`／`depth_continuity_validation.json`／`native_lease_validation.json`／`visual_source_validation.json`、连续 `continuous_quality_validation.json` 与最终 `goal_completion_audit.json`。该结论限定静态仿真原case03重复和原case12，不代表广泛场景、实时或硬件验收。
<!-- depth-v36-basin-stable-continuous-20261118:end -->

'''
 notes.write_bytes(note.encode()+notes_archive.read_bytes());assert notes.read_bytes().endswith(notes_archive.read_bytes())
 changed_protected={n:dict(before=h,after=sha(R/n)) for n,h in protected.items() if sha(R/n)!=h};assert set(changed_protected)<=set(['classroom_scene/current_evaluation.json','AGENTS.md'])
 assert reg['selected_navigation_policy']==old['selected_navigation_policy'] and reg['final_navigation_release']==old['final_navigation_release'] and reg['report']==old['report']
 preservation=dict(passed=True,protected_files_checked=len(protected),authorized_changes=changed_protected,old_registry_sha256=sha(archive),old_AGENTS_sha256=sha(notes_archive),old_AGENTS_bytes_retained_verbatim=True,default_policy_unchanged=True,other_registry_keys_byte_value_preserved=True)
 write(O/'final_preservation_validation.json',preservation)
 receipt=dict(passed=True,published_at_utc=datetime.now(timezone.utc).isoformat(),old_registry_sha256=sha(archive),new_registry_sha256=sha(registry),new_AGENTS_sha256=sha(notes),report_sha256=sha(report),registry_old_keys_changed=changed,navigation_runs=reg['navigation_runs'],navigation_SAM_calls=reg['semantic_model_calls'],goal_new_executions=ledger['new_completed_navigation_runs'],goal_new_navigation_SAM_calls=ledger['new_navigation_SAM_calls'],default_policy_unchanged=True,notes_additive=True)
 write(O/'publication_receipt.json',receipt);print(json.dumps(receipt))
if __name__=='__main__':main()
