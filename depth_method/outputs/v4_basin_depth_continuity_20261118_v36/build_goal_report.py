"""Standalone final evidence report, only after local and continuous acceptance."""
import base64,hashlib,html,json,math
from pathlib import Path
import numpy as np
O=Path(__file__).resolve().parent;R=O.parents[2]
read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();data=lambda p,m:'data:'+m+';base64,'+base64.b64encode(p.read_bytes()).decode()
def fmt(v,scale=1,suffix=''):
 return '—' if v is None or not math.isfinite(float(v)) else f'{float(v)*scale:.2f}{suffix}'
def main():
 stability=read(O/'local_stability_validation.json');assert stability['passed']
 continuous=R/'classroom_scene/evaluations/kitchen20_sim62_transfer12_v36_20261118_v1/runs/kitchen20_12';quality=read(continuous/'continuous_quality_validation.json');assert quality['passed']
 sources=[('v29','首轮获取失败','v4_basin_optimization_20261117_v29','kitchen20_sim62_sink03_v29_local_20261117_r1',None),('v30','近距确认失败','v4_basin_optimization_20261118_v30','kitchen20_sim62_sink03_v30_local_20261118_r1',None),('v33','控制器到达但角度失败','v4_basin_parked_20261118_v33','kitchen20_sim62_sink03_v33_local_20261118_r1','local_review_r1.json'),('v35','几何方向改善但身份等待超时','v4_basin_sim_admission_20261118_v35','kitchen20_sim62_sink03_v35_local_20261118_r1','local_review_r1.json')]
 trials=[]
 for version,label,folder,evaluation,review_name in sources:
  out=O.with_name(folder);case=R/'classroom_scene/evaluations'/evaluation/'runs/kitchen20_03'
  trials.append(dict(version=version,label=label,out=out,case=case,media=out/'local_r1_actual.webm',review=read(out/review_name) if review_name else None,historical=True))
 for i in (1,2,3):trials.append(dict(version='v36',label=f'固定配置局部重复{i}',out=O,case=R/f'classroom_scene/evaluations/kitchen20_sim62_sink03_v36_local_20261118_r{i}/runs/kitchen20_03',media=O/f'local_r{i}_actual.webm',review=read(O/f'local_review_r{i}.json'),historical=False))
 trials.append(dict(version='v36',label='原case12 案板→洗手台连续转移',out=O,case=continuous,media=O/'continuous_actual.webm',review=quality,historical=False))
 ledger=read(O/'goal_trial_ledger.json');assert ledger['new_completed_navigation_runs']==len(trials)
 assert {str(t['case'].relative_to(R)) for t in trials}=={t['case'] for t in ledger['trials']}
 table=[];videos=[];evidence=[]
 for i,t in enumerate(trials):
  case=t['case'];r=read(case/'result.json');runtime=read(case/'actual_runtime_validation.json');lease=read(case/'native_lease_validation.json');g=read(case/'operable_geometry_eval_only.json')['final_score'];m=read(t['media'].with_suffix('.validation.json'))
  assert runtime['passed'] and lease['passed'] and m['passed'] and lease['commands_filtered']==0 and sha(t['media'])==m['video_sha256']
  accepted=bool(t['review'] and t['review']['passed']);angle=math.degrees(abs(g['independent_front_yaw_error_rad']))
  table.append(f'<tr><td>{html.escape(t["version"]+" / "+t["label"])}</td><td>{html.escape(r["outcome"])}</td><td>{"通过" if accepted else "未通过"}</td><td>{r["sim_seconds"]:.1f}s</td><td>{fmt(g.get("physical_body_to_workarea_gap_m"),100,"cm")} / {angle:.2f}°</td><td>{r["frames"]} / {r["semantic_calls"]}</td><td>{len(r["contacts"])}</td></tr>')
  render=read(case/'render_timings.json')['seconds'];wall=r.get('wall_seconds',read(case/'launcher_completion.json').get('wall_s'))
  proof=dict(version=t['version'],label=t['label'],case=str(case.relative_to(R)),outcome=r['outcome'],quality_passed=accepted,frames=r['frames'],SAM=r['semantic_calls'],sim_seconds=r['sim_seconds'],wall_seconds=wall,render_request_mean_s=float(np.mean(render)),render_request_p95_s=float(np.percentile(render,95)),maximum_posthoc_position_error_m=runtime['posthoc_position_error_max_m'],causal_map_frames=lease['source_frames'],all_nonzero_commands=sum(lease['nonzero_commands_by_stage'].values()),original_physical_score=g,visible_review=t['review'],video_sha256=m['video_sha256'],video_duration_s=m['duration_s'],frozen_source_manifest_sha256=sha(case.parents[1]/'frozen_source_sha256.json'))
  depth=case/'depth_continuity_validation.json'
  if depth.exists():proof['depth_continuity']=read(depth)
  if not t['historical']:
   visual=read(case/'visual_source_validation.json');assert visual['passed'];proof['visual_and_material_validation']=visual
  evidence.append(proof)
  videos.append(f'<section class="card" id="trial{i}"><h3>{html.escape(t["version"]+" · "+t["label"])}</h3><p>实际执行，{r["sim_seconds"]:.1f}秒模拟时间；{m["duration_s"]:.1f}秒完整视频，960×360、5fps。原始结果与独立质量验收分列。</p><video controls playsinline preload="none" src="{data(t["media"],"video/webm")}"></video><p class="small">相机请求耗时（含子帧及传输）：均值{np.mean(render)*1000:.1f}ms / P95 {np.percentile(render,95)*1000:.1f}ms；整轮墙钟{wall:.1f}s。同步推理暂停物理，视频播放时长不代表实时执行速度。</p></section>')
 gate=read(O/'engineering_01/engineering_gate.json');depthsum=sum(p.get('depth_continuity',{}).get('witness_count',0) for p in evidence if p['version']=='v36')
 legacy=read(continuous/'scoring_eval_only.json')
 legacy_text=f"原case12旧严格{int(legacy['strict_success'])}/1、旧实用{int(legacy['practical_success'])}/1；本页可见工作区及5°前缘验收{int(quality['passed'])}/1。旧严格另要求间距7.5–18厘米、横向偏差≤8厘米及偏角≤3°，本次约22厘米间距不满足旧严格，案板偏角3.03°也超过旧严格角度。原成绩保持。"
 arrivals=quality['arrivals'];arrivalrows=''.join(f'<tr><td>{a["category"]}</td><td>{a["time_s"]:.1f}s</td><td>{a["physical_gap_m"]*100:.2f}cm</td><td>{a["physical_front_yaw_deg"]:.2f}°</td><td>{html.escape(str(a["visible_working_region"]["visible_center_interval_normalized"]))}</td><td>{"通过" if a["passed"] else "未通过"}</td></tr>' for a in arrivals)
 body=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>盆体定位与1.5米观察区：局部重复及连续闭环完整报告</title><style>body{{margin:0;background:#0b1421;color:#e6eef8;font:16px/1.7 system-ui}}main{{max-width:1160px;margin:auto;padding:26px 18px}}h1{{font-size:29px}}h2{{margin-top:32px}}.card{{background:#17263a;padding:18px;border-radius:12px;margin:18px 0}}table{{width:100%;border-collapse:collapse;table-layout:fixed;font-size:14px}}td,th{{border-bottom:1px solid #345;padding:9px;text-align:left;overflow-wrap:anywhere}}.scroll{{overflow:auto}}.scroll table{{min-width:900px}}video{{width:100%;height:auto;background:black}}pre{{white-space:pre-wrap;overflow-wrap:anywhere}}a{{color:#a7dcff}}.small{{font-size:14px;color:#b9c8da}}.flow{{display:flex;flex-wrap:wrap;gap:10px}}.flow span{{background:#29435f;padding:10px;border-radius:8px}}</style><main>
<h1>盆体定位、1.5米观察区与连续闭环验证</h1><p>最终v36在同一冻结配置下完成原case03的三次局部重复，并完成原case12案板→洗手台连续转移。局部3/3、连续转移1/1通过独立停放质量验收。三次局部重复是同一场景、同一初始条件，不代表跨场景、实时或硬件稳定性。</p>
<div class="card"><p>保留全部实际失败结果，不合并不同版本计算稳定率。最终验收沿用真实间距15–30厘米、物理前缘偏角≤5°、当前可见工作区居中、停稳≥0.5秒、至少两个真实当前身份来源及无接触。当前身份可由真实语义RGB-D或注册深度连续性提供，来源类型和时间分开记录。</p><p>完整工程实际{gate['passed']}/{gate['total']}通过；{gate['applicable_passed']}/{gate['applicable_total']}同步导航适用检查通过。4项已移除的独立控制进程检查仍全部执行并单列，其中原始时序失败保持。未改写“全通过”标志，不据此宣称实时性通过。</p></div>
<h2>最终方案</h2><div class="flow"><span>RGB-D语义首次确认盆体</span><span>→ 约1.5米可停放观察位，面向目标</span><span>→ 两次真实停稳观测</span><span>→ 实测三维前壁中心统一停车与精调</span><span>→ 当前深度维持同一盆体</span><span>→ 原机身与全部提前制动</span></div><p>检测对象是盆体，固定提示词black container，原0.45阈值保持。在约1.5米观察位重建完整参考（保留原1.5厘米路线终点容差，实际观察距离随事件记录）；法线只指导停车姿态，最终以同一实测中心和当前深度接近。近距语义漏检时，当前注册深度须在既有4厘米三维关联范围内匹配原盆体表面，至少20点。深度使用自己的实际帧号与时间，原语义和几何时间不会被刷新。该证据不写自由格，也不替代碰撞或制动检查。阶段二仍允许原有受认证后退，案板分支保持。</p>
<h2>全部实际结果</h2><div class="scroll"><table><tr><th>版本 / 范围</th><th>原始控制器结果</th><th>独立质量</th><th>模拟时长</th><th>终点间距 / 偏角</th><th>帧 / SAM</th><th>接触</th></tr>{''.join(table)}</table></div>
<h2>主要问题及修正证据</h2><p>v29首次完整观测没有保持停稳窗口，未能建立正式目标；v30解决了首次获取与1.5米交接，但近距完整几何与当前身份的年龄、确认编号混用导致超时。v33控制器报告到达，独立偏角仍8.06°，未通过。v35统一了停车和末端对准的实测前壁中心，最终偏角0.32°，但185帧语义身份等待和131帧阶段二后退导致往返，最终间距31.53厘米并超时；异常恢复计数0，不是恢复预算耗尽。</p><p>v36保留同一几何中心，并让当前深度维持已确认的静态盆体身份。最终四次执行实际出现{depthsum}个深度续跟来源，均由原始掩码源、实际深度及因果图坐标独立复核；没有将旧语义时间冒充当前检测。各次详证保留在下面检查摘要。</p>
<h2>原case12连续转移</h2><p><a href="continuous.html">逐段原始RGB与连续交接证据报告</a></p><table><tr><th>目标</th><th>到达时刻</th><th>真实间距</th><th>物理偏角</th><th>人工独立工作区中心区间</th><th>验收</th></tr>{arrivalrows}</table><p>案板按实际木质工作面复核，排除把手与挂环。两段保持同一物理会话、图坐标、初始先验和深度历史；交接无传送，无新增先验。原严格、实用及资产包围盒诊断均保留，不能替代可见工作区验收。</p>
<h2>完整视频</h2><p>每段直接内嵌完整实际视频：左侧RGB，右侧深度、当时实际消费的SAM结果、近期与长期二维地图。SAM空掩码保持空白，没有把深度续跟绘制成新语义检测。所有面板按真实来源时间对齐，不引用未来地图。</p>{''.join(videos)}
<h2>验证与保留边界</h2><p>最终557份冻结来源；原WFOV深度512×512、120°×120°，Isaac Lab3.0 / Sim6.2 PhysX与RTX。原场景、金属材质绑定与shader网络保持，交付相机请求继续检查138个整机后代矩阵。所有实际非零指令及全部原生提前制动按原因果地图独立回放，无过滤；实际定位误差分列在摘要，零失跟不代替定位精度验收。物理真值只用于事后评分和复核，不进入策略。</p><p>默认仍v17；历史候选、失败和报告保持。当前结论限定于静态仿真、原case03重复及原case12连续转移。没有进行硬件验收或实时性能验收。</p><details><summary>完整成绩、来源与检查摘要</summary><pre>{html.escape(json.dumps(dict(local_stability=stability,continuous=quality,trials=evidence),ensure_ascii=False,indent=2))}</pre></details><p><a href="../v4_basin_optimization_20261117_v29/index.html">v29完整失败报告</a> · <a href="../v4_basin_optimization_20261118_v30/index.html">v30完整失败报告</a> · <a href="../v4_basin_parked_20261118_v33/index.html">v33角度失败报告</a> · <a href="../v4_basin_sim_admission_20261118_v35/index.html">v35往返失败报告</a> · <a href="../../../classroom_scene/evaluations/kitchen20_sim62_transfer12_v27_20261117_v1/index.html">原v27连续转移结果</a></p></main></html>'''
 body=body.replace('<h2>原case12连续转移</h2>','<h2>原case12连续转移</h2><p>'+legacy_text+'</p>',1)
 (O/'index.html').write_text(body)
 (O/'goal_report_content_receipt.json').write_text(json.dumps(dict(actual_trials=len(trials),embedded_complete_videos=len(videos),html_sha256=sha(O/'index.html'),scope='allactualgoaltrials; originalhistoricalreportsretained',trial_evidence=evidence),ensure_ascii=False,indent=2)+'\n')
 print(json.dumps(dict(bytes=len(body.encode()),videos=len(videos),report=str(O/'index.html'))))
if __name__=='__main__':main()
