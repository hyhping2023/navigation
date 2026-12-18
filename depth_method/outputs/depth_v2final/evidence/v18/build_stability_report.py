"""Present three fresh trials of ONE unchanged case, with original scores."""
from pathlib import Path
import sys,json,hashlib,math,os,subprocess
H=Path(__file__).resolve().parent;R=H.parents[2];PY=R/'our_method/.venv/bin/python'
read=lambda p:json.loads(p.read_text())
write=lambda p,d:p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
series=read(H/'native_series_complete.json');assert read(H/'all_trial_audits_complete.json')['passed']
assert series['completed']==3
presentation=H/'presentation_only';(presentation/'native').mkdir(parents=True,exist_ok=False)
cases=[];metrics=[];aliases=[];gate=read(H/'run_01/engineering_gate.json')
frozen=read(H/'run_01/frozen_source_sha256.json')
for index in [1,2,3]:
    run=H/f'run_{index:02d}';review=H/f'review_trial_{index:02d}';folder=run/'native/door_cold_start_09'
    assert read(run/'frozen_source_sha256.json')==frozen
    assert read(run/'validation_final.json')['passed'] and read(run/'validation_final.json')['current_source_matches_frozen']
    complete=read(run/'completion_receipt.json');assert complete['executed']==1 and complete['all_safety_replays_passed']
    score=read(folder/'scoring_eval_only.json');result=read(folder/'result.json');analysis=read(review/'run_analysis.json')[0]
    alias=f'door_cold_start_09__trial_{index:02d}'
    (presentation/'native'/alias).symlink_to(folder,target_is_directory=True)
    original=complete['cases'][0];cases.append(dict(original,case=alias,presentation_alias_only=True,
        original_case='door_cold_start_09',actual_source_case=str(folder),source_run=str(run)))
    aliases.append(dict(alias=alias,original_case='door_cold_start_09',actual_source_case=str(folder),
        result_sha256=sha(folder/'result.json'),score_sha256=sha(folder/'scoring_eval_only.json'),
        decisions_sha256=sha(folder/'decisions.jsonl')))
    metrics.append(dict(trial=index,original_case=result['case'],outcome=result['outcome'],
        sim_seconds=result['sim_seconds'],wall_seconds=result['wall_seconds'],strict=score['strict_success'],practical=score['practical_success'],
        contacts=len(result['contacts']),gap_cm=score['GT_nearest_body_front_gap_m']*100,
        lateral_cm=score['GT_lateral_error_m']*100,yaw_deg=math.degrees(score['GT_yaw_error_rad']),
        identity_s=analysis['first_identity_anchor_s'],handover_s=analysis['stage_statistics']['3']['first_s'],
        refinement_s=result['sim_seconds']-analysis['stage_statistics']['3']['first_s'],frames=result['frames'],semantic_calls=result['semantic_calls'],
        nonzero_commands=sum(original['lease_replay']['nonzero_commands_by_stage'].values())))
totals=dict(completed_trials=3,distinct_cases=1,strict=sum(x['strict'] for x in metrics),
    practical=sum(x['practical'] for x in metrics),contacts=sum(x['contacts'] for x in metrics),
    frames=sum(x['frames'] for x in metrics),semantic_calls=sum(x['semantic_calls'] for x in metrics),
    nonzero_commands=sum(x['nonzero_commands'] for x in metrics))
assert series['stable_by_predeclared_single_case_criterion']==all(x['strict'] and x['contacts']==0 for x in metrics)
write(H/'stability_metrics.json',dict(totals=totals,trials=metrics,decision=series['decision'],
    policy_algorithms_changed=True,not_a_heldout_success_rate=True,original_scores_preserved=True,real_time_accepted=False))
write(H/'report_aliases.json',dict(presentation_only=True,original_case_ids_and_scores_unchanged=True,aliases=aliases))
write(presentation/'completion_receipt.json',dict(revision='rgbd-v2-staged-recovery-dev-v18',cases=cases,
    engineering_passed=gate['passed'],engineering_tests=gate['total'],engineering_failed=gate['failed'],
    all_safety_replays_passed=True,presentation_only=True,completed_fresh_trials=3,distinct_original_cases=1,
    original_source_runs=[f'run_{i:02d}' for i in [1,2,3]]))
write(presentation/'validation_final.json',dict(passed=True,presentation_only=True,
    validation_scope='aggregate_of_three_separately_validated_original_runs_not_new_execution',
    original_validation_sha256={f'run_{i:02d}':sha(H/f'run_{i:02d}/validation_final.json') for i in [1,2,3]}))
rows=''.join('<tr>'+''.join('<td>'+str(v)+'</td>' for v in [x['trial'],f"{x['identity_s']:.1f}" if x['identity_s'] is not None else '未确认',
    f"{x['handover_s']:.1f}",f"{x['refinement_s']:.1f}",f"{x['sim_seconds']:.1f}",f"{x['wall_seconds']/60:.1f}",f"{x['gap_cm']:.2f}",f"{x['lateral_cm']:.2f}",f"{x['yaw_deg']:.2f}",
    '通过' if x['strict'] else '失败',x['contacts']])+'</tr>' for x in metrics)
decision=('三次均严格通过且无接触，按用户要求保留v18当前导航算法，停止针对这个基准继续调参。'
    if series['stable_by_predeclared_single_case_criterion'] else '未达到预先约定的三次严格通过，需根据实际失败分析后另立修订，不能修改评分或用成功重试覆盖失败。')
note=f'''<section class="card"><h2>同一门口09的三次预先编号稳定性试验</h2>
<p>只有一个原始case：door_cold_start_09。下方trial_01/02/03是新会话重复试验的展示别名，原始case ID、初态、导航结果和评分文件均未修改；不是三个不同测试案例，也不是留出集。旧v14与v15各一过一败、v16单次88.1秒失败、v17单次74.4秒失败均不计入本轮分母。v16后两次按预定规则未启动。v15第二次89.1秒精调超时，第三次按预定规则未启动；全部失败保留。</p>
<p>{decision} 导航参数、SAM3提示、地图、45秒精调、120秒整例、速度、评分、固定起点条件及无倒车保持；v17单次74.4秒无认证进展失败，后两次未启动；本修订只把规划终点放在原25毫米到达窗口内部12.5毫米处，并验证完整路线及停车租约，原目标/控制到达判据/评分不变。保留v17修正的目标中心的观测法向坐标：每份实际盆体点只按其原测量法向计算切向中心，点和法向共同随SLAM修正；同一629号来源的累计2.87厘米改为按原观测的1.17厘米，原2.5厘米变化门不改。保留外侧8厘米先对中转正，并允许已启动对中段在近期真实外沿匹配及原参考仍合格时完成，避免SAM短时漏检反向打断。中间点和最终到达仍要求新语义确认，不续期身份/几何来源；外沿匹配在线补齐原有限语义交集、法向和中心侧检查。每条实际运动及全部提前制动仍独立认证。</p>
<div style="overflow:auto"><table style="border-spacing:12px"><thead><tr><th>预定试验</th><th>身份确认仿真秒</th><th>交接仿真秒</th><th>精调仿真秒</th><th>到位仿真秒</th><th>墙钟分钟</th><th>前缘厘米</th><th>横向厘米</th><th>偏角度</th><th>原严格</th><th>接触</th></tr></thead><tbody>{rows}</tbody></table></div>
<p>历史前两次完整准备均1393/1395并阻止启动，原失败保留；获用户明确授权后，旧v14单例第三次准备1395/1396，仅用于同步功能范围。v15独立完整准备1416/1416。本修订完整准备{gate['passed']}/{gate['total']}，当前121项相关检查通过。重复试验复用同一次相同源码的工程证据，不报为多次工程执行。未使用独立控制的历史拒绝/超时与次数失败及全部原阈值保留，实时仍未验收。</p>
<p>本轮达到了单例三次严格完成条件，耗时仍有波动：第三次阶段二外沿重测引起补位与转向交替，比第二次更慢。历史地图重建及同步推理依然占用较多墙钟时间，见表中实测；不宣称速度稳定或受控提速，按用户要求停止本基准调参。</p><p>表中到位/身份时间为仿真秒，墙钟分钟来自各原始result.json；同步推理和历史地图重建暂停物理，不构成实机速度或受控提速结论。本轮为同起点同步仿真稳定性观察，不能推广为全部场景成功率。v18沿用v15已显式接入原有限语义交集裁剪、法向和中心侧谓词；全部实际关联来源另作独立原始深度核验。未宣称完整体积全空、实机或新版全36例通过；r49、rgbd-v1、v8final及旧结果保持。</p></section>'''
(H/'findings.html').write_text(note)
with (H/'embedded_report.log').open('w') as log:
    subprocess.run([str(PY),'depth_method/scripts/report_depth_v2_staged_approach.py','--root',str(H),
        '--run','presentation_only'],cwd=R,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'),stdout=log,stderr=subprocess.STDOUT,check=True)
path=H/'Staged_Approach_Report.html';page=path.read_text()
page=page.replace('目标锁定修复与分阶段接近 · 3例同步验证','门口09 · 三次同初态稳定性复测')
page=page.replace('门口 · 3 例','门口09 · 3次重复')
page=page.replace('完整高度单图 · 两个旧失败案例复测','同一门口09 · 三次预定试验')
path.write_text(page)
receipt=read(H/'embedded_report_receipt.json');receipt.update(sha256=sha(path),bytes=path.stat().st_size,
    presentation_aliases=str(H/'report_aliases.json'),distinct_original_cases=1,
    final_label_changes_only=True,report_builder_sha256=sha(Path(__file__)))
write(H/'embedded_report_receipt.json',receipt)
print(json.dumps(dict(totals=totals,decision=series['decision'],report=str(path))))
