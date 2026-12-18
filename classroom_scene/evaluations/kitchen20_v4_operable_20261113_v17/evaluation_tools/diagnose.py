"""Describe observed branches and terminal causes without changing scores."""
from collections import Counter
from pathlib import Path
import html,json
OUT=Path(__file__).resolve().parents[1]
read=lambda p:json.loads(p.read_text())
def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
plan=read(OUT/'experiment_plan.json');scores=read(OUT/'v4_task_scores.json')
validation=read(OUT/'v4_execution_validation.json');items=[]
for name in plan['cases']:
    folder=OUT/'runs'/name/'native'/name
    rows=[json.loads(l) for l in (folder/'decisions.jsonl').open()]
    if not rows:continue
    tail=rows[-1]
    item=dict(case=name,final_status=tail['status'],time_s=tail['observation_time_s'],
        stage=tail['stage'],leg=tail['leg'],last_command=tail['command_vw'],
        statuses=dict(Counter(r['status'] for r in rows)),
        fusion_reasons=dict(Counter(r['v4']['sensor_fusion'].get('reason','none') for r in rows)),
        raw_inertial_fusion_frames=sum(bool(r['v4']['sensor_fusion'].get('fused')) and r['v4']['sensor_fusion'].get('observation_time_s')==r['observation_time_s'] for r in rows),
        reverse_command_frames=sum(r['command_vw'][0]<0 for r in rows),
        last_target_region=tail['v4']['task_region'],last_front_edge=tail['v4']['workarea_edge'],
        last_range=tail['v4']['range'],last_recovery=tail['v4']['recovery'],
        last_transit_clearance=tail['v4']['transit_clearance'],
        last_map_layers=tail['v4']['map_layers'],
        recent_rejections=tail['v4']['rejection_events'],
        old_scores_rewritten=False,GT_policy_input=False)
    items.append(item)
write(OUT/'transfer_failure_diagnosis.json',dict(scope='observed_branch_diagnosis',cases=items))
transfer=next(c for c in scores['cases'] if c['case']=='kitchen20_12')
eligible=bool(transfer['success'] and validation['passed'])
write(OUT/'conditional_repetition_status.json',dict(eligible=eligible,
    required_after_first_pass=2,started=0,completed=0,
    reason='await_frozen_source_repetitions' if eligible else 'first_continuous_task_not_passed',
    automatic_parameter_tuning=False))
fragment='<section class="card"><h2>实际分支与末端诊断</h2><p>以下仅汇总本轮执行过的分支；未触发的退出、地图清除或融合补救不算原生验收。完整工程通过与任务成功分别统计。</p>'
for item in items:
    brief={k:item[k] for k in ['final_status','time_s','stage','leg','raw_inertial_fusion_frames','reverse_command_frames','last_range','last_front_edge','last_recovery','last_map_layers']}
    fragment+='<details><summary>'+html.escape(item['case'])+'：'+html.escape(item['final_status'])+'</summary><pre>'+html.escape(json.dumps(brief,ensure_ascii=False,indent=2))+'</pre></details>'
fragment+='<p><a href="transfer_failure_diagnosis.json">逐项状态及阻挡诊断</a> · <a href="conditional_repetition_status.json">冻结重复条件</a></p></section>'
(OUT/'review_summary_fragment.html').write_text(fragment)
print(json.dumps(dict(cases=len(items),conditional_repeat_eligible=eligible)))
