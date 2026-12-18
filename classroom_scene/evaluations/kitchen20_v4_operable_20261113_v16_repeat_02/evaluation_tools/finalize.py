"""Register completed evidence; task success is independent of report delivery."""
from pathlib import Path
import fcntl,hashlib,json,os,shutil,time
OUT=Path(__file__).resolve().parents[1];ROOT=OUT.parents[2]
while not (OUT/'REGISTRATION_READY').exists():time.sleep(5)
C=ROOT/'depth_method/candidates/rgbd-v4-target-centered-v16'
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
plan=read(OUT/'experiment_plan.json');summary=read(OUT/'navigation_summary.json')
scores=read(OUT/'v4_task_scores.json');gate=read(OUT/'engineering/engineering_gate.json')
validation=read(OUT/'v4_execution_validation.json');audit=read(OUT/'audits/audit_summary.json')
browser=read(OUT/'browser_validation.json');base=read(OUT/'protected_artifact_baseline.json')
hashes=read(C/'source_sha256.json')
checks=dict(source_manifest=all(sha(C/'source'/n)==h for n,h in hashes.items()),
    protected_map=all(sha(ROOT/n)==h for n,h in base['map_and_suite_sha256'].items()),
    official_depth=sha(ROOT/'depth_method/final_selection.json')==base['official_depth'],
    official_radar=sha(ROOT/'our_method/final_selection.json')==base['official_radar'],
    actual_source_and_braking_audits=audit['passed'],runtime_contract=validation['passed'],browser=browser['passed'],
    matching_complete_engineering=bool(gate['synchronous_checks_passed'] and gate['all_tests_executed'] and not gate['blocking_failures'] and gate['source_sha256']==hashes),
    new_protocol_separate=scores['scoring_protocol']=='workarea_front_aligned_v1',
    all_scheduled_cases_finished=read(OUT/'execution_status.json')['status']=='finished')
assert all(checks.values()),checks
lock=(ROOT/'depth_method/.v4_evaluation_registration.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
rel=str(OUT.relative_to(ROOT));reg=read(ROOT/'classroom_scene/current_evaluation.json')
new=rel not in reg['current_condition_development_reports']
if new:
    reg['current_condition_development_reports'].append(rel)
    reg['previous_development_evaluation']=reg['latest_evaluation']
    reg['navigation_runs']+=summary['completed_results'];reg['semantic_model_calls']+=summary['semantic_calls']
unique=set()
for path in reg['current_condition_development_reports']:
    p=ROOT/path/'navigation_summary.json'
    if p.exists():unique.update(r['case'] for r in read(p)['cases'] if r.get('complete_result'))
event=dict(path=rel,policy=plan['revision'],generation='rgbd-v4',cases=plan['cases'],
    completed_results=summary['completed_results'],new_arrival_protocol=scores['scoring_protocol'],
    v4_successes=scores['successes'],strict=summary['strict'],practical=summary['practical'],
    collisions=summary['collisions'],semantic_calls=summary['semantic_calls'],
    cases_results=[dict(case=c['case'],outcome=c['outcome'],sim_seconds=c['sim_seconds'],
        strict=c['strict'],practical=c['practical'],second_leg_started=c['second_leg_started']) for c in summary['cases']],
    engineering_checks=gate['total'],engineering_checks_passed=gate['passed'],engineering_reexecuted=False,frozen_repetition=True,repetition_index=plan['repetition_index'],
    real_time_accepted=False,hardware_accepted=False,old_scores_rewritten=False)
reg.update(latest_evaluation=event,latest_navigation_evaluation=event,v4_operable_evaluation=event,
    report=rel+'/index.html',development_candidate=plan['revision'],unique_navigation_initial_cases=len(unique))
reg['v4_incomplete_wiring_attempts']=dict(paths=['classroom_scene/evaluations/kitchen20_v4_operable_20261112_v4','classroom_scene/evaluations/kitchen20_v4_operable_20261112_v5'],started=4,complete_navigation_results=0,nonzero_commands=0,not_added_to_navigation_run_count=True)
write(ROOT/'classroom_scene/current_evaluation.json',reg)
scene=read(ROOT/'classroom_scene/scene_manifest.json');scene.update(latest_report='evaluations/'+OUT.name+'/index.html',
    navigation_runs=reg['navigation_runs'],semantic_model_calls=reg['semantic_model_calls']);write(ROOT/'classroom_scene/scene_manifest.json',scene)
(ROOT/'classroom_scene/index.html').write_text('<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="0;url=evaluations/'+OUT.name+'/index.html"><a href="evaluations/'+OUT.name+'/index.html">深度V4实际导航报告</a>\n')
selection=read(ROOT/'depth_method/v4_development_selection.json')
if selection.get('candidate')==plan['revision']:
    selection.update(
        status='development_native_tasks_passed' if scores['successes']==summary['completed_results']==len(plan['cases']) else 'development_native_tasks_not_all_passed',
        report=rel+'/index.html',engineering_checks_total=gate['total'],engineering_checks_passed=gate['passed'],
        all_engineering_checks_passed=gate['all_checks_passed'],actual_navigation_runs=summary['completed_results'],
        completed_navigation_results=summary['completed_results'],
        v4_successes=scores['successes'],strict_successes=summary['strict'],practical_successes=summary['practical'],
        actual_result=event,runtime_contract_audits_passed=True,collision_runs=summary['collisions'])
    write(ROOT/'depth_method/v4_development_selection.json',selection)
if new:
    paragraph=(f"\n- **V4第十六修订冻结来源条件复测已完成**：复用原完整工程{gate['passed']}/{gate['total']}（本轮未重执行），同步适用{gate['applicable_passed']}/{gate['applicable_total']}，"
        f"{plan['source_files']}份冻结来源、本修订{plan['new_tests']}项新增回归，继承第九修订8项、第八修订12项、第七修订9项、第六修订4项、第五修订11项、第四修订46项与此前61项V4行为回归。原初态案板→洗手台12一次，完整结果{summary['completed_results']}/{len(plan['cases'])}；"
        f"新前缘对正接近合同{scores['successes']}/{len(plan['cases'])}，原严格{summary['strict']}/{len(plan['cases'])}、原实用{summary['practical']}/{len(plan['cases'])}，接触{summary['collisions']}例，实际SAM{summary['semantic_calls']}次。"
        f"来源、全部非零原生制动回放、实际分支及离线浏览器通过。独立新评分与原评分分列，不能当作同标准成功率提升。"
        f"[完整视频／SAM／点云／地图]({rel}/index.html)。当前黑板v2累计{reg['navigation_runs']}次／{reg['semantic_model_calls']}导航SAM，覆盖{len(unique)}/20初态；"
        "开发重复与跨版本次数不作为独立case成功率。默认发布与原地图保持，实时／硬件未验收。\n")
    p=ROOT/'AGENTS.md';p.write_text(p.read_text().replace('<!-- depth-v4-development-20261112:end -->',paragraph+'<!-- depth-v4-development-20261112:end -->'))
    for name in ['README.md','depth_method/README.md']:
        p=ROOT/name;link=rel+'/index.html' if name=='README.md' else '../'+rel+'/index.html'
        p.write_text(p.read_text()+f'\n深度V4进场联合朝向第十六修订：完整工程{gate["passed"]}/{gate["total"]}，新前缘对正接近合同{scores["successes"]}/{len(plan['cases'])}，原严格{summary["strict"]}/{len(plan['cases'])}、实用{summary["practical"]}/{len(plan['cases'])}。[完整报告]({link})。\n')
artifacts=['index.html','navigation_summary.json','v4_task_scores.json','v4_execution_validation.json','startup_validation.json',
    'engineering/engineering_gate.json','audits/audit_summary.json','browser_validation.json',
    'transfer_failure_diagnosis.json','conditional_repetition_status.json','visible_target_reviews.json',
    'embedded_report_receipt.json','review_summary_fragment.html','actual_branch_coverage.json']
receipt=dict(passed=True,scope='artifact_delivery_not_navigation_success',native_runs=summary['completed_results'],
    v4_task_successes=scores['successes'],old_strict_successes=summary['strict'],old_practical_successes=summary['practical'],
    report=rel+'/index.html',checks=checks,artifacts_sha256={n:sha(OUT/n) for n in artifacts},
    source_manifest_sha256=sha(C/'source_sha256.json'),protected_assets_unchanged=True,
    real_time_accepted=False,hardware_accepted=False)
write(OUT/'delivery_receipt.json',receipt)
print(json.dumps(receipt,ensure_ascii=False),flush=True)
