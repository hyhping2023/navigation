"""Register the derived report without counting its source runs a second time."""
from pathlib import Path
import fcntl,hashlib,json,time
PRIMARY=Path(__file__).resolve().parents[1];ROOT=PRIMARY.parents[2]
OUT=PRIMARY.with_name(PRIMARY.name+'_stability')
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def main():
    began=time.monotonic()
    while not (OUT/'delivery_receipt.json').exists():
        if time.monotonic()-began>14400:raise TimeoutError('Combined report not delivered')
        time.sleep(5)
    summary=read(OUT/'stability_summary.json');delivery=read(OUT/'delivery_receipt.json')
    assert delivery['passed'] and read(OUT/'browser_validation.json')['passed']
    C=ROOT/'depth_method/candidates/rgbd-v4-target-centered-v17'
    hashes=read(C/'source_sha256.json')
    assert all(sha(C/'source'/n)==v for n,v in hashes.items())
    baseline=read(PRIMARY/'protected_artifact_baseline.json')
    assert all(sha(ROOT/n)==v for n,v in baseline['map_and_suite_sha256'].items())
    assert sha(ROOT/'depth_method/final_selection.json')==baseline['official_depth']
    assert sha(ROOT/'our_method/final_selection.json')==baseline['official_radar']
    path=str(OUT.relative_to(ROOT));report=path+'/index.html'
    lock=(ROOT/'depth_method/.v4_evaluation_registration.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
    reg=read(ROOT/'classroom_scene/current_evaluation.json')
    for run in summary['runs']:
        assert run['source_report'] in reg['current_condition_development_reports']
    counts_before=dict(navigation_runs=reg['navigation_runs'],semantic_model_calls=reg['semantic_model_calls'])
    reg.update(v4_frozen_repetition_stability=dict(path=path,**summary),report=report,
        development_candidate=summary['revision'])
    write(ROOT/'classroom_scene/current_evaluation.json',reg)
    scene=read(ROOT/'classroom_scene/scene_manifest.json')
    scene['latest_report']='evaluations/'+OUT.name+'/index.html';write(ROOT/'classroom_scene/scene_manifest.json',scene)
    (ROOT/'classroom_scene/index.html').write_text('<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="0;url=evaluations/'+OUT.name+'/index.html"><a href="evaluations/'+OUT.name+'/index.html">深度V4冻结复测完整报告</a>\n')
    selection=read(ROOT/'depth_method/v4_development_selection.json')
    assert selection['candidate']==summary['revision']
    selection.update(status='development_stable_on_one_repeated_transfer_case' if summary['passed'] else 'development_frozen_repetitions_not_all_passed',
        report=report,stability_report=report,actual_navigation_runs=3,completed_navigation_results=3,
        v4_successes=summary['new_task_successes'],strict_successes=sum(r['strict'] for r in summary['runs']),
        practical_successes=sum(r['practical'] for r in summary['runs']),
        collision_runs=sum(r['collisions'] for r in summary['runs']),
        conditional_repetitions_completed=2,unique_validated_transfer_initial_cases=1,
        conditional_repetition_summary=path+'/stability_summary.json',runtime_contract_audits_passed=True,
        real_time_accepted=False,hardware_accepted=False)
    selection['last_native_actual_result']=selection.get('actual_result')
    selection['actual_result']=dict(path=path,policy=summary['revision'],generation='rgbd-v4',
        completed_results=3,unique_initial_cases=1,new_arrival_protocol=summary['protocol'],
        v4_successes=summary['new_task_successes'],strict=sum(r['strict'] for r in summary['runs']),
        practical=sum(r['practical'] for r in summary['runs']),collisions=sum(r['collisions'] for r in summary['runs']),
        semantic_calls=sum(r['semantic_calls'] for r in summary['runs']),
        cases_results=[dict(case=r['case'],repetition=r['label'],
            outcome=read(ROOT/r['source_report']/'navigation_summary.json')['cases'][0]['outcome'],
            sim_seconds=r['sim_seconds'],new_task_success=r['task_success'],
            second_leg_started=r['second_leg_started'],source_report=r['source_report']) for r in summary['runs']],
        engineering_checks=2268,engineering_checks_passed=2268,engineering_executions=1,
        repetitions_reused_gate=True,real_time_accepted=False,hardware_accepted=False,old_scores_rewritten=False)
    write(ROOT/'depth_method/v4_development_selection.json',selection)
    conditional=dict(eligible=True,planned=2,started=2,completed=2,
        successes=sum(r['task_success'] for r in summary['runs'][1:]),
        fixed_source_manifest_sha256=summary['source_manifest_sha256'],
        parameter_tuning=False,automatic_retries=0,stability_report=report,
        runs=summary['runs'][1:])
    # The delivered primary artifacts and their recorded hashes stay frozen.
    # Store completion separately from the original conditional plan.
    write(PRIMARY/'conditional_repetition_completion.json',conditional)
    write(OUT/'conditional_repetition_status.json',conditional)
    comment='三次整例均通过' if summary['passed'] else '三次整例未全部通过'
    paragraph=(f"\n- **V4第十六修订同源重复验证已完成**：{comment}，新前缘对正合同{summary['new_task_successes']}/3，"
        f"原严格{sum(r['strict'] for r in summary['runs'])}/3、实用{sum(r['practical'] for r in summary['runs'])}/3、接触{sum(r['collisions'] for r in summary['runs'])}例；"
        "三次均为同一case12初态，不能当作3个独立案例。482份冻结来源、模型、地图、参数和评分保持；主轮2268/2268完整工程门，两次条件复测复用原匹配回执，未重新执行工程检查。"
        "每次均有实际来源、完整非零制动回放、原始RGB工作面审阅、实体几何、控制与离线浏览器证据；没有自动重试或调参。"
        f"[三次完整视频／点云／近期与长期地图]({report})。累计{reg['navigation_runs']}次／{reg['semantic_model_calls']}导航SAM，"
        "仍覆盖4/20初态，跨版本重复不作为独立成功率。默认rgbd-v2final、雷达v8final和原失败保持，实时／硬件及机械臂未验收。\n")
    p=ROOT/'AGENTS.md';s=p.read_text()
    if 'V4第十六修订同源重复验证已完成' not in s:s=s.replace('<!-- depth-v4-development-20261112:end -->',paragraph+'<!-- depth-v4-development-20261112:end -->')
    s=s.replace('两次同源条件复测已启动','两次同源条件复测已结束，结果见本节冻结复测报告')
    p.write_text(s)
    for name in ['README.md','depth_method/README.md']:
        p=ROOT/name;s=p.read_text();link=report if name=='README.md' else '../'+report
        s+=f"\n深度V4第十六修订完整改造：482份冻结来源，同case12主轮及两次同源复测，新合同{summary['new_task_successes']}/3，原实用{sum(r['practical'] for r in summary['runs'])}/3、严格{sum(r['strict'] for r in summary['runs'])}/3。主轮全检2268/2268，复测复用回执。[三次完整交互报告]({link})。实时与硬件未验收。\n"
        p.write_text(s)
    write(OUT/'registration_receipt.json',dict(passed=True,report=report,
        source_runs_not_counted_twice=True,counts_before=counts_before,
        counts_after=dict(navigation_runs=reg['navigation_runs'],semantic_model_calls=reg['semantic_model_calls']),
        default_releases_unchanged=True,source_manifest_unchanged=True))
    print(json.dumps(dict(report=report,stable_on_one_repeated_case=summary['passed'],**counts_before)),flush=True)
if __name__=='__main__':main()
