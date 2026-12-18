"""Publish an audited semantic inspection repair without changing releases."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parents[2]
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True,type=Path)
    out=parser.parse_args().output.resolve()
    if (out/'registration_receipt.json').exists():raise ValueError('Already registered')
    plan=read(out/'experiment_plan.json');summary=read(out/'navigation_summary.json')
    startup=read(out/'startup_validation.json')['cases'][0];nav=summary['cases'][0]
    gate=read(out/plan.get('engineering_gate_path','engineering/engineering_gate.json'))
    audit=read(out/'audits/audit_summary.json');browser=read(out/'browser_validation.json')
    replay=read(out/'archived_inspection_replay.json');fix=read(out/'inspection_execution_validation.json')
    assert gate['all_checks_passed'] and audit['passed'] and browser['passed'] and replay['passed']
    assert summary['completed_results']==len(plan['cases'])==1
    selection=read(ROOT/'classroom_scene/current_evaluation.json')
    assert selection['selected_suite']==plan['evaluation_suite']=='scanned-kitchen20-v2'
    assert sha(ROOT/'classroom_scene/current_evaluation.json')==plan['current_scene_selection_sha256']
    assert selection['policy_release']=='rgbd-v2final'
    names=['AGENTS.md','depth_method/README.md','classroom_scene/current_evaluation.json',
        'classroom_scene/scene_manifest.json','classroom_scene/index.html']
    before=out/'registration_before';before.mkdir(exist_ok=False)
    for name in names:
        p=before/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,p)
    rel=str(out.relative_to(ROOT));selection['previous_development_evaluation']=selection['latest_evaluation']
    selection['navigation_runs']+=1;selection['semantic_model_calls']+=summary['semantic_calls']
    selection['development_candidate']=summary['policy']
    selection.setdefault('current_condition_development_reports',[]).append(rel)
    selection['unique_navigation_initial_cases']=1;selection['report']=rel+'/index.html'
    entry=dict(path=rel,policy=summary['policy'],evaluation_suite=plan['evaluation_suite'],
        candidate_not_default=True,cases=plan['cases'],completed_results=1,
        strict=summary['strict'],practical=summary['practical'],collisions=summary['collisions'],
        frames=nav['frames'],semantic_calls=summary['semantic_calls'],stage2_cases=summary['stage2_cases'],
        stage3_cases=summary['stage3_cases'],source_completed=nav['source_completed'],
        second_leg_started=nav['second_leg_started'],all_causal_safety_replays_passed=audit['passed'],
        engineering_tests_passed=gate['passed'],fresh_engineering_test_execution=True,
        initial_engineering_failure_preserved=plan.get('prior_full_engineering_failure'),
        algorithm_changed_from_previous_actual_run=True,start_condition_changed=False,
        speed_parameters_changed=False,original_scoring_or_collision_thresholds_changed=False,
        short_inspection_false_completion_fixed_in_actual_run=fix['short_turn_execution_verified'],
        default_release_changed=False)
    selection['latest_evaluation']=entry;selection['latest_navigation_evaluation']=entry
    write(ROOT/'classroom_scene/current_evaluation.json',selection)
    manifest=read(ROOT/'classroom_scene/scene_manifest.json')
    manifest.update(navigation_runs=selection['navigation_runs'],semantic_model_calls=selection['semantic_model_calls'],
        latest_report=rel.removeprefix('classroom_scene/')+'/index.html',status='blackboard_v2_semantic_inspection_repair_evaluated')
    write(ROOT/'classroom_scene/scene_manifest.json',manifest)
    phase3='未进入阶段三' if startup['stage3_first_s'] is None else f"{startup['stage3_first_s']:.1f}秒首次进入阶段三"
    note=(f"\n- **语义补看修复独立候选已实测**：`{summary['policy']}`，入口 `depth_method/candidates/rgbd-v2-semantic-inspection-v1/run.py`，继承速度v4，361份冻结来源，仅改深度补看控制及新增显式配置；默认发布保持。0.06弧度短转向改为≤0.015弧度到位并要求实测角度进展；原0.04弧度以上新视角可继续有界补看，无目标／新视角收益同位最多两次后回交已有探索。仅新鲜限时语义停扫暂停8秒零速计时，原24／45秒观察、45秒启动、120秒总任务及全部碰撞／定位／制动门保持。19项针对回归、原263帧重建的6个独立首动作检查通过，0.24／0.12弧度大转向通过几何但被原视觉可观测性预测拒绝，未放宽该门。前两套完整检查1558/1559、1556/1559的独立控制时序失败保留；本次匹配来源的原完整{gate['passed']}/{gate['total']}通过，测试／阈值未改、无过滤或豁免，不据此验收实时。\n"
        f"- 同黑板中心case12新执行一次：`{startup['outcome']}`，{startup['sim_seconds']:.1f}秒、{nav['frames']}帧／{summary['semantic_calls']}SAM，严格{summary['strict']}/1、实用{summary['practical']}/1、碰撞{summary['collisions']}/1、失跟{startup['total_tracking_loss_frames']}帧；阶段二非零指令{fix['stage2_nonzero_command_frames']}帧，实测短补看执行核验={fix['short_turn_execution_verified']}，{phase3}，源工作区确认={nav['source_completed']}、第二段开始={nav['second_leg_started']}。完整来源／同帧SAM／全部已执行非零提前制动回放及离线浏览器通过，[完整视频／点云／地图]({rel}/index.html)。原26.2秒失败与评分保留；v2累计{selection['navigation_runs']}次仍只有1个初态、跨两个候选，其余19例未执行。门前v1的14次／5初态／857SAM独立保留；原默认rgbd-v2final、雷达v8final及实时／硬件未验收结论保持。\n")
    p=ROOT/'AGENTS.md';text=p.read_text();marker='<!-- current-classroom-map-20261108:end -->'
    assert marker in text;p.write_text(text.replace(marker,note+marker,1))
    p=ROOT/'depth_method/README.md';text=p.read_text();paras=text.split('\n\n')
    paras[1]=(f"当前评测为真实扫描 `scanned_kitchen_v1` 地图及黑板中心启动区任务 `scanned-kitchen20-v2`。最新独立补看修复候选 `{summary['policy']}` 在同初态case12一次运行：`{startup['outcome']}`，严格{summary['strict']}/1、实用{summary['practical']}/1、碰撞{summary['collisions']}/1。源工作区确认={nav['source_completed']}、第二段开始={nav['second_leg_started']}。[完整视频／点云／地图](../{rel}/index.html)。v2累计两次仍为同一初态、跨候选，其余19例未执行；原26.2秒失败保留。原地图、目标、45／120秒预算和评分保持，默认发布仍为rgbd-v2final，实时及硬件未验收。")
    p.write_text('\n\n'.join(paras))
    (ROOT/'classroom_scene/index.html').write_text(f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="refresh" content="0;url={rel.removeprefix('classroom_scene/')}/index.html"><title>黑板中心启动区 · 补看修复评测</title><p><a href="{rel.removeprefix('classroom_scene/')}/index.html">最新补看修复导航报告</a>：{startup['outcome']}，严格{summary['strict']}/1。</p><p><a href="evaluations/kitchen20_blackboard_nav_20261109_v1/index.html">原26.2秒失败完整记录</a> · <a href="evaluations/kitchen20_blackboard_start_20261109_v1/index.html">20例起点设置预检</a>。默认发布与原评分保持。</p></html>''')
    shutil.copy2(Path(__file__),out/'registration_source.py')
    write(out/'registration_receipt.json',dict(selected_suite=selection['selected_suite'],
        updates_sha256={n:sha(ROOT/n) for n in names},report_sha256=sha(out/'index.html'),
        actual_new_navigation_runs=1,original_scores_rewritten=False,default_release_changed=False,
        historical_v1_navigation_runs_unchanged=selection['previous_condition']['navigation_runs']))
    print(json.dumps(dict(registered=rel,current_condition_runs=selection['navigation_runs'],strict=summary['strict'])))


if __name__=='__main__':main()
