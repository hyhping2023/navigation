"""Register one audited navigation execution under the blackboard v2 condition."""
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
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    out=parser.parse_args().output.resolve()
    if (out/'registration_receipt.json').exists():raise ValueError('Execution already registered')
    summary=read(out/'navigation_summary.json');startup=read(out/'startup_validation.json')
    audit=read(out/'audits/audit_summary.json');browser=read(out/'browser_validation.json')
    plan=read(out/'experiment_plan.json');gate=read(out/'engineering/engineering_gate.json')
    comparison=read(out/'speed_comparison.json');registration=read(ROOT/'classroom_scene/current_evaluation.json')
    assert summary['completed_results']==len(plan['cases'])==1
    assert gate['all_checks_passed'] and audit['passed'] and browser['passed']
    assert registration['selected_suite']==plan['evaluation_suite']=='scanned-kitchen20-v2'
    assert sha(ROOT/'classroom_scene/current_evaluation.json')==plan['current_scene_selection_sha256']
    assert registration['policy_release']=='rgbd-v2final'
    item=startup['cases'][0];nav=summary['cases'][0];relative=str(out.relative_to(ROOT))
    before=out/'registration_before';before.mkdir(exist_ok=False)
    names=['AGENTS.md','classroom_scene/current_evaluation.json','classroom_scene/scene_manifest.json',
        'classroom_scene/index.html','depth_method/README.md']
    for name in names:
        p=before/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,p)
    registration['previous_setup_evaluation']=registration['latest_evaluation']
    registration['navigation_runs']+=1;registration['semantic_model_calls']+=summary['semantic_calls']
    registration['unique_navigation_initial_cases']=1
    registration.setdefault('current_condition_development_reports',[]).append(relative)
    registration['report']=relative+'/index.html'
    entry=dict(path=relative,policy=summary['policy'],evaluation_suite=plan['evaluation_suite'],
        candidate_not_default=True,cases=plan['cases'],completed_results=1,
        strict=summary['strict'],practical=summary['practical'],collisions=summary['collisions'],
        frames=nav['frames'],semantic_calls=summary['semantic_calls'],
        stage2_cases=summary['stage2_cases'],stage3_cases=summary['stage3_cases'],
        source_completed=nav['source_completed'],second_leg_started=nav['second_leg_started'],
        all_causal_safety_replays_passed=audit['passed'],
        matching_engineering_tests_passed=gate['passed'],engineering_gate_reused=True,
        fresh_engineering_test_execution=False,algorithm_changed_from_previous_actual_run=False,
        start_condition_changed=True,original_scoring_and_thresholds_changed=False,
        default_release_changed=False,max_position_error_m_evaluation_only=item['max_position_error_m_evaluation_only'])
    registration['latest_evaluation']=entry;registration['latest_navigation_evaluation']=entry
    write(ROOT/'classroom_scene/current_evaluation.json',registration)
    manifest=read(ROOT/'classroom_scene/scene_manifest.json')
    manifest.update(navigation_runs=registration['navigation_runs'],semantic_model_calls=registration['semantic_model_calls'],
        latest_report=relative.removeprefix('classroom_scene/')+'/index.html',
        status='blackboard_v2_one_actual_navigation_result_available')
    write(ROOT/'classroom_scene/scene_manifest.json',manifest)
    phase2='未进入阶段二' if item['stage2_first_s'] is None else f"{item['stage2_first_s']:.1f}秒进入阶段二"
    phase3='未进入阶段三' if item['stage3_first_s'] is None else f"{item['stage3_first_s']:.1f}秒首次进入阶段三"
    details=(f"当前黑板中心启动区v2首次实际完整流程评测：`kitchen20_12`（案板→洗手架），使用原360份冻结候选 `rgbd-v2-transit-speed-dev-v4`，仅改变起点位置；120秒总预算含源工作区准备，原评分、45秒启动及碰撞／定位门槛保持。终态 `{item['outcome']}`，{item['sim_seconds']:.1f}仿真秒，{nav['frames']}帧／{summary['semantic_calls']}次真实SAM；严格{summary['strict']}/1、实用{summary['practical']}/1、碰撞{summary['collisions']}/1、失跟{item['total_tracking_loss_frames']}帧。{phase2}，{phase3}；源工作区确认={nav['source_completed']}、第二段已开始={nav['second_leg_started']}。最大位置误差{item['max_position_error_m_evaluation_only']*100:.2f}厘米。来源／同帧SAM／全部提前制动回放及离线浏览器通过，报告[完整视频／点云／地图]({relative}/index.html)。复用并逐项核对既有1540/1540严格工程门与360份冻结来源，本轮未重新执行1540项测试，无过滤或豁免。当前v2条件仅1个初态执行1次，其余19例未执行；门前v1的14次／5初态及857SAM继续单列，不混入新版统计。默认发布rgbd-v2final、雷达v8final保持，实时／硬件仍未验收；本轮比较是同算法不同起点的开发对照，不是多例稳定性或受控墙钟提速证明。")
    if (out/'failure_diagnosis.json').exists():
        details+=' 事后因果诊断：六次裁剪目标补看选择0.06弧度，与≤0.06弧度到位判据相同，未实际转向即进入停扫；阶段二非零指令0。全局8秒零速度计时只识别另一套几何观察状态，终止时语义补看仍未结束。SAM已有线索而未锚定，地图有21037自由格；不能把本次失败简单解释为未检出或地图无绿。更大转向候选拒绝原因未独立重放，小定位误差仅来自原地环视，不能当作移动定位改善。下一步需修正短补看动作到位判据及有界观察／探索衔接，本轮算法未修改、未自动重试。'
    p=ROOT/'AGENTS.md';text=p.read_text().replace('新版轮驱环视0、SAM0、完整导航0，26～40秒节省仍为几何估算，未证明120秒内到达。',
        '该次设置预检轮驱环视0、SAM0、完整导航0，26～40秒节省为当时几何估算；后续实际导航见下条独立记录。')
    marker='<!-- current-classroom-map-20261108:end -->';assert marker in text
    p.write_text(text.replace(marker,'\n- **黑板中心启动区首次实际导航已结束**：'+details+'\n'+marker,1))
    p=ROOT/'depth_method/README.md';text=p.read_text();paras=text.split('\n\n')
    paras[1]=(f"当前教室评测使用真实扫描 `scanned_kitchen_v1` 与黑板中心前任务 `scanned-kitchen20-v2`，区域x=4.521～5.371米、y=1.15～2.05米。20个起点设置预检通过。首次实际导航为最新速度候选的case12（案板→洗手架）：`{item['outcome']}`，{item['sim_seconds']:.1f}仿真秒，严格{summary['strict']}/1、实用{summary['practical']}/1、碰撞{summary['collisions']}/1；源工作区确认={nav['source_completed']}、第二段开始={nav['second_leg_started']}。[完整视频／点云／地图](../{relative}/index.html)与[20例起点预检](../classroom_scene/evaluations/kitchen20_blackboard_start_20261109_v1/index.html)。其余19例尚未执行；原门前14次跨版本结果保留并单列。算法／速度／评分／45与120秒预算不变，默认发布仍为rgbd-v2final。")
    p.write_text('\n\n'.join(paras))
    (ROOT/'classroom_scene/index.html').write_text(f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="refresh" content="0;url={relative.removeprefix('classroom_scene/')}/index.html"><title>黑板中心启动区 · 最新实际导航</title>
<p><a href="{relative.removeprefix('classroom_scene/')}/index.html">黑板中心启动区case12完整导航报告</a>：{item['outcome']}，严格{summary['strict']}/1，碰撞{summary['collisions']}/1。</p>
<p><a href="evaluations/kitchen20_blackboard_start_20261109_v1/index.html">当前20例设置预检与真实照片</a>。其余19例未执行；默认发布与原评分保持。</p></html>''')
    shutil.copy2(Path(__file__),out/'registration_source.py')
    write(out/'registration_receipt.json',dict(selected_suite=registration['selected_suite'],
        source_sha256=sha(out/'registration_source.py'),updates_sha256={n:sha(ROOT/n) for n in names},
        report_sha256=sha(out/'index.html'),actual_new_navigation_runs=1,original_scores_rewritten=False,
        default_release_changed=False,historical_v1_navigation_runs_unchanged=registration['previous_condition']['navigation_runs']))
    print(json.dumps(dict(registered=relative,strict=summary['strict'],collisions=summary['collisions'],current_condition_navigation_runs=1)))


if __name__=='__main__':main()
