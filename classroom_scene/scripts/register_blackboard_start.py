"""Select the validated new start condition, retaining original results verbatim."""
import json
from pathlib import Path
import shutil

from optimize_kitchen_start import ROOT, MAP, TASK, OUT, REVISION, REGISTRATION_FILES, read, write, sha, validate


def main():
    if (OUT/'registration_receipt.json').exists():
        raise ValueError('This start condition is already registered')
    validate()
    suite=read(TASK/'cases20.json')
    previous=read(OUT/'registration_before/classroom_scene/current_evaluation.json')
    if read(ROOT/'classroom_scene/current_evaluation.json')!=previous:
        raise ValueError('Concurrent registration update; reconcile before publishing')
    selection=dict(previous)
    selection.update(selected_suite=REVISION,registered_date='2026-11-09',
        user_authorized_new_start_default=True,cases=str((TASK/'cases20.json').relative_to(ROOT)),
        geometry_preflight=str((TASK/'geometry_preflight.json').relative_to(ROOT)),
        setup_preflight=str((OUT/'setup_check/native_preflight.json').relative_to(ROOT)),
        report=str((OUT/'index.html').relative_to(ROOT)),setup_report=str((OUT/'index.html').relative_to(ROOT)),
        groups=suite['groups'],navigation_runs=0,semantic_model_calls=0,unique_navigation_initial_cases=0,
        navigation_runs_scope='selected_scanned_kitchen20_v2_blackboard_start_condition_only',
        start_region_room_xy_m=suite['start_region_room_xy_m'],
        start_condition_change_only=True,scene_geometry_changed=False,
        navigation_accepted=False,real_time_accepted=False,hardware_accepted=False,
        previous_condition=dict(suite=previous['selected_suite'],cases=previous['cases'],
            selection_snapshot=str((OUT/'registration_before/classroom_scene/current_evaluation.json').relative_to(ROOT)),
            navigation_runs=previous['navigation_runs'],semantic_model_calls=previous['semantic_model_calls'],
            unique_initial_cases=previous['unique_navigation_initial_cases'],latest_report=previous['report']),
        latest_evaluation=dict(path=str(OUT.relative_to(ROOT)),evaluation_suite=REVISION,
            kind='setup_preflight_not_navigation',native_setup_cases=20,completed_results=0,
            navigation_runs=0,semantic_model_calls=0,wheel_driven_scan_runs=0,
            engineering_gate_replaced=False),latest_navigation_evaluation=None)
    selection['historical_baseline_evaluation']=selection.pop('baseline_evaluation')
    selection['historical_previous_development_evaluation']=selection.pop('previous_development_evaluation')
    selection['development_reports_scope']='Historical door-start v1 condition; not results of selected v2 starts'
    hashes=dict(previous['map_and_suite_sha256'])
    for p in [TASK/'cases20.json',TASK/'geometry_preflight.json',OUT/'setup_check/native_preflight.json',
              OUT/'condition_validation.json',ROOT/'depth_method/scripts/current_scene_evaluation.py']:
        hashes[str(p.relative_to(ROOT))]=sha(p)
    selection['map_and_suite_sha256']=hashes
    write(ROOT/'classroom_scene/current_evaluation.json',selection)
    manifest=read(ROOT/'classroom_scene/scene_manifest.json')
    manifest.update(task_revision=REVISION,layout_config=str((TASK/'cases20.json').relative_to(ROOT/'classroom_scene')),
        geometry_preflight=str((TASK/'geometry_preflight.json').relative_to(ROOT/'classroom_scene')),
        navigation_runs=0,semantic_model_calls=0,status='blackboard_center_start20_native_setup_passed_navigation_not_run',
        latest_report=str((OUT/'index.html').relative_to(ROOT/'classroom_scene')),
        previous_condition_navigation_runs=previous['navigation_runs'])
    write(ROOT/'classroom_scene/scene_manifest.json',manifest)
    p=ROOT/'AGENTS.md';text=p.read_text()
    old=next(line for line in text.splitlines() if line.startswith('- 当前任务清单：'))
    new=(f"- 当前任务清单：[cases20.json]({(TASK/'cases20.json').relative_to(ROOT)})，修订 `{REVISION}`，case编号仍为 `kitchen20_01`～`kitchen20_20`，须连同suite修订区分旧同名case。前8例为黑板中心前随机起步，后12例仍为6种有向工作区转移各2次。固定种子2026110801，原20个样本统一沿教室局部X平移−3.379000169米；新版区域x=4.520999831～5.370999831米、y=1.15～2.05米，原纵向位置、随机朝向、目标和顺序逐例保持，不重新抽样、不自动重试。原门前任务 `scanned-kitchen20-v1` 和原地图目录的cases20.json原样保留为历史条件，不得把其14次跨版本执行计入新版成绩。")
    assert old in text;text=text.replace(old,new,1)
    text=text.replace('**首次导航前的设置预检记录**','**原门前v1条件首次导航前的设置预检记录**',1)
    text=text.replace('- 原生预检凭证：','- 原门前v1条件预检凭证：',1)
    text=text.replace('完整20例已准备于 `classroom_scene/evaluations/kitchen20_v1/prepared_suite/`，',
        f"新版完整20例准备于 `{OUT.relative_to(ROOT)}/prepared_suite/`，旧 `kitchen20_v1/prepared_suite/` 仅对应门前旧条件；")
    text=text.replace('[当前交互HTML](classroom_scene/evaluations/kitchen20_v1/index.html)',
        f'[当前交互HTML]({(OUT/"index.html").relative_to(ROOT)})',1)
    text=text.replace('## 当前教室评测地图与20例任务（2026-11-08，最新状态）',
        '## 当前教室评测地图与20例任务（2026-11-09，黑板中心启动区v2）',1)
    note=(f"\n- **2026-11-09启动区优化已接入**：地图及17灯EV+6保持，当前任务为 `{REVISION}`。新版整区域外扩0.51米、离地20毫米～1.15米、93528片扫描三角形及原连续地面支撑检查通过；20/20起点各181朝向原生PhysX净空、原0.50米起点证书空间与停稳RGB-D采样通过，报告[{OUT.name}]({(OUT/'index.html').relative_to(ROOT)})。原始RGB-D和20张照片在同目录setup_check；角点数量仅为观测诊断，不等于SLAM跟踪通过。原45／120秒预算、原评分、348份发布策略、360份开发候选来源与参数保持；入口按登记cases路径及suite修订读取，并核对新版几何／原生凭证，避免误读地图目录的旧case。新版轮驱环视0、SAM0、完整导航0，26～40秒节省仍为几何估算，未证明120秒内到达。原门前14次／5个初态的跨版本结果及857SAM原样归档，均不转移到新版统计；实时和硬件仍未验收。\n")
    marker='<!-- current-classroom-map-20261108:end -->'
    assert marker in text;p.write_text(text.replace(marker,note+marker,1))
    p=ROOT/'depth_method/README.md';text=p.read_text()
    paragraphs=text.split('\n\n')
    paragraphs[1]=(f"当前教室评测使用真实扫描 `scanned_kitchen_v1` 地图及黑板中心前启动区任务 `{REVISION}`：[20例起点与真实RGB-D预检报告](../{(OUT/'index.html').relative_to(ROOT)})。新版区域x=4.521～5.371米、y=1.15～2.05米；原20个起点统一向工作区平移3.379米，随机朝向、8个冷启动目标、12个连续转移任务、原45／120秒预算及评分保持。20/20起点181朝向物理预检通过，轮驱环视0、SAM0、完整导航0。原门前任务与14次跨版本执行保留，不计入本条件。绝对子图层包装入口和348份冻结策略不变；登记见[current_evaluation.json](../classroom_scene/current_evaluation.json)，历史原36例仍须显式 `--suite historical36`。")
    text='\n\n'.join(paragraphs).replace('--output depth_method/run/kitchen20_v1','--output depth_method/run/kitchen20_blackboard_v2')
    p.write_text(text)
    (ROOT/'classroom_scene/index.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="refresh" content="0;url=evaluations/kitchen20_blackboard_start_20261109_v1/index.html">
<title>黑板中心启动区 · 当前20例任务</title>
<p><a href="evaluations/kitchen20_blackboard_start_20261109_v1/index.html">当前黑板中心启动区：20例任务、真实照片与物理预检</a>；设置预检20/20，完整导航尚未执行。</p>
<p><a href="evaluations/kitchen20_transit_speed_20261109_v5/index.html">原门前条件最新开发导航报告</a>：120秒超时、严格0/1，保留原定位精度退化结论。</p>
<p><a href="evaluations/kitchen20_v1/index.html">原门前20例任务与起点预检</a>。地图及默认算法rgbd-v2final保持，实时与硬件尚未验收。</p></html>''')
    shutil.copy2(Path(__file__),OUT/'source'/Path(__file__).name)
    shutil.copy2(ROOT/'depth_method/scripts/current_scene_evaluation.py',OUT/'source/current_scene_evaluation.py')
    shutil.copy2(ROOT/'classroom_scene/scripts/build_kitchen20_report.py',OUT/'source/build_kitchen20_report.py')
    write(OUT/'registration_receipt.json',dict(selected_suite=REVISION,selected_scene=selection['selected_scene'],
        updated_sha256={name:sha(ROOT/name) for name in REGISTRATION_FILES},
        report_sha256=sha(OUT/'index.html'),previous_registration_preserved='registration_before',
        original_scores_rewritten=False,default_policy_changed=False,new_navigation_runs=0))
    print(json.dumps(dict(registered=REVISION,current_navigation_runs=0,previous_navigation_runs=previous['navigation_runs'])))


if __name__=='__main__': main()
