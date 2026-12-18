"""Reconcile current documentation with completed, validated full36 evidence."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PRE = ROOT / 'depth_method/outputs/femto_full36_20261029_preflight_v1'
REPORT = ROOT / 'depth_method/outputs/femto_full36_review_20261029_v1'


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def main():
    summary = json.loads((REPORT / 'summary.json').read_text())
    receipt = json.loads((PRE / 'completion_receipt.json').read_text())
    assert receipt['complete'] and summary['completed'] == 36
    score = f"严格{summary['strict']}/36、实用{summary['practical']}/36、碰撞{summary['collisions']}"
    brief = f"原36任务已按冻结策略各执行一次，{score}；结果不继承近场追加案例成绩。"
    safety = (f"安全重放{receipt['safety_replay_passed_cases']}/36例通过，覆盖{receipt['audited_nonzero_commands']}条非零指令，"
              f"其中{receipt['rejected_replay_commands']}条未通过；拒绝记录保留，不能称为全量安全认证通过。")
    report_rel = 'depth_method/outputs/femto_full36_review_20261029_v1/Femto_36_Case_Report.html'

    path = ROOT / 'README.md'
    lines = path.read_text().splitlines()
    for i, line in enumerate(lines):
        if line.startswith('深度分支正在执行用户要求的'):
            lines[i] = f"深度分支已完成[原36任务近距摆正全量实验]({report_rel})：{score}。{safety}沿用原起点与目标顺序，报告内嵌全部36段录像及相机估计T／P。[协议与限制](depth_method/docs/FEMTO_FULL36.md)独立保存，未改雷达或深度发布版本。"
    path.write_text('\n'.join(lines) + '\n')

    path = ROOT / 'depth_method/README.md'
    lines = path.read_text().splitlines()
    for i, line in enumerate(lines):
        if line.startswith('| 原36任务全量近距摆正'):
            lines[i] = f"| 原36任务全量近距摆正 | [36段完整录像与交互目标地图](outputs/femto_full36_review_20261029_v1/Femto_36_Case_Report.html)／[协议与结果](docs/FEMTO_FULL36.md)／[登记](full36_experiment.json)：{score}；安全重放{receipt['safety_replay_passed_cases']}/36、拒绝{receipt['rejected_replay_commands']}条指令，101项工程测试；地图T／P只取相机估计 |"
    path.write_text('\n'.join(lines) + '\n')

    path = ROOT / 'depth_method/full36_experiment.json'
    registration = json.loads(path.read_text())
    registration.update(execution_status='complete; see_success_counts_not_implied_acceptance',
                        actual_executions=36, strict=summary['strict'], practical=summary['practical'],
                        collisions=summary['collisions'], weighted_strict=summary['weighted_strict'],
                        weighted_practical=summary['weighted_practical'],
                        safety_replay_passed_cases=receipt['safety_replay_passed_cases'],
                        rejected_replay_commands=receipt['rejected_replay_commands'],
                        completion_receipt='depth_method/outputs/femto_full36_20261029_preflight_v1/completion_receipt.json')
    write_json(path, registration)
    path = ROOT / 'depth_method/development_selection.json'
    selection = json.loads(path.read_text())
    old = selection.pop('latest_experiment_execution_summary', None)
    if old and 'historical_three_stage_and_close_summary' not in selection:
        selection['historical_three_stage_and_close_summary'] = old
    selection['status'] = 'full36_native_experiment_complete; navigation_not_accepted'
    selection['latest_report_status'] = 'complete; unresolved_safety_replay_in_one_case'
    selection['latest_experiment_execution_summary'] = dict(
        attempts=36, task_units=36, strict=summary['strict'], practical=summary['practical'],
        collisions=summary['collisions'], model_calls=summary['model_calls'],
        safety_replay_passed_cases=receipt['safety_replay_passed_cases'],
        rejected_replay_commands=receipt['rejected_replay_commands'],
        any_estimated_target_cases=summary['any_estimated_target_cases'],
        continuous_target_legs_executed=summary['continuous_target_legs_executed'],
        protocol='full36_close_v3', not_independent_heldout=True,
        not_combined_with_previous_repeated_development_runs=True)
    write_json(path, selection)

    group_names = dict(door_cold_start='门口', station_transfer_continuous_session='连续切换',
                       desk_random_cold_start='课桌', workarea_random_cold_start='L区')
    result_lines = ['## 本轮全量结果', '', brief, '',
                    '| 组别 | 执行 | 严格 | 实用 | 曾有几何目标估计 | 进入阶段三 |',
                    '|---|---:|---:|---:|---:|---:|']
    for group, data in summary['groups'].items():
        result_lines.append(f"| {group_names[group]} | {data['cases']} | {data['strict']} | {data['practical']} | {data['observed']} | {data['stage3']} |")
    result_lines.extend(['',
        f"按既定权重加权：严格{summary['weighted_strict']:.1%}、实用{summary['weighted_practical']:.1%}。真实当前帧SAM共{summary['model_calls']}次；{summary['any_estimated_target_cases']}/36例曾形成相机几何目标估计。连续任务实际执行后续目标段{summary['continuous_target_legs_executed']}/12；源点失败仍计入完整任务分母。", '',
        '终止原因：' + '；'.join(f'{name}：{count}' for name, count in receipt['outcome_counts'].items()) + '。', '',
        f"全部36段录像已嵌入离线HTML，2D平移／缩放、3D旋转／高度过滤、逐视频播放及移动端浏览检查通过。{safety}零指令案例复核通过不代表可以运动。101项工程测试通过，126份雷达、20份受保护历史、18份发布深度源码及原156份冻结实验源码保持；7份场景层核验一致。", '',
        '证据：[完成回执](../outputs/femto_full36_20261029_preflight_v1/completion_receipt.json)、[全量校验](../outputs/femto_full36_20261029_preflight_v1/validation_final.json)、[浏览器检查](../outputs/femto_full36_review_20261029_v1/browser_validation.json)、[逐例数据](../outputs/femto_full36_review_20261029_v1/summary.json)。新增报告／审计源码另行归档，首次部分审计失败回执与旧运行保持。', '',
        '本轮完成的是36任务的原生仿真执行与报告；未通过的任务仍是失败。固定相机的目标联合几何确认、车体通行证明、远处起点接近和完整功能点切换需继续研究，不能由少量近场成功外推。'])
    path = ROOT / 'depth_method/docs/FEMTO_FULL36.md'
    text = path.read_text()
    marker = '\n## 本轮全量结果\n'
    if marker in text:
        text = text.split(marker)[0]
    path.write_text(text.rstrip() + '\n\n' + '\n'.join(result_lines) + '\n')

    path = ROOT / 'AGENTS.md'
    text = path.read_text().replace('### 原36任务全量近距摆正实验（执行中，2026-10-29）',
                                   '### 原36任务全量近距摆正实验（已执行，2026-10-29）')
    text = text.replace('GPU7真实SAM推理，不把运行中任务当成全量成绩。',
                        'GPU7真实SAM推理；原36任务均已执行，逐例结果保留。')
    bullet = (f"- 本轮完整结果：**{score}**，加权严格{summary['weighted_strict']:.1%}／实用{summary['weighted_practical']:.1%}；"
              f"SAM{summary['model_calls']}次、{summary['any_estimated_target_cases']}/36例曾有几何目标估计。"
              f"连续任务实际执行后续目标段{summary['continuous_target_legs_executed']}/12，源点失败仍计入分母。"
              f"[单文件报告]({report_rel})包含36段完整视频与相机估计T／P，"
              f"[完成回执](depth_method/outputs/femto_full36_20261029_preflight_v1/completion_receipt.json)保存全量计数。"
              f"{safety}浏览器36视频与地图检查通过；"
              '101项工程测试、126份雷达／20份保护历史／18份发布深度源码保持，原156份冻结实验源码和7份场景层一致。'
              '这是同一冻结协议下的开发全量，不是独立留出集；不与旧45次反复开发或近场2/4成绩合并，不代表实机或实时验收。')
    end = '\n## WAM-Nav 详细报告'
    assert end in text
    head, tail = text.split(end, 1)
    head = '\n'.join(line for line in head.splitlines() if not line.startswith('- 本轮完整结果：'))
    path.write_text(head.rstrip() + '\n' + bullet + '\n' + end + tail)
    write_json(PRE / 'documentation_completion_receipt.json', dict(
        completed=True, updated=['README.md', 'depth_method/README.md', 'AGENTS.md',
                                 'depth_method/docs/FEMTO_FULL36.md', 'depth_method/full36_experiment.json',
                                 'depth_method/development_selection.json'],
        released_selections_modified=False, historical_scores_modified=False))
    print(brief)


if __name__ == '__main__':
    main()
