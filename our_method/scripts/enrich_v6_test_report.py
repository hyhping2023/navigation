"""Add a compact, posthoc test summary to the embedded V6 video report."""

import argparse
from collections import Counter
import html
import json
from pathlib import Path

from rgbnav.evaluation import read_json, summarize, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', type=Path, required=True)
    args = parser.parse_args()
    root = args.evaluation.resolve()
    manifest, summary = read_json(root/'manifest.json'), summarize(root)
    if summary['status'] != 'completed':
        raise ValueError('Only enrich a completed frozen evaluation')
    acceptance = read_json(root/'acceptance.json')
    audit = read_json(root/'curved_path_audit.json')
    records = []
    by_id = {r['id']: r for r in summary['results']}
    for number, case in enumerate(manifest['cases'], 1):
        result = by_id[case['id']]
        folder = root/'policy_outputs'/f"episode_{number:03d}_{result['target_category']}"
        rows = [json.loads(s) for s in (folder/'predictions.jsonl').read_text().splitlines()]
        reasons = Counter(r['reason'] for r in rows)
        records.append({**{key: result[key] for key in (
            'id', 'target_category', 'outcome', 'duration_sim_s', 'wall_seconds',
            'position_error_m', 'heading_error_rad', 'path_length_m')},
            'final_policy_reason': rows[-1]['reason'], 'reason_counts': dict(reasons),
            'tracked_frames': sum(r['tracked'] for r in rows), 'online_frames': len(rows),
            'collision': bool(result['obstacle_contacts'] or result['obstacle_overlap_paths']),
            'obstacle_contacts': result['obstacle_contacts'],
            'obstacle_overlap_paths': result['obstacle_overlap_paths'],
            'last_online_command_vw': rows[-1]['command_vw'],
            'translation_under_5cm': result['path_length_m'] < .05,
            'map_updates': max(r['mapping_state'].get('map_revision',0) for r in rows),
            'semantic_updates': max(r['mapping_state'].get('semantic_updates',0) for r in rows)})
    successes = sum(r['outcome'] == 'success' for r in records)
    collisions = sum(r['collision'] for r in records)
    minimal_translation = sum(r['translation_under_5cm'] for r in records)
    review = dict(completed=len(records), selected=len(manifest['cases']),
        source_test_cases=manifest['source_split_cases'], split=manifest['split'],
        full_test_result=not manifest['subset'], successes=successes, collisions=collisions,
        translation_under_5cm_cases=minimal_translation, records=records,
        contract_passed=acceptance['contract_passed'], geometric_audit_passed=audit['passed'],
        render=manifest['rendering'], automatic_retries=manifest['protocol']['automatic_retries'],
        interpretation='Recorded motion and exit reasons describe failures; they do not identify a unique perception or planning cause.',
        ground_truth_used_only_for_evaluation_and_posthoc_visualization=True)
    write_json(root/'test_review.json', review)
    table = []
    for r in records:
        table.append('<tr>' + ''.join(f'<td style="padding:6px;border-bottom:1px solid #dce3eb">{v}</td>' for v in (
            html.escape(r['id']), html.escape(r['target_category']), html.escape(r['outcome']),
            f"{r['duration_sim_s']:.1f}", f"{r['path_length_m']:.3f}",
            f"{r['position_error_m']:.3f}", f"{r['heading_error_rad']:.3f}",
            html.escape(r['final_policy_reason']))) + '</tr>')
    headers = ''.join(f'<th style="text-align:left;padding:6px">{title}</th>' for title in (
        'Case', '目标', '结果', '仿真秒', '行驶m', '位置误差m', '朝向误差rad', '最终策略原因'))
    collision_details = ''
    if collisions:
        evidence = [{k: r[k] for k in ('id', 'obstacle_contacts', 'obstacle_overlap_paths', 'last_online_command_vw')}
                    for r in records if r['collision']]
        map_name='激光地图' if manifest['adapter_config'].get('lidar',{}).get('enabled') else 'RGB 地图'
        collision_details = ('<details><summary>实际碰撞记录</summary><p>这些是物理仿真的接触记录。'
                             +map_name+'上的规划检查即使通过，也不能证明真实物理避障成立。</p><pre>'
                             + html.escape(json.dumps(evidence, ensure_ascii=False, indent=2)) + '</pre></details>')
    block = f'''<section id="test-review"><h2>冻结子集评测汇总</h2>
    <p>完成 {len(records)}/{len(manifest['cases'])}；严格成功 {successes}/{len(records)}；碰撞 {collisions}。
    这是原测试集 {len(records)}/{manifest['source_split_cases']} 条，不是完整测试集成绩。</p>
    <p>{minimal_translation} 条总行驶长度不足 5 cm（包含物理微小抖动），不能视为完成探索。
    表中停滞与最终误差只描述现象，不能单独证明深度、检测或规划中的某一项是唯一原因。每条视频保留实际失败过程。</p>
    <p>执行与渲染检查：{acceptance['contract_passed']}；完整地图几何回放：{audit['passed']}。
    视频可播放、地图有更新与任务导航成功分别统计。</p>
    <div style="overflow-x:auto;max-width:100%"><table style="border-collapse:collapse;font-size:14px;min-width:1000px;width:100%">
    <thead><tr>{headers}</tr></thead><tbody>{''.join(table)}</tbody></table></div>{collision_details}</section>'''
    target = root/'index.html'
    page = target.read_text()
    if 'id="test-review"' in page:
        raise ValueError('Report already enriched; rebuild the dashboard before enriching again')
    page = page.replace('<section>', block+'<section>', 1)
    target.write_text(page)
    print(json.dumps(dict(html=str(target), cases=len(records), successes=successes, collisions=collisions)))


if __name__ == '__main__':
    main()
