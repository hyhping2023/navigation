"""Embedded startup dashboards with separate simulated-time and CPU evidence."""
import argparse
import html
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rgbnav.evaluation import read_json,write_json,sha256
from scripts.embed_r16_test_report import data_uri
from scripts.report_startup_timeaware import main as build_dashboards
from scripts.analyze_startup_information_gain import analyze as observation_gains


def timings(folder):
    manifest=read_json(folder/'manifest.json');scores=read_json(folder/'full_test_analysis.json')
    analysis=read_json(folder/'startup_escape_analysis.json')
    handovers={x['id']:x['complete_panorama_handover_s'] for x in analysis['results']}
    results={}
    for number,case in enumerate(manifest['cases'],1):
        score=next(x for x in scores['results'] if x['id']==case['id'])
        source=folder/'policy_outputs'/f'episode_{number:03d}_{score["target_category"]}'
        rows=[json.loads(s) for s in (source/'predictions.jsonl').read_text().splitlines()]
        latencies=[];searches={};selections={};maximum_attempts=maximum_skips=0;search_wall=0.
        for row in rows:
            state=row.get('controller_state',{})
            if state.get('task_stage',{}).get('index')!=1:continue
            latencies.append(row['latency_wall_s'])
            active=state.get('adaptive_startup',{}).get('active_observation',{})
            maximum_attempts=max(maximum_attempts,active.get('route_search_attempts',0))
            maximum_skips=max(maximum_skips,active.get('route_search_skips',0))
            search_wall=max(search_wall,active.get('route_search_wall_s',0.))
            route=active.get('goal_route',{})
            if 'wall_s' in route:searches[(route['wall_s'],route.get('expanded_states'))]=route['wall_s']
            decision=active.get('last_decision',{})
            if decision.get('policy')=='targeted_body_gap_joint_observation_and_motion':
                selections[decision['time_s']]=decision['selection_wall_s']
        array=np.asarray(latencies,float)
        results[case['id']]=dict(complete_panorama_handover_s=handovers[case['id']],
            strict_outcome=score['outcome'],practical_outcome=score['practical_outcome'],
            stage_one_decision_count=len(array),stage_one_decision_wall_sum_s=float(array.sum()),
            stage_one_decision_wall_p50_s=float(np.median(array)),
            stage_one_decision_wall_p95_s=float(np.percentile(array,95)),
            stage_one_decision_wall_max_s=float(array.max()),
            route_search_attempts=maximum_attempts or len(searches),route_search_skips=maximum_skips,
            route_search_wall_sum_s=search_wall or float(sum(searches.values())),
            targeted_selection_count=len(selections),
            targeted_selection_wall_max_s=max(selections.values(),default=None))
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--evaluation',type=Path,required=True)
    args=parser.parse_args();folder=args.evaluation.resolve()
    build_dashboards()
    old=Path(read_json(folder/'previous_joint_escape_evidence_sha256.json')['evaluation'])
    previous,current=timings(old),timings(folder)
    gains=observation_gains(folder)
    workers_before=len(read_json(old/'parallel_plan.json')['workers'])
    workers_now=len(read_json(folder/'parallel_plan.json')['workers'])
    budget=read_json(folder/'manifest.json')['adapter_config']['startup_active_observation']['route_wall_limit_s']
    result=dict(scope='Same previously inspected original starts and protocol; worker allocations are recorded separately. '
        'Physical execution is synchronous: inference pauses physics. Per-decision latency includes perception '
        'and planning. The targeted-selection timer excludes initial blocker extraction; total decision latency includes it. '
        'These are single paired engineering runs, not a real-time guarantee or independent holdout.',
        previous_evaluation=str(old),current_evaluation=str(folder),previous=previous,current=current,
        actual_observation_gains=gains,previous_parallel_workers=workers_before,current_parallel_workers=workers_now)
    paired=folder/'paired_efficiency_replay.json'
    if paired.exists():result['read_only_paired_map_replay']=read_json(paired)
    notes=folder/'performance_environment_notes.json'
    if notes.exists():result['performance_environment_notes']=read_json(notes)
    write_json(folder/'startup_efficiency_comparison.json',result)
    page=(folder/'index.html').read_text()
    page=page.replace('启动脱困：耗时约束与换位补扫','启动脱困：针对缺口补盲与执行效率')
    page=page.replace('上一轮 v6 对照','上一轮 v12 对照')
    page=page.replace('<p>112上一轮找到58 cm路径，却含7次原地转向，30秒时尚未走完。127后退约2.2 cm后，'
        '换位补扫被关闭，局部评分又拒绝全部暂时降分动作，7.4秒提前结束。</p>',
        '<p>上一版112在25.7秒完成完整环视，但127的6次补扫仍未补齐后方车体证据，并进行了13次精细搜索。'
        '本轮针对具体阻塞缺口选择观测位姿，并限制同一停稳位置上的重复完整搜索。</p>')
    page=page.replace('精细分支最多5000状态、30秒搜索墙钟',
        f'精细分支最多5000状态，粗分支最多8秒，完整搜索共享{budget:g}秒软墙钟预算')
    extra=['<section><h2>针对缺口的动作选择与耗时</h2>',
        '<p>起点已安全环视时直接全景；受限起点取得起步观测、仍无完整认证路线时，提取后退1／2／5 cm扫掠中'
        '最先缺失证据的真实车体多边形，比较哪些安全视角能观察这些片段。'
        '左右补扫、前进与后退使用同一评分，近似重复视角为软惩罚；若能与真实历史射线组成独立观测，仍可选择。'
        '最多三个短移动另比较移动后转动的两步组合；第二步须通过当前完整扫掠及原生前缀检查，实际只执行第一步，'
        '停稳读取新C1地图后重选。可见性预测从不写入自由地图，历史射线也不替代当前安全门。</p>',
        '<p>完整路径每次仅枚举附近最多6个全圈认证目标。批处理和缓存只合并同一张地图上完全相同的位姿查询，'
        '整圈粗检只允许提前拒绝，最终仍检查原211个位姿。新位姿可重搜；仅地图变化需至少间隔2秒，'
        f'没有新位姿或地图进展时跳过重复失败搜索。{budget:g}秒是查询间检查的软上限，单次查询可能有少量超出，'
        '不能视为实机实时控制。原30秒仿真上限、运动预算与评分保持。</p>',
        '<div class="scroll"><table><tr><th>案例</th><th>旧／新环视交接</th><th>旧／新完整搜索次数</th>'
        '<th>旧／新启动决策总墙钟</th><th>旧／新决策P95</th><th>新候选比较最大耗时</th></tr>']
    def stamp(value):return '未完成' if value is None else f'{value:.1f}s'
    for key,now in current.items():
        before=previous[key]
        extra.append(f'<tr><td>{html.escape(key)}</td><td>{stamp(before["complete_panorama_handover_s"])}／'
            f'{stamp(now["complete_panorama_handover_s"])}</td><td>{before["route_search_attempts"]}／{now["route_search_attempts"]}</td>'
            f'<td>{before["stage_one_decision_wall_sum_s"]:.1f}s／{now["stage_one_decision_wall_sum_s"]:.1f}s</td>'
            f'<td>{before["stage_one_decision_wall_p95_s"]:.3f}s／{now["stage_one_decision_wall_p95_s"]:.3f}s</td>'
            f'<td>{stamp(now["targeted_selection_wall_max_s"])}</td></tr>')
    extra.append('</table></div><p>决策总墙钟是各次策略调用延迟之和，包含感知与规划，不含场景加载、渲染和视频导出。'
        '候选比较计时不含缺口提取，完整决策计时包含该部分。'
        f'仿真秒与墙钟秒分别列出；旧版{workers_before}路、新版{workers_now}路仿真，'
        '并行负载、感知时序及路径差异仍会影响成对结果，墙钟差异不能独立归因于规划器。</p>')
    if result.get('performance_environment_notes',{}).get('duplicate_readonly_probe_overlapped_initial_startup'):
        extra.append('<p>本轮启动初段还曾与额外的只读回放共享CPU，随后已停止该回放；其未完成的测量不用于本报告。'
            '初段策略延迟包含这段CPU竞争，原始物理执行和评分保留，不将全部墙钟差异归因于算法。</p>')
    if budget>18.:
        extra.append('<p>中间工程版18秒上限曾截断112所需的精细连接并导致启动回退，原结果与源码已保留。'
            '本版为困难连接保留30秒总搜索工作，仍限制粗搜索和重复重试。转动覆盖使用固定世界朝向采样，'
            '原地改变朝向不能制造覆盖改善；预期补扫视角另扣除原生重规划余量及到位容差，'
            '平移若只改善离散旋转比例，还需真正增加连续可转角度才算进展。</p>')
    extra.append(f'<p>另将每次选动作时的固定后方车体缺口，放到真实下一次停稳C1地图上复查：'
        f'记录{len(gains["records"])}次，原缺口至少部分取得当前车体或真实C1证明的有'
        f'{gains["original_gaps_partially_proven_after_scan"]}次，完整取得证明的有'
        f'{gains["original_gaps_fully_proven_after_scan"]}次。原退让终点从缺少车体证据变为通过的有'
        f'{gains["original_endpoint_body_certificates_gained"]}次。该局部证据改善不等于当前已具备完整脱困路线或环视条件。'
        f'<a download="actual_information_gain.json" href="{data_uri(folder/"actual_information_gain.json","application/json")}">下载实际观测核查</a>。</p>')
    if result.get('read_only_paired_map_replay'):
        extra.append('<p>另在同一张保存C1地图上顺序重放冻结旧版与新版规划器，仅比较规划，不计作物理执行：')
        for row in result['read_only_paired_map_replay']:
            extra.append(f'{html.escape(row["fixture"])}：{row["previous"]["wall_s"]:.2f}s → '
                         f'{row["current"]["wall_s"]:.2f}s；新路径完整检查={row["current"]["full_edges_checked"]}。 ')
        extra.append('</p>')
    extra.append(f'<p><a download="startup_efficiency_comparison.json" '
        f'href="{data_uri(folder/"startup_efficiency_comparison.json","application/json")}">下载成对耗时与结果</a></p></section>')
    page=page.replace('<article id="video-', ''.join(extra)+'<article id="video-',1)
    (folder/'index.html').write_text(page)
    media=read_json(folder/'embedded_media_validation.json');media.update(report_sha256=sha256(folder/'index.html'),
        report_bytes=(folder/'index.html').stat().st_size);write_json(folder/'embedded_media_validation.json',media)
    print(json.dumps(dict(report=str(folder/'index.html'),efficiency_comparison=True)))


if __name__=='__main__':main()
