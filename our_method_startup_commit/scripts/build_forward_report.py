"""Embed same-initialization V7/V7.1 physical paths and measured motion behavior."""
import argparse
import base64
import html
from pathlib import Path
import numpy as np
from rgbnav.evaluation import read_json, write_json, summarize, yaw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', type=Path, required=True)
    args = parser.parse_args()
    root = args.evaluation.resolve()
    manifest, summary = read_json(root/'manifest.json'), summarize(root)
    analysis = read_json(root/'forward_motion_analysis.json')
    regressions = read_json(root/'preflight.json')['regressions_passed']
    baseline = root.parents[1]/manifest['baseline_evaluation']
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plots = root/'plots'
    plots.mkdir(exist_ok=True)
    cards = []
    for case, motion in zip(manifest['cases'], analysis['cases']):
        current, previous = motion['current'], motion['baseline']
        states = np.load(root/'episodes'/case['id']/'trajectory.npz')['states']
        old = np.load(baseline/'episodes'/case['id']/'trajectory.npz')['states']
        expert = np.load(case['reference_trajectory'])['states']
        fig, ax = plt.subplots(figsize=(7, 5.5))
        for trace, label, color in [(expert, 'Expert reference', '#a3acb5'), (old, 'V7', '#c56c50'), (states, 'V7.1 forward', '#148567')]:
            ax.plot(trace[:, 2], trace[:, 3], label=label, color=color)
            end = trace[-1, 2:4]
            angle = float(yaw(trace[-1, 5:9]))
            ax.annotate('', xy=end+.22*np.array([np.cos(angle), np.sin(angle)]), xytext=end,
                arrowprops=dict(arrowstyle='->', color=color, lw=2))
        ax.scatter(*states[0, 2:4], c='black', s=30, label='Same initialization')
        ax.scatter(*case['task']['target']['goal_xy'], marker='*', s=110, c='#b99123', label='Scoring goal')
        ax.set(title=case['id']+' / '+case['task']['target']['name'], xlabel='World x (m)', ylabel='World y (m)')
        ax.set_aspect('equal')
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
        fig.tight_layout()
        plot = plots/(case['id']+'_forward_comparison.png')
        fig.savefig(plot, dpi=120)
        fig.savefig(plot.with_suffix('.svg'))
        plt.close(fig)
        image = 'data:image/png;base64,'+base64.b64encode(plot.read_bytes()).decode()
        rows = []
        for label, item in [('V7', previous), ('V7.1', current)]:
            values = [label, item['outcome'], f"{item['duration_sim_s']:.1f}", f"{item['path_length_m']:.2f}",
                f"{item['physical_reverse_fraction']*100:.1f}%", f"{item['physical_reverse_distance_m']:.3f}",
                f"{item['physical_moving_speed_median_m_s']:.3f}", str(item['physical_translation_direction_switches']),
                str(item['final15s_command_direction_switches'])]
            rows.append('<tr>'+''.join('<td style="padding:5px 10px">'+html.escape(v)+'</td>' for v in values)+'</tr>')
        headings=['版本','结果','仿真秒','行驶m','倒车时间/移动时间','倒车m','移动速度中位数m/s','实际进退切换','最后15s指令进退切换']
        table='<div style="overflow-x:auto"><table><tr>'+''.join('<th style="padding:5px 10px">'+h+'</th>' for h in headings)+'</tr>'+''.join(rows)+'</table></div>'
        cards.append(f'<article><h3>{html.escape(case["id"])}</h3>{table}<img style="max-width:100%;height:auto" src="{image}" alt="V7与V7.1同初始化真实轨迹">'
            f'<p>普通导航倒车指令帧数：{len(current["ordinary_reverse_frames"])}；完成有界旋转后前进脱困：{sum(v["completed"] for v in current["bounded_turn_forward_recoveries"])}次。严格终点误差：{current["terminal_position_error_m"]:.3f}m / {current["terminal_heading_error_rad"]:.3f}rad。</p></article>')
    successes = sum(r['outcome']=='success' for r in summary['results'])
    collisions = sum(bool(r['obstacle_contacts'] or r['obstacle_overlap_paths']) for r in summary['results'])
    block = ('<section id="forward-comparison"><h2>V7.1 前向行驶与近距控制复测</h2>'
        f'<p>完成{len(summary["results"])}条既有开发案例；严格成功{successes}/{len(summary["results"])}，碰撞{collisions}。{regressions}项工程回归通过。原初始化、120秒上限、8cm/0.12rad评分、渲染设置和感知模型保持一致；速度上限改为0.35m/s与1rad/s。</p>'
        '<p>普通路径仅允许前进与旋转，探索路段连续衔接；限速依据当前曲线与完整制动距离，不再由全车周围最小间隙直接决定。未知空间和车体矩形扫掠检查保持有效。受困脱离倒车仅有0.12m累计请求预算；真实倒车含执行器制动尾段，另按物理速度统计。</p>'
        '<p>近距锁定站位，先到位制动、再快速原地转向；至多一次显著位置修正和一次新观测朝向复核。核验失败有界退出，不放宽ARRIVE判定。实际运动更果断、路线更短或倒车更少均不能代替严格成功评分。</p>'
        '<p>本轮是已用于开发的三例复测，不是新的独立测试集成绩。轨迹箭头是真实终止朝向，真值仅用于事后评分和本图。</p>'+''.join(cards)+'</section>')
    block = block.replace('</h2>', f'</h2><p>按实际120Hz物理轨迹统计，移动帧（车身纵向速度绝对值&gt;0.015m/s）的速度中位数：V7 {analysis["baseline_pooled_actual_moving_speed_median_m_s"]:.3f} → 本轮 {analysis["pooled_actual_moving_speed_median_m_s"]:.3f}m/s；累计实际倒车：{analysis["baseline_actual_reverse_distance_m"]:.3f} → {analysis["actual_reverse_distance_m"]:.3f}m。停止、旋转和任务成功另行统计，不能将移动时速度等同任务效率。</p>', 1)
    audit = read_json(root/'curved_path_audit.json')
    if not audit['passed']:
        rejected = []
        for record in audit['episodes']:
            for violation in record['violations']:
                rejected.append(dict(case=record['case'], **violation))
        write_json(root/'planning_audit_review.json', dict(raw_audit_passed=False, findings=rejected,
            conclusion='Keep failed planning reservation checks visible; a stopped blocked turn is not a successful plan.'))
        warning = ('<p style="background:#ffe4df;padding:12px"><strong>地图回放未全部通过：</strong>'
            '冰箱例在最后站位缺少所需转身空间，原始检查保留为失败；控制器拒绝旋转并退出。'
            '本轮无实际碰撞不能代替规划预留检查，也不能把这条任务计为成功。</p>')
        block = block.replace('</h2>', '</h2>'+warning, 1)
    target = root/'index.html'
    if manifest['adapter_config']['forward_navigation'].get('turn_forward_clearance_recovery'):
        block = block.replace('</h2>', '</h2><p><strong>本轮有界脱困：</strong>常规余量阻塞时，先寻找完整已知空闲的旋转＋前进路线，沿用15mm脱困余量，终点必须通过常规余量。每次最多35cm／9秒、每条最多两次；执行中继续按最新扫描验证加速和完整制动轨迹。全局膨胀不缩小，不修改占据或未知格，最终对齐站位保持锁定。单层地图仍不能证明全车高度安全。</p>', 1)
    page = target.read_text()
    assert 'id="forward-comparison"' not in page
    page = page.replace('<section>', block+'<section>', 1)
    page = page.replace('>depth 小视频</a>', '>激光扫描 小视频</a>')
    page = page.replace('安全绕行与持续语义探索沿用V6.1。', 'V7.1使用前向路线跟踪与固定站位控制；地图仍由激光更新。')
    target.write_text(page)
    write_json(root/'forward_report.json', dict(cases=len(summary['results']), successes=successes, collisions=collisions,
        embedded_comparison_plots=len(cards), no_ordinary_reverse=analysis['no_ordinary_reverse'], runtime_sources_unchanged=analysis['sources_unchanged']))
    print(dict(html=str(target), cases=len(cards), successes=successes, collisions=collisions))


if __name__ == '__main__':
    main()
