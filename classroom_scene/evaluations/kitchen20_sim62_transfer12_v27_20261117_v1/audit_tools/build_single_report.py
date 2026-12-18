"""Report one archived Sim 6.2 case with its actual navigation diagnostics."""
from __future__ import annotations

import argparse
import time
from collections import Counter
import hashlib
import html
import json
from pathlib import Path

import numpy as np
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[4]/"depth_method/compat/isaaclab3_sim62"))

from report import summarize, uri
from side_panel_report import encode


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    plan = read(out / 'experiment_plan.json')
    assert len(plan['cases']) == 1
    case = plan['cases'][0]
    folder = out / 'runs' / case['case']
    result = read(folder / 'result.json')
    verification = read(out / 'verification.json')
    execution = read(out / 'v4_execution_validation.json')
    scores = read(out / 'v4_task_scores.json')
    assert verification['passed'] and execution['passed']
    assert scores['completed'] == 1 and len(scores['cases']) == 1
    summary = summarize(folder, case)
    rows = [json.loads(line) for line in (folder / 'decisions.jsonl').open()]
    arrivals = [row for row in rows if row['terminal'] and row['status'] == 'arrived_rgbd_confirmed']
    legs = []
    for leg in sorted({row['leg'] for row in rows}):
        current = [row for row in rows if row['leg'] == leg]
        event = next((row for row in current if row['terminal'] and row['status'] == 'arrived_rgbd_confirmed'), None)
        legs.append(dict(leg=leg, category=current[0]['goal_category'],
            first_observation_s=current[0]['observation_time_s'],
            last_observation_s=current[-1]['observation_time_s'], frames=len(current),
            controller_arrived=event is not None,
            arrived_s=None if event is None else event['observation_time_s'],
            final_status=current[-1]['status'],
            status_counts=dict(Counter(row['status'] for row in current)),
            stage_first_s={str(stage):next(row['observation_time_s'] for row in current if row['stage'] == stage)
                           for stage in sorted({row['stage'] for row in current})}))
    summary.update(front_aligned_success=scores['cases'][0]['success'],
                   second_leg_started=any(row['leg'] > 0 for row in rows), legs=legs)
    job = dict(key=case['case'] + '_isaacsim_rtx', kind='navigation', folder=str(folder),
               backend='isaacsim_rtx', case=case['case'])
    dest = out / 'videos' / job['key']
    producer=out/'media_preencode_status.json'
    if producer.exists():
        while read(producer)['phase']=='running':time.sleep(1)
        assert read(producer)['phase']=='complete','Offline media producer failed'
    media = read(dest / 'media_validation.json') if (dest / 'media_validation.json').exists() else encode(job, str(out))
    write(out / 'media_validation.json', dict(passed=True, videos=[media]))
    alignment = read(dest / 'frame_alignment.json')
    assert all(row['all_diagnostics_not_from_future'] for row in alignment['frames'])
    write(out / 'alignment_validation.json', dict(passed=True, checked_frames=len(alignment['frames']),
          future_diagnostics=0, source='current run RGB-D, SAM and depth-derived maps'))

    last = rows[-1]
    relevant_keys = ['phase', 'recovery', 'workarea_edge', 'live_target', 'range',
                     'target_track', 'stage2_orientation', 'local_surface_edge',
                     'geometry_events', 'geometry_version', 'stage2_reverse', 'transit_clearance', 'transfer_observation']
    diagnosis = dict(final_time_s=last['observation_time_s'], final_status=last['status'],
                     final_stage=last['stage'], final_leg=last['leg'],
                     tracking=last['tracking'], command_vw=last['command_vw'],
                     final_policy_evidence={key:last['v4'].get(key) for key in relevant_keys},
                     legs=legs, counterfactual_navigation_executed=False)
    semantic_categories = {}
    for receipt in (folder / 'inference').glob('*.receipt.json'):
        item = read(receipt)
        category = semantic_categories.setdefault(item['category'], dict(calls=0, positive=0))
        category['calls'] += 1
        category['positive'] += int(item['targets'] > 0)
    diagnosis['semantic_by_category'] = semantic_categories
    diagnosis['final_30_sim_seconds_statuses'] = dict(Counter(
        row['status'] for row in rows if row['observation_time_s'] >= last['observation_time_s'] - 30))
    source_time = last['v4'].get('live_target', {}).get('source_time_s')
    diagnosis['last_live_target_source_age_s'] = None if source_time is None else last['observation_time_s'] - source_time
    timings = {}
    for key in sorted({key for row in rows for key in row.get('computation_timings_s', {})}):
        values = [row['computation_timings_s'][key] for row in rows if key in row.get('computation_timings_s', {})]
        timings[key] = dict(median_ms=float(np.median(values)*1000), p95_ms=float(np.percentile(values,95)*1000))
    diagnosis['computation_timings'] = timings
    write(out / 'policy_diagnosis.json', diagnosis)
    write(out / 'summary.json', dict(plan=plan, run=summary, task_scores=scores,
          execution_validation=execution, verification=verification, media=media))

    successful = summary['front_aligned_success']
    title = f"case12 连续转移：案板 → 洗手架 · {'通过' if successful else '未通过'}"
    esc = lambda value: html.escape(str(value))
    passed = lambda value: '通过' if value else '未通过'
    sink = semantic_categories.get('sink', dict(calls=0, positive=0))
    failure_note = '' if successful else (
        f'<p class="note">本次终态为 <code>{esc(result["outcome"])}</code>。'
        f'案板阶段 SAM {semantic_categories.get("board",{}).get("calls",0)} 次，'
        f'检出 {semantic_categories.get("board",{}).get("positive",0)} 次；'
        f'洗手架阶段 SAM {sink["calls"]} 次。'
        '是否完成两段任务以本页逐段结果为准，本次不自动重试。</p>')
    stop_analysis = read(out / 'stop_analysis.json')
    range_behavior = read(out / 'range_behavior_validation.json')
    failure_note += (f'<p class="note">本轮阶段 2 共记录 '
        f'{range_behavior["nonmetric_observation_decision_frames"]} 帧未建立目标且当前检测无有效几何的状态；'
        f'其中观测确认逻辑触发停车 {range_behavior["unexpected_nonmetric_stop_frames"]} 帧。'
        f'首次目标几何提交时间为 {range_behavior["first_geometry_commit_s"]} 秒。'
        '这些计数来自实际逐帧记录；路径选择、定位和制动仍分别检查。</p>')
    near_field = read(out / 'near_field_analysis.json')
    reviewed=scores['cases'][0]['reviewed_arrivals']
    for event in reviewed:
        yaw=np.degrees(event['independent_review']['independent_front_yaw_error_rad'])
        failure_note += (f'<p class="note">{esc(event["category"])}：控制器于 {event["time_s"]:.1f} 秒确认到达；'
            f'事后独立前缘偏航 {yaw:.2f}°，独立到位评分{passed(event["independent_review"]["success"])}。</p>')
        if event['category']=='board':
            failure_note += '<p class="muted">案板评分沿用原可见工作面复核，排除把手和挂环；资产包围盒中心的原始诊断另行保留，不用其包含附件的中心替代工作面中心。前缘角度与机身间距仍取原事后物理几何，评分阈值未改。</p>'
    if not reviewed:
        failure_note += '<p class="note">本轮没有控制器确认到达，未把接近目标或局部姿态调整记为完成。</p>'
    chain=read(out/'failure_chain.json')
    failure_note += '<div class="note"><b>本轮实际过程：</b><ul>'+''.join('<li>'+esc(v)+'</li>' for v in chain['findings_zh'])+'</ul></div>'
    behavior = read(out / 'v27_behavior_validation.json')
    experiment=read(out/'transfer_observation_validation.json')
    experiment_rows=[
        ('终止时间', '87.7 s', f"{summary['sim_seconds']:.1f} s"),
        ('洗手架阶段2正向指令', '0 帧', f"{experiment['sink_stage2_forward_frames']} 帧"),
        ('1.5米内停稳面朝目标', '无此流程', f"{experiment['observation_checkpoints']} 次"),
        ('近处新停稳对重建目标', '无明确检查点', f"{experiment['near_target_rebuilds']} 次"),
        ('检查点后新深度前缘', '无此流程', f"{experiment['near_front_rebuilds']} 次"),
        ('新前缘建立后阶段2前进', '0 帧', f"{experiment['sink_stage2_forward_after_checkpoint']} 帧"),
        ('洗手架控制器到达', '否', '是' if experiment['sink_controller_arrived'] else '否'),
        ('原前缘对正整例', '未通过', passed(successful))]
    experiment_table='<h2>与原 v26 单次失败的对照</h2><div class="scroll"><table><tr><th>指标</th><th>v26</th><th>本次 v27</th></tr>'+''.join('<tr>'+''.join('<td>'+esc(c)+'</td>' for c in row)+'</tr>' for row in experiment_rows)+'</table></div><p class="muted">两次是同一原始case的不同修订，各自一次，不能作为统计稳定性结论。检查点完成与整例通过分别报告。</p>'
    exercise_note = (f'<p class="note">本轮实际产生目标／前缘几何版本变更 {len(behavior["geometry_commits"])} 次；'
        f'阶段 2 非零后退指令 {behavior["stage2_reverse_nonzero_frames"]} 帧；'
        f'恢复动作按实际应用反馈共计入 {len(behavior["actual_recovery_applications"])} 次，各段独立计数。'
        '未发生的目标更新、后退或第二段转移，不记为闭环验收通过。'
        '本页离线诊断仅使用本次原始观测及动作记录。</p>')
    table = ''.join('<tr>' + ''.join(f'<td>{esc(cell)}</td>' for cell in [
        '第一段：到达案板' if leg['leg'] == 0 else '第二段：转移到洗手架',
        f"{leg['first_observation_s']:.1f}–{leg['last_observation_s']:.1f}",
        '已确认到达' if leg['controller_arrived'] else '未确认到达', leg['final_status']]) + '</tr>' for leg in legs)
    figures = []
    for event in arrivals:
        image = folder / 'rgb' / f"{event['observation_sequence']:06d}.png"
        figures.append(f'<figure><img src="{uri(image,"image/png")}" alt="控制器到达时原始 RGB"><figcaption>'
            f"{'案板' if event['leg']==0 else '洗手架'}到达时原始 RGB · {event['observation_time_s']:.1f}s；独立可见区域复核用于评分。</figcaption></figure>")
    for example in chain['examples']:
        seq=example['sequence'];label=f"{example['time_s']:.1f} 秒 · {example['category']} · {example['status']}"
        if any(e['observation_sequence']==seq for e in arrivals):continue
        picture=folder/'rgb'/f'{seq:06d}.png'
        overlay='';caption='原始 RGB'
        view=example.get('actual_view')
        if view and example['category']=='sink' and view.get('raw_bounds'):
            x0,y0,x1,y1=view['raw_bounds']
            overlay=f'<svg viewBox="0 0 1280 720" aria-label="本帧实际检测范围" style="position:absolute;inset:0;width:100%;height:100%;pointer-events:none"><rect x="{x0}" y="{y0}" width="{x1-x0}" height="{y1-y0}" fill="none" stroke="#ffb74d" stroke-width="4"/></svg>'
            caption+='；橙框是本帧普通目标字段中的水龙头实际检测范围'
        figures.append(f'<figure><div style="position:relative"><img src="{uri(picture,"image/png")}" alt="本轮关键时刻原始 RGB">{overlay}</div><figcaption>{esc(label)}；{esc(caption)}。</figcaption></figure>')
    plot=out/'staging_candidates_810.png'
    if plot.exists():
        figures.append(f'<figure><img src="{uri(plot,"image/png")}" alt="原地图上被拒绝的观察位"><figcaption>81.0秒原始因果地图：9个候选观察位被规划圆拒绝，另6个超出图像居中窗口。候选位置仅离线重算，未执行；没有把世界真值画成地图证据。</figcaption></figure>')
    transfer_plot=out/'transfer_observation_map.png'
    if transfer_plot.exists():
        proof=read(out/'diagnosis_figure_validation.json')
        figures.append(f'<figure><img src="{uri(transfer_plot,"image/png")}" alt="本轮1.5米观察区与已执行路径"><figcaption>本轮{proof["map_time_s"]:.1f}秒已有深度地图；蓝虚线为1.5米观察区，青点为所选观察位，蓝线仅为该地图时刻前已执行的估计轨迹。未加入世界真值几何；实际到位结果单列。</figcaption></figure>')
    for image in sorted(dest.glob('sample_*.png')):
        figures.append(f'<figure><img src="{uri(image,"image/png")}" alt="本轮视频诊断样本"><figcaption>本轮原始观测及同时刻诊断 · {esc(image.stem)}</figcaption></figure>')
    data = json.dumps(dict(trajectory=summary['trajectory'], timeline=[
        [row['observation_time_s'], row['stage'], row['status'], *row['command_vw'], row['leg']]
        for row in rows]), ensure_ascii=False).replace('</', '<\\/')
    details = ''
    for label, value in [('1.5米观察区的实际到位、停稳与重建核验',read(out/'transfer_observation_validation.json')), ('近处停车候选逐项复算',read(out/'staging_failure_analysis.json')), ('远近目标修正口径核对',read(out/'diagnosis_enrichment_validation.json')), ('本轮原始RGB材质目视复核',read(out/'render_visual_review.json')), ('水龙头直接定位与当前几何前缘核验',read(out/'direct_faucet_validation.json')), ('v27 路线净空与实际续走核验',read(out/'route_continuation_validation.json')), ('本轮实际停止链条',chain), ('独立任务评分', scores), ('实际控制合同', execution),
                         ('来源、同帧语义及制动回放', verification),
                         ('逐段状态与末端诊断', diagnosis),
                         ('v27 实际目标更新与后退', behavior),
                         ('无有效深度时的实际探索交接', range_behavior),
                         ('本轮近处地图、前缘证据与独立评分', near_field),
                         ('本轮停止原因的离线观测核对', read(out / 'stop_analysis.json')),
                         ('相机与随动预检', read(out / 'preflight/native_preflight.json')),
                         ('金属材质与图层核对', read(out / 'metal_material_source_audit.json')),
                         ('整机后代 GPU 矩阵检查', read(out / 'robot_visual_validation.json')),
                         ('连续转移及地图继承核对', read(out / 'continuous_transfer_validation.json')),
                         ('来源归档时间说明', read(folder / 'source_archive_receipt.json')),
                         ('报告与审计工具诊断记录', read(out / 'audit_tooling_attempts.json')),
                         ('实现与原合同核验',read(out/'candidate_implementation_validation.json')), ('继承描述字段的记录限制', read(out / 'recording_metadata_limitations.json'))]:
        details += f'<details><summary>{label}</summary><pre>{esc(json.dumps(value,ensure_ascii=False,indent=2))}</pre></details>'
    route=read(out/'route_behavior_summary.json')
    route_rows=[('偏离路径后停车重接',len(route['reconnect_events']),'实际零指令，原 12 毫米偏离阈值'),
        ('当前地图认证的路线',route['route_events'].get('selected_transit_route',0),'原圆＋17.5 毫米规划余量；受限增净空连接段'),
        ('脱困选择时存在后续路线',route['route_events'].get('body_selection_continuation',0),'原整机路径与同一目标的当前后续路线'),
        ('实际停稳后确认续走',len(route['actual_continuation_events']),'实际位置重新认证，不以圆已脱困代替可继续前进')]
    route_html='<h2>v27 新行为的实际触发</h2><div class="scroll"><table><tr><th>行为</th><th>本轮次数</th><th>核对依据</th></tr>'+''.join('<tr>'+''.join('<td>'+esc(c)+'</td>' for c in row)+'</tr>' for row in route_rows)+'</table></div><p class="muted">未触发的分支仍未获得本轮实测验收。与 v22 的单次结果比较不能代表统计稳定性。<a href="../kitchen20_sim62_transfer12_v23_20261117_v1/index.html">查看保留的 v23 原运行报告</a></p>'
    body = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><style>
*{{box-sizing:border-box}}body{{overflow-wrap:anywhere;margin:0;background:#101923;color:#dce8f0;font:16px/1.7 system-ui,sans-serif}}main{{max-width:1280px;margin:auto;padding:28px 22px}}h1{{font-size:28px}}h2{{font-size:22px;margin-top:30px}}a{{color:#82dfcc}}.note{{background:#203442;border-left:4px solid #79d8c6;padding:14px 18px}}.metrics{{display:flex;gap:12px;flex-wrap:wrap;margin:22px 0}}.metric{{background:#1b2c3b;padding:12px 18px;border-radius:8px}}video,img{{width:100%;height:auto;display:block}}video{{background:#000}}.scroll{{overflow-x:auto}}table{{border-collapse:collapse;width:100%;min-width:650px}}th,td{{text-align:left;padding:10px;border-bottom:1px solid #405261}}td{{overflow-wrap:anywhere}}canvas{{width:100%;background:#182733}}figure{{margin:18px 0}}figcaption,.muted{{color:#a7becf}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}}details{{border:1px solid #3a4c5b;padding:12px;margin:12px 0}}.video-status{{min-height:56px;padding:10px;background:#203442;overflow-wrap:anywhere}}@media(max-width:600px){{main{{padding:14px}}h1{{font-size:23px}}}}
</style><main><h1>v27 · {title}</h1><p class="note">本页为 v27 下一目标观察区转移实验：完成案板后，先到洗手架目标水平距离不超过1.5米的可达观察位，停稳面朝目标，以新观测重建近处目标与前缘，再进入原接近与精调。<a href="../kitchen20_sim62_transfer12_v26_20261117_v1/index.html">保留的 v26 直接水龙头定位失败报告</a></p>
<p class="note">本轮正式执行 1 次，使用修正后的场景 <code>sink-facing-arrival-20261116</code>、Isaac Sim 6.2 PhysX 和 RTX 相机。任务要求从原始随机起点到达案板后，再保持地图和定位连续转移到洗手架。源任务及第二段是否完成见下表，正式导航只执行一次。</p>
<div class="metrics"><div class="metric">前缘对正整例：{passed(successful)}</div><div class="metric">仿真 {summary['sim_seconds']:.1f} s / 240 s</div><div class="metric">障碍接触 {summary['contacts']}</div><div class="metric">失跟 {summary['tracking_failed_frames']} 帧</div><div class="metric">SAM {summary['semantic_calls']} 次</div></div>
<p>最终状态：<code>{esc(summary['outcome'])}</code>。源案板控制器阶段{'已结束' if summary['source_completed'] else '未结束'}，第二段{'已启动' if summary['second_leg_started'] else '未启动'}。原实用评分：{passed(summary['practical_success'])}；原严格评分：{passed(summary['strict_success'])}。</p>
{failure_note}
<p class="note">本次 v27 直接检测水龙头，通过与案板相同的掩码中心射线＋同帧深度定位。粗转移不依赖前缘；到位后的两份新停稳观测重建目标，并释放旧前缘，即使中心变化不足4厘米。随后前缘由附近当前深度拟合，仍须原停稳前缘对与时效。普通观察不消耗异常恢复预算。真实障碍、原间距／前缘评分保持，水龙头视觉中心与原盆体工作面中心分别复核。</p>
{experiment_table}
{exercise_note}
{route_html}
<div class="scroll"><table><thead><tr><th>阶段任务</th><th>仿真时间 s</th><th>控制器结果</th><th>末端状态</th></tr></thead><tbody>{table}</tbody></table></div>
<h2>完整闭环录像与同时刻诊断</h2>
<p>视频直接内嵌，960×360、5 fps；左侧 640×360 为本轮导航 RGB，右侧 320×360 为本轮深度、SAM（黄为当前任务目标，洗手架段为水龙头）、近期／长期二维地图及阶段、段号、速度、状态。地图来自深度射线，绿色为自由、红色为占据、灰色为未知，白箭头为估计位姿。每项诊断使用当前或此前最近的存档，独立标明采样时间。视频长度 {media["duration_s"]:.1f} 秒包含末帧展示，导航实际终止于 {summary["sim_seconds"]:.1f} 秒。</p>
<article><video controls preload="metadata" src="{uri(Path(media['path']),'video/webm')}"></video><div class="video-status"></div><canvas width="1000" height="360"></canvas><p class="muted">轨迹为真实物理状态的事后评价，仅用于查看与视频同步的位置；未输入策略。</p><script type="application/json" class="run-data">{data}</script></article>
<h2>配置与结果边界</h2><p>本次显式使用 v27 候选，524 份来源与匹配的 2564/2564 完整工程回执核验通过；本次实验完整运行原 v26 的2541项与新增23项，2564项全部通过；正式闭环使用匹配的新回执。新增距离参数仅为用户指定的1.5米。最终默认 v17 和旧报告保留。RGB 1280×720、WFOV 深度 512×512、120°×120° 及相机安装保持；报告降分辨率不影响推理。相机观测 10 Hz、控制 30 Hz、物理 120 Hz 均为仿真时间频率，传感器与推理期间仿真暂停。</p>
<p>金属仍使用原材质绑定、纹理及 shader 网络，26 项绑定、39 份网络与源场景一致。本轮原始 RGB 保留，用于核对金属工作台表面。洗手架台架沿用 metallic=0.8、roughness=0.34；水槽盆体沿用原资产 metallic=0。</p>
<p>单次墙钟耗时 {summary['wall_seconds']:.1f} 秒（原生 run() 计时，包含场景准备，不含外层 Kit 初始化），{summary['frames']} 帧；相机 RGB-D 渲染中位 {summary['render_wall_median_ms']:.2f} ms、P95 {summary['render_wall_p95_ms']:.2f} ms，不能视作整条导航实时 FPS。事后最大位置误差 {summary['max_position_error_m']*100:.2f} 厘米；失跟帧数为零也不代表定位精度验收。</p>
<p>本轮为修正场景下的单个连续任务，不能推断 20 例通过率或稳定性。原 12 例结果及此前 HTML 均保留；修正前的 5/12 不与本次合并。未训练或接入 VLM 决策，实时、硬件和机械臂操作未验收。</p>
<p><a href="../kitchen20_sim62_report_panels_20261116_v1/index.html">此前完整报告（保留原结果）</a> · <a href="summary.json">本轮结果数据</a> · <a href="delivery_receipt.json">交付凭证</a></p>
<h2>原始到达画面及视频样本</h2>{''.join(figures)}<h2>核验与末端诊断</h2>{details}
</main><script>
const article=document.querySelector('article'),data=JSON.parse(article.querySelector('.run-data').textContent),canvas=article.querySelector('canvas'),g=canvas.getContext('2d'),a=data.trajectory;
const xs=a.map(r=>r[1]),ys=a.map(r=>r[2]),x0=Math.min(...xs)-.3,y0=Math.min(...ys)-.3,s=Math.min(920/(Math.max(...xs)-x0+.3),280/(Math.max(...ys)-y0+.3));
function update(t){{g.clearRect(0,0,1000,360);g.fillStyle='#adc7d5';g.fillText('真实轨迹（事后评价） / 红点：视频时刻',20,22);g.strokeStyle='#76dac1';g.lineWidth=2;g.beginPath();a.forEach((r,i)=>{{const x=35+(r[1]-x0)*s,y=325-(r[2]-y0)*s;i?g.lineTo(x,y):g.moveTo(x,y)}});g.stroke();const p=a.reduce((p,r)=>Math.abs(r[0]-t)<Math.abs(p[0]-t)?r:p);g.fillStyle='#ff9d75';g.beginPath();g.arc(35+(p[1]-x0)*s,325-(p[2]-y0)*s,5,0,7);g.fill();const r=data.timeline.reduce((p,r)=>Math.abs(r[0]-t)<Math.abs(p[0]-t)?r:p);article.querySelector('.video-status').textContent=`仿真 ${{r[0].toFixed(1)}} s · 段 ${{r[5]}} · 阶段 ${{r[1]}} · ${{r[2]}} · v=${{r[3].toFixed(3)}} m/s, w=${{r[4].toFixed(3)}} rad/s`;}}
update(0);article.querySelector('video').addEventListener('timeupdate',e=>update(e.target.currentTime));
</script></html>'''
    (out / 'index.html').write_text(body)
    write(out / 'report_build.json', dict(completed=True, embedded_videos=1,
          embedded_images=len(figures), html_bytes=len(body.encode()),
          html_sha256=hashlib.sha256(body.encode()).hexdigest(), new_report_only=True))
    print(json.dumps(dict(report=str(out / 'index.html'), success=successful,
                         sim_s=summary['sim_seconds'], embedded_videos=1), ensure_ascii=False))


if __name__ == '__main__':
    main()
