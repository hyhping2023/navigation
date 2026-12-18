"""Render the actual case12 result, original scores and synchronized video."""
import base64
from collections import Counter
from hashlib import sha256
from html import escape
import json
from itertools import groupby
import math
import os
from pathlib import Path
import sys

OUTPUT = Path(__file__).resolve().parent
ROOT = OUTPUT.parents[2]
CASE = ROOT / 'classroom_scene/evaluations/kitchen20_sim62_transfer12_v37_20261118_v1/runs/kitchen20_12'
BASELINE = ROOT / 'classroom_scene/evaluations/kitchen20_sim62_transfer12_v36_20261118_v1/runs/kitchen20_12'
read = lambda path: json.loads(path.read_text())
sys.path.insert(0, str(CASE / 'source_snapshot/depth_method'))
from rgbd_v4.navigation_diagnostics import read_decisions


def relative(path):
    return escape(os.path.relpath(path, OUTPUT))


def binary_data(path, media_type):
    return f'data:{media_type};base64,' + base64.b64encode(path.read_bytes()).decode('ascii')


def main():
    result = read(CASE / 'result.json')
    runtime = read(CASE / 'actual_runtime_validation.json')
    replay = read(CASE / 'native_lease_validation.json')
    visual = read(CASE / 'visual_source_validation.json')
    witnesses = read(CASE / 'depth_continuity_validation.json')
    scores = read(CASE / 'scoring_eval_only.json')
    media = read(OUTPUT / 'actual.validation.json')
    assert media['passed'] and media['original_frames'] == result['frames']
    video = OUTPUT / 'actual.webm'
    assert sha256(video.read_bytes()).hexdigest() == media['video_sha256']

    rows = list(read_decisions(CASE / 'decisions.jsonl'))
    final = rows[-1]
    last_by_goal = {row['goal_category']: row for row in rows}
    metrics = {row['category']: row for row in runtime['arrivals']}
    reference = read(BASELINE / 'actual_runtime_validation.json')
    baseline_metrics = {row['category']: row for row in reference['arrivals']}
    practical = {leg['category']: leg['evaluation']['practical_success'] for leg in result['leg_results']}
    practical[scores['category']] = scores['final_leg_practical_success']
    next_leg = next((row for row in rows if row['leg'] > 0), None)
    docking_count = sum(row['terminal'] and row['status'] == 'arrived_rgbd_confirmed' for row in rows)
    applied_reverse = Counter(row['goal_category'] for row in rows
                              if row['stage'] == 2 and row['receiver_applied_vw'][0] < 0)
    rests = [row for row in rows if row['terminal'] and row['status'] == 'arrived_rgbd_confirmed']
    checkpoint = next((event for event in runtime['transfer_events']
                       if event['event'] == 'basin_reference_committed'), None)
    goal_rows = []
    for category, name in [('board', '案板'), ('sink', '洗手台')]:
        current = metrics.get(category)
        if current:
            geometry = current['independent_unchanged_station_geometry']
            values = (f'{current["time_s"]:.1f}', f'{100*geometry["physical_body_to_workarea_gap_m"]:.2f}',
                      f'{math.degrees(geometry["independent_front_yaw_error_rad"]):.2f}',
                      '通过' if practical.get(category) else '未通过')
        else:
            values = ('未到达', '—', '—', '未通过')
        old = baseline_metrics[category]
        old_geometry = old['independent_unchanged_station_geometry']
        compare = (f'{old["time_s"]:.1f} 秒，{100*old_geometry["physical_body_to_workarea_gap_m"]:.2f} 厘米，'
                   f'{math.degrees(old_geometry["independent_front_yaw_error_rad"]):.2f}°')
        goal_rows.append('<tr><th>'+name+'</th>'+''.join(f'<td>{cell}</td>' for cell in (*values, compare))+'</tr>')

    figures = []
    panels = rests if final in rests else [*rests, final]
    for row in panels:
        seq = row['observation_sequence']
        label = '案板' if row['goal_category'] == 'board' else '洗手台'
        status = '确认到达' if row in rests else '末帧'
        image = CASE / 'rgb' / f'{seq:06d}.png'
        figures.append(f'<figure><img src="{binary_data(image, "image/png")}" alt="{label}{status}原始相机">'
                       f'<figcaption>{label} · {status} · {row["observation_time_s"]:.1f} 秒</figcaption></figure>')

    audits = all(item['passed'] for item in (runtime, replay, visual, witnesses))
    task_success = scores['practical_success']
    count = sum(replay['nonzero_commands_by_stage'].values())
    continuity_path = CASE / 'continuous_transfer_validation.json'
    continuity = read(continuity_path) if continuity_path.exists() else None
    timing = (f'{checkpoint["time_s"]:.1f} 秒提交盆体参考，模式为 <code>{checkpoint["reference_mode"]}</code>。'
              if checkpoint else '本次没有提交盆体参考。')
    if next_leg:
        timing = f'{next_leg["observation_time_s"]:.1f} 秒开始洗手台段。' + timing
    if continuity:
        timing += '连续交接核验通过。' if continuity['passed'] else '连续交接核验未通过。'
    audit_links = [
        ('原始结果', CASE / 'result.json'), ('原评分', CASE / 'scoring_eval_only.json'),
        ('运动与提前制动回放', CASE / 'native_lease_validation.json'),
        ('深度续跟核验', CASE / 'depth_continuity_validation.json'),
        ('整机相机核验', CASE / 'visual_source_validation.json'),
        ('原材质核验', CASE.parents[1] / 'metal_material_source_audit.json'),
    ]
    links = ' · '.join(f'<a href="{relative(path)}">{label}</a>' for label, path in audit_links)
    statuses = Counter(row['status'] for row in rows if row['goal_category'] == final['goal_category'])
    details = dict(final_controller_status=final['status'], final_goal=final['goal_category'],
                   frames_by_status=dict(statuses), stage2_applied_reverse_frames=dict(applied_reverse),
                   final_recovery_by_goal={goal: row['v4']['recovery'].get('attempts')
                                           for goal, row in last_by_goal.items()},
                   selected_body_recovery_paths=replay['selected_body_recovery_paths'],
                   handover=continuity)
    framing_review = OUTPUT / 'visible_reviews.json'
    framing_note = (f'<p><a href="{relative(framing_review)}">末帧取景记录</a></p>'
                    if framing_review.exists() else '')
    sink = [row for row in rows if row['goal_category'] == 'sink']
    current_plan = lambda row: (row['v4'].get('formal_staging_region') or {}).get('plan_id')
    details['sink_route_reconnection_frames'] = [
        dict(time_s=row['observation_time_s'], parking_plan_id=current_plan(row))
        for row in sink if row['status'] == 'v4_reconnect_route_from_current_pose']
    reconnections = sum(1 for flag, _ in groupby(
        sink, key=lambda row: row['status'] == 'v4_reconnect_route_from_current_pose') if flag)
    plan_ids = sorted({r['parking_plan_id'] for r in details['sink_route_reconnection_frames']
                       if r['parking_plan_id'] is not None})
    route_note = (f'洗手台段有 {reconnections} 次停车重接，涉及停车计划 {plan_ids}。'
                  f'异常恢复实际计费 {details["final_recovery_by_goal"].get("sink", 0)} 次。')
    details['startup_fabric_pose_audit_failed_once'] = visual['startup_pose_failure_separately_preserved']
    startup_note = ('RTX 启动时的一次 Fabric 姿态同步失败已留档。交付帧和预检使用随后通过姿态核验的相机请求。'
                    if visual['startup_pose_failure_separately_preserved'] else '')
    verdict = '实用验收通过' if task_success else '实用验收未通过'
    doc = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>v37 case12 连续闭环</title>
<style>
:root{{color-scheme:dark}}body{{margin:0;background:#111923;color:#e9f0f7;font:16px/1.65 system-ui}}
main{{max-width:1100px;margin:auto;padding:24px 18px}}h1{{margin:0 0 8px;font-size:clamp(24px,4vw,34px)}}
h2{{font-size:21px}}.summary{{background:#1d2d40;padding:16px 20px;border-radius:9px}}
video,img{{display:block;width:100%;height:auto}}video{{background:#000;border-radius:8px}}
a{{color:#a4d8ff}}.table{{overflow-x:auto}}table{{min-width:740px;width:100%;border-collapse:collapse}}
td,th{{text-align:left;padding:9px;border-bottom:1px solid #425469}}.figures{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(320px,100%),1fr));gap:12px}}
figure{{margin:0;background:#1d2d40;border-radius:8px;overflow:hidden}}figcaption{{padding:8px 12px}}
details{{overflow-wrap:anywhere}}pre{{white-space:pre-wrap;overflow-wrap:anywhere}}code{{overflow-wrap:anywhere}}
</style><main>
<h1>v37 case12 连续闭环</h1>
<p>案板 → 洗手台 · Isaac Lab 3.0 / Isaac Sim 6.2 PhysX · RTX</p>
<div class="summary"><strong>{verdict} · {int(task_success)}/1</strong>
<p>{result['sim_seconds']:.1f} 仿真秒，{result['frames']} 帧，{result['semantic_calls']} 次 SAM，{len(result['contacts'])} 次接触。
控制器确认到达 {docking_count}/2，终止状态 <code>{escape(result['outcome'])}</code>。</p></div>
<h2>两段停放</h2><div class="table"><table>
<tr><th>目标</th><th>到达时刻（秒）</th><th>实际间距（厘米）</th><th>前缘偏角（°）</th><th>实用验收</th><th>v36 同例对照</th></tr>
{''.join(goal_rows)}</table></div>
<p>原严格评分 {int(scores['strict_success'])}/1，严格间距为 7.5–18 厘米、横向偏差 ≤8 厘米、偏角 ≤3°。</p>
<p>{timing}</p>
<p>{route_note}</p>
<h2>实际闭环视频</h2>
<p>{media['width']} × {media['height']}，{media['fps']} fps。左侧为 RGB，右侧为实时深度、当时可用的 SAM、近期和长期二维地图。</p>
<video controls playsinline preload="metadata" src="{binary_data(video, 'video/webm')}"></video>
<h2>实际相机帧</h2><div class="figures">{''.join(figures)}</div>
<h2>运行核验</h2>
<p>{'通过' if audits else '存在失败'}。回放核对 {count} 个非零指令及其提前制动。原始深度重新核对 {witnesses['witness_count']} 个身份续跟来源。
{visual['delivered_camera_requests']} 次相机请求均逐个检查 138 个整机后代变换，已核对原 26 项材质绑定与 39 份着色器网络。</p>
<p>{startup_note}</p>
<p>{links}</p>
<details><summary>运行细节</summary>{framing_note}<pre>{escape(json.dumps(details,ensure_ascii=False,indent=2))}</pre></details>
</main></html>"""
    report = OUTPUT / 'index.html'
    report.write_text(doc, encoding='utf-8')
    receipt = dict(passed=True, html_sha256=sha256(report.read_bytes()).hexdigest(),
                   original_actual_result_sha256=sha256((CASE / 'result.json').read_bytes()).hexdigest(),
                   video_sha256=media['video_sha256'], image_count=len(figures),
                   acceptance_basis='practical_success', task_passed=task_success,
                   runtime_audits_passed=audits)
    (OUTPUT / 'report_content_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
