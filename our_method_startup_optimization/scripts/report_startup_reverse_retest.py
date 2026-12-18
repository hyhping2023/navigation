"""Inspect physical recovery traces and embed the established five-panel videos."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import html
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rgbnav.evaluation import read_json, sha256, write_json, yaw
from scripts.build_r16_full_dashboard import render_case, validate_video
from scripts.embed_r16_test_report import data_uri


def rotation_replay(folder, manifest):
    from r16_tools.replay import restore
    from rgbnav.curvature_map import ArcChecker
    from rgbnav.startup_egress import StartupEgressChecker
    checks = []
    for number, case in enumerate(manifest['cases'], 1):
        diagnostic = folder / 'policy_outputs' / f'episode_{number:03d}_{case["task"]["target"]["name"]}'
        rows = [json.loads(s) for s in (diagnostic / 'predictions.jsonl').read_text().splitlines()]
        for row in rows:
            if row['reason'] != 'startup_reverse_fresh_scan_ready': continue
            grid, pose = restore(diagnostic, rows, row, manifest['adapter_config'])
            checker = StartupEgressChecker(grid, row['controller_state']['adaptive_startup']['egress_anchor_xy'])
            poses = np.tile(pose, (210, 1)); poses[:, 2] = np.linspace(-np.pi, np.pi, len(poses))
            passed = checker.batch_poses(poses, kind='turn')
            obstacle = ArcChecker(grid).batch_poses(poses, require_known=False, kind='turn')
            body = ArcChecker(grid).batch_poses(poses, margin=0., require_known=True, kind='turn')
            checks.append(dict(case_id=case['id'], time_s=row['time_s'], sampled_orientations=len(poses),
                all_rotation_orientations_passed=bool(passed.all()), passed_orientations=int(passed.sum()),
                ordinary_obstacle_clear_orientations=int(obstacle.sum()), known_body_orientations=int(body.sum()),
                pose=pose.tolist(), world_pose_used=False))
    result = dict(mode='posthoc C1-only replay including original source-ray certificates',
                  panorama_requirement_unchanged=True, checks=checks)
    write_json(folder / 'post_reverse_rotation_checks.json', result)
    return result


def inspect(folder, result, original):
    episode = folder / 'episodes' / result['id']
    observations = [json.loads(s) for s in (episode / 'observations.jsonl').read_text().splitlines()]
    states = np.load(episode / 'trajectory.npz', allow_pickle=False)['states']
    direction = np.column_stack((np.cos(yaw(states[:, 5:9])), np.sin(yaw(states[:, 5:9]))))
    signed_speed = (states[:, 9:11] * direction).sum(axis=1)
    reverse = signed_speed[:-1] < -.005
    distance = np.linalg.norm(np.diff(states[:, 2:4], axis=0), axis=1)
    events, previous, negative = [], None, []
    attempt_times = {}
    attempts = 0; estimated_reverse_distance = 0.; passed_panorama = False
    for row in observations:
        prediction = row['policy_prediction']; control = prediction.get('controller_state', {})
        survey = control.get('adaptive_startup', {}); recovery = survey.get('bounded_reverse', {})
        command = prediction.get('command_vw', [0., 0.])
        if survey.get('stage', '').startswith('reverse_'):
            attempt_times.setdefault(recovery['attempts'], []).append(row['time_s'])
        attempts = max(attempts, recovery.get('attempts', 0))
        estimated_reverse_distance = max(estimated_reverse_distance, recovery.get('distance_m', 0.))
        passed_panorama |= bool(survey.get('panorama_completed'))
        signature = (prediction['reason'], survey.get('stage'), recovery.get('attempts'), prediction.get('failure'))
        if signature != previous:
            events.append(dict(time_s=row['time_s'], reason=prediction['reason'],
                startup_stage=survey.get('stage'), reverse_attempts=recovery.get('attempts', 0),
                command_vw=command, failure=prediction.get('failure'),
                egress_distance_m=survey.get('egress_distance_m'), reverse=recovery))
        previous = signature
        if command[0] < -1e-9:
            negative.append(dict(time_s=row['time_s'], command_vw=command,
                authorized=control.get('bounded_startup_reverse_authorized', False),
                phase=control.get('task_stage', {}).get('index'),
                full_braking_passed=control.get('final_command_gate', {}).get('passed', False),
                margin_m=control.get('local_control_margin_m')))
    assert all(r['authorized'] and r['phase'] == 1 and r['full_braking_passed']
               and -.06 - 1e-9 <= r['command_vw'][0] < 0. and r['command_vw'][1] == 0. for r in negative)
    assert attempts <= 2 and estimated_reverse_distance <= .20 + .003
    per_attempt = []
    for number, times in sorted(attempt_times.items()):
        selected = (states[:-1, 1] >= min(times)) & (states[:-1, 1] <= max(times) + .1) & reverse
        per_attempt.append(dict(attempt=number, first_time_s=min(times), last_time_s=max(times),
                                physical_reverse_path_m=float(distance[selected].sum())))
    return dict(id=result['id'], target=result['target_category'],
        baseline_outcome=original['outcome'], outcome=result['outcome'],
        baseline_practical_outcome=original['practical_outcome'], practical_outcome=result['practical_outcome'],
        baseline_duration_sim_s=original['duration_sim_s'], duration_sim_s=result['duration_sim_s'],
        reverse_attempts=attempts, reverse_command_observations=len(negative),
        reverse_attempt_details=per_attempt,
        estimated_reverse_distance_m=estimated_reverse_distance,
        physical_reverse_path_m=float(distance[reverse].sum()),
        minimum_physical_body_speed_m_s=float(signed_speed.min()),
        minimum_applied_v_m_s=float(states[:, 19].min()),
        all_negative_commands_stage_one_authorized_and_full_braking_checked=True,
        negative_commands=negative, full_panorama_completed=passed_panorama,
        fresh_scan_completions=sum(e['reason']=='startup_reverse_fresh_scan_ready' for e in events),
        collision=bool(result['obstacle_contacts'] or result['obstacle_overlap_paths']),
        events=events)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', type=Path, required=True)
    parser.add_argument('--disabled-control', type=Path)
    args = parser.parse_args(); folder = args.evaluation.resolve()
    manifest = read_json(folder / 'manifest.json'); scores = read_json(folder / 'full_test_analysis.json')
    baseline = Path(manifest['baseline_evaluation']); old = read_json(baseline / 'full_test_analysis.json')
    old_by_id = {r['id']: r for r in old['results']}
    preflight = read_json(folder / 'preflight.json')
    for name, digest in preflight['baseline_protected_sha256'].items():
        assert sha256(baseline / name) == digest
    for name, digest in manifest['evaluation_source_sha256'].items():
        assert sha256(ROOT / name) == digest
    results = [inspect(folder, r, old_by_id[r['id']]) for r in scores['results']]
    rotations = rotation_replay(folder, manifest)
    analysis = dict(scope=manifest['scope'], config=manifest['adapter_config']['startup_reverse_reobserve'],
        cases=len(results), strict_successes=scores['strict_successes'],
        practical_successes=scores['practical_successes'], collisions=scores['collisions'],
        baseline_original_report_and_scores_unchanged=True, post_reverse_rotation_checks=rotations, results=results)
    control = None
    if args.disabled_control:
        from scripts.compare_startup_reverse_control import compare
        control_folder = args.disabled_control.resolve()
        control_manifest = read_json(control_folder / 'manifest.json')
        assert not control_manifest['adapter_config'].get('startup_reverse_reobserve', {}).get('enabled')
        control_scores = read_json(control_folder / 'full_test_analysis.json')
        assert len(control_scores['results']) == 1 and control_scores['completed_episodes'] == 1
        control_result = control_scores['results'][0]
        match = next(r for r in scores['results'] if r['id'] == control_result['id'])
        current_trace = np.load(folder / 'episodes' / match['id'] / 'trajectory.npz')['states']
        control_trace = np.load(control_folder / 'episodes' / match['id'] / 'trajectory.npz')['states']
        identical = current_trace.shape == control_trace.shape and np.array_equal(current_trace, control_trace)
        control = dict(evaluation=str(control_folder), result=control_result,
            original_result=old_by_id[match['id']], reverse_enabled_result=match,
            physical_trajectory_identical_to_reverse_enabled=identical,
            scope='One additional already observed original-start control, not an independent new task')
        control['trace_comparison'] = compare(folder, control_folder)
        analysis['reverse_disabled_control'] = control
    write_json(folder / 'startup_reverse_analysis.json', analysis)
    with ProcessPoolExecutor(max_workers=3) as pool:
        receipts = list(pool.map(render_case, [str(folder)] * len(results), range(1, len(results) + 1)))
    validations = [validate_video(folder, receipt, result)
                   for receipt, result in zip(receipts, scores['results'])]
    write_json(folder / 'dashboard_validation.json', dict(passed=True, videos=validations))
    page = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<title>第一阶段有界倒车：原起点开发复测</title><style>'
        'body{font:16px system-ui;color:#182232;line-height:1.65;margin:auto;padding:24px;max-width:1320px}'
        'video{display:block;width:100%;height:auto;aspect-ratio:80/33;background:#101722}'
        'article{margin:28px 0;padding:16px;border:1px solid #cdd8e4;border-radius:8px}'
        'table{border-collapse:collapse;width:100%}td,th{padding:8px;border-bottom:1px solid #ccd;text-align:left}'
        '.scroll{overflow:auto}a{color:#1465ad}h1{font-size:26px}h2{font-size:21px}'
        '</style><h1>第一阶段有界倒车：原起点开发复测</h1>',
        f'<p>完成 {len(results)}/{len(results)}；严格成功 {scores["strict_successes"]}/{len(results)}；'
        f'实用成功 {scores["practical_successes"]}/{len(results)}；碰撞 {scores["collisions"]}/{len(results)}。</p>',
        '<p>流程：零速制动并等待执行器估计停稳 0.3 秒 → 沿实际走过且当前 C1 检查仍通过的来路，以不超过 0.06 m/s '
        '倒退约 5–10 cm → 停车采集至少三帧新扫描、观察至少 0.4 秒 → 重新选择完整旋转位置。'
        '最多两次、累计倒车不超过 20 cm，仍计入原起步 60 cm 行程、45 cm 半径及 30 秒预算。'
        '普通障碍余量、接收端租约和完整刹停检查保留；倒车权限仅限第一阶段。完整环视仍是交接条件。</p>',
        '<p>以下为已查看案例的开发回归，不能作为全新留出集。原起点、120 秒上限和评分协议保持一致：'
        '严格 8 cm／0.12 rad，实用 20 cm／0.30 rad，均要求自主停稳、目标可见、无碰撞且无策略失败。'
        '同步推理暂停仿真物理；轨迹真值和专家终点仅用于事后评测与视频轨迹面板。</p>',
        '<p>视频延用五画面：RGB＋目标掩码、C1 扫描、占据及规划地图、语义图、实际与参考轨迹。'
        '全部视频已嵌入，可将此 HTML 单文件复制后离线播放。</p>',
        f'<p><a download="startup_reverse_analysis.json" href="{data_uri(folder/"startup_reverse_analysis.json","application/json")}">下载逐次恢复分析</a> · '
        f'<a download="manifest.json" href="{data_uri(folder/"manifest.json","application/json")}">下载冻结协议</a></p>',
        '<div class="scroll"><table><thead><tr><th>案例</th><th>原结果 → 新结果</th><th>倒车次数</th>'
        '<th>物理倒车距离</th><th>完整环视</th></tr></thead><tbody>']
    for r in results:
        key = html.escape(r['id'])
        page.append(f'<tr><td><a href="#video-{key}">{key} · {r["target"]}</a></td>'
            f'<td>{r["baseline_outcome"]} → {r["outcome"]}</td><td>{r["reverse_attempts"]}</td>'
            f'<td>{100*r["physical_reverse_path_m"]:.1f} cm</td>'
            f'<td>{"完成" if r["full_panorama_completed"] else "未完成"}</td></tr>')
    page.append('</tbody></table></div>')
    if control:
        r = control['result']; current = control['reverse_enabled_result']; original = control['original_result']
        page.append('<h2>009 正常导航对照与关闭倒车复测</h2>'
                    '<p>009在本轮未发出任何倒车指令。本轮严格结果与原批次不同，因此保留失败计分，'
                    '并额外从原起点执行一次关闭倒车的对照；不把这次重复执行计为独立新任务。</p>'
                    '<div class="scroll"><table><tr><th>分支</th><th>严格结果</th><th>实用结果</th>'
                    '<th>位置误差 cm</th><th>朝向误差 rad</th></tr>')
        for name, row in [('原24例批次', original), ('本轮倒车开启', current), ('本轮倒车关闭', r)]:
            page.append(f'<tr><td>{name}</td><td>{row["outcome"]}</td><td>{row["practical_outcome"]}</td>'
                        f'<td>{100*row["position_error_m"]:.3f}</td><td>{row["heading_error_rad"]:.4f}</td></tr>')
        page.append('</table></div>')
        page.append('<p>开启／关闭两次的完整物理轨迹：' +
                    ('逐元素相同。' if control['physical_trajectory_identical_to_reverse_enabled'] else '存在差异。') +
                    '原批次与本轮在6.2秒的目标观测状态已不同，第一次指令差异出现在第二阶段12.1秒。'
                    '这些运行存在异步感知接收与规划时序差异，不能只据一次开关对照宣称因果或无回归。</p>')
    if rotations['checks']:
        page.append('<h2>倒车重观测后，整圈旋转仍受什么限制</h2><p>对每个停车新扫描重放原C1地图与来源射线，'
                    '采样210个车体朝向；占据障碍余量检查通过，并不等于未知车体扫掠已获得自由空间证明。</p>'
                    '<div class="scroll"><table><tr><th>案例／时间</th><th>完整起步检查</th>'
                    '<th>已知障碍余量检查</th><th>车体已知自由检查</th></tr>')
        for r in rotations['checks']:
            page.append(f'<tr><td>{r["case_id"]}／{r["time_s"]:.1f}s</td>'
                        f'<td>{r["passed_orientations"]}/210</td>'
                        f'<td>{r["ordinary_obstacle_clear_orientations"]}/210</td>'
                        f'<td>{r["known_body_orientations"]}/210</td></tr>')
        page.append('</table></div><p>这是事后安全查询，不是额外物理执行，也未据此放宽旋转或交接条件。</p>')
    media = []
    def video_card(source, key, title, frames, duration, prefix=''):
        receipt = read_json(source / 'episodes' / key / 'dashboard_receipt.json')
        video = source / receipt['dashboard']; poster = source / 'episodes' / key / 'dashboard_preview.jpg'
        tag_id = (prefix or ('baseline-' if source == baseline else '')) + key
        page.extend([f'<article id="video-{tag_id}"><h2>{html.escape(title)}</h2>',
            f'<video data-case-id="{tag_id}" controls playsinline preload="none" '
            f'poster="{data_uri(poster,"image/jpeg")}" src="{data_uri(video,"video/mp4")}"></video>'])
        media.append(dict(id=tag_id, frames=frames, duration_s=frames/10,
                          source=str(video), sha256=sha256(video), width=1280, height=528))
    for r, score in zip(results, scores['results']):
        video_card(folder, r['id'], f'{r["id"]} · {r["target"]} · 新版本', score['frames'], score['duration_sim_s'])
        page.append('<details><summary>阶段切换与恢复时间线</summary><div class="scroll"><table>'
                    '<tr><th>仿真秒</th><th>状态</th><th>原因</th><th>指令 v / w</th></tr>')
        for event in r['events']:
            page.append(f'<tr><td>{event["time_s"]:.1f}</td><td>{event["startup_stage"]}</td>'
                        f'<td>{html.escape(event["reason"])}</td><td>{event["command_vw"]}</td></tr>')
        page.append('</table></div></details></article>')
    key = 'task_000049_a00'
    if key in old_by_id and any(r['id'] == key for r in results):
        score = old_by_id[key]
        video_card(baseline, key, '049 原版本对照：前向补扫后 initial_scan_blocked', score['frames'], score['duration_sim_s'])
        page.append('</article>')
    if control:
        source = Path(control['evaluation']); r = control['result']
        receipt = render_case(str(source), 1)
        validations.append(validate_video(source, receipt, r))
        video_card(source, r['id'], '009 关闭倒车的原起点对照', r['frames'], r['duration_sim_s'], prefix='disabled-')
        page.append('</article>')
    page.append('</html>')
    prior = folder / 'index.html'
    if prior.exists() and not (folder / 'index_before_composites.html').exists():
        shutil.copy2(prior, folder / 'index_before_composites.html')
    if control and prior.exists() and not (folder / 'index_before_disabled_control.html').exists():
        shutil.copy2(prior, folder / 'index_before_disabled_control.html')
    prior.write_text(''.join(page))
    write_json(folder / 'embedded_media_validation.json', dict(video_size=[1280,528],
        videos=media, embedded_videos=len(media), report_sha256=sha256(prior), report_bytes=prior.stat().st_size))
    write_json(folder / 'dashboard_validation.json', dict(passed=True, videos=validations))
    for name, digest in preflight['baseline_protected_sha256'].items():
        assert sha256(baseline / name) == digest
    print(json.dumps(dict(report=str(prior), embedded_videos=len(media), bytes=prior.stat().st_size,
        results=[{k:r[k] for k in ['id','outcome','reverse_attempts','physical_reverse_path_m','full_panorama_completed']}
                 for r in results]), ensure_ascii=False))


if __name__ == '__main__': main()
