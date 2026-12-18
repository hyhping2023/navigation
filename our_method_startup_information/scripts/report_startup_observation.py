"""Embed map-selection decisions and the established synchronized C1 videos."""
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
from rgbnav.evaluation import read_json, sha256, write_json
from scripts.build_r16_full_dashboard import render_case, validate_video
from scripts.embed_r16_test_report import data_uri


def braking_analysis(folder, manifest):
    from r16_tools.replay import restore
    from rgbnav.curvature_map import ArcChecker, advance
    from rgbnav.motion_lease import discrete_motion_commands, leased_motion_safe
    from rgbnav.startup_egress import StartupEgressChecker
    records = []
    for number, case in enumerate(manifest['cases'], 1):
        diagnostic = folder / 'policy_outputs' / f'episode_{number:03d}_{case["task"]["target"]["name"]}'
        rows = [json.loads(s) for s in (diagnostic / 'predictions.jsonl').read_text().splitlines()]
        for row in rows:
            if (row.get('failure') != 'practical_braking_blocked' or
                    row.get('controller_state',{}).get('task_stage',{}).get('index') != 1): continue
            grid, pose = restore(diagnostic, rows, row, manifest['adapter_config'])
            state = row['controller_state']; startup = state['adaptive_startup']
            strict = StartupEgressChecker(grid, startup['egress_anchor_xy'])
            ordinary = ArcChecker(grid); previous = state['safety_previous_velocity_vw']
            sequence = discrete_motion_commands(manifest['adapter_config']['execution'], previous, [0., 0.],
                manifest['adapter_config']['execution']['command_lease_s'] +
                1. / manifest['adapter_config']['execution']['control_hz'])
            q = pose.copy(); poses = [q.copy()]
            for command in sequence:
                q = advance(q, command, 1. / manifest['adapter_config']['execution']['control_hz'])
                poses.append(q.copy())
            records.append(dict(id=case['id'], time_s=row['time_s'], pose=pose.tolist(),
                previous_velocity_vw=previous, current_pose_passed=bool(strict.batch_poses([pose]).all()),
                strict_braking_passed=bool(leased_motion_safe(strict, pose, previous, [0., 0.])),
                ordinary_obstacle_risk_braking_passed=bool(leased_motion_safe(ordinary, pose, previous, [0., 0.])),
                full_braking_known_body_passed=bool(ordinary.batch_poses(poses, margin=0., require_known=True).all()),
                modeled_braking_angle_rad=float(np.abs(sequence[:, 1]).sum() /
                    manifest['adapter_config']['execution']['control_hz']),
                gate_not_relaxed=True, mode='posthoc original C1 map/source-ray replay, no world pose used'))
            break
    write_json(folder / 'braking_failure_replay.json', dict(records=records,
        mode='posthoc safety decomposition only; no extra physical execution'))
    return records


def inspect(folder, result):
    episode = folder / 'episodes' / result['id']
    observations = [json.loads(s) for s in (episode / 'observations.jsonl').read_text().splitlines()]
    events = []; decisions = []; negative = []; last_signature = None; last_action = None
    maximum = dict(turn_actions=0, translation_actions=0, reverse_actions=0)
    initial_safe = None; panorama_started = completed = None
    for row in observations:
        p = row['policy_prediction']; c = p.get('controller_state', {})
        survey = c.get('adaptive_startup', {}); active = survey.get('active_observation', {})
        initial_safe = active.get('initial_rotation_safe', initial_safe)
        for key in maximum: maximum[key] = max(maximum[key], active.get(key, 0))
        if p['reason'] == 'initial_panorama' and panorama_started is None: panorama_started = row['time_s']
        if survey.get('panorama_completed') and completed is None: completed = row['time_s']
        action = active.get('action_id')
        signature = (p['reason'], survey.get('stage'), action, p.get('failure'))
        if signature != last_signature:
            events.append(dict(time_s=row['time_s'], reason=p['reason'], stage=survey.get('stage'),
                action_id=action, command_vw=p.get('command_vw', [0., 0.]), failure=p.get('failure')))
        last_signature = signature
        if action != last_action and active.get('last_decision'):
            decisions.append(dict(active['last_decision'], observation_time_s=row['time_s'], action_id=action))
        last_action = action
        if p.get('command_vw', [0., 0.])[0] < -1e-9:
            assert c.get('bounded_startup_reverse_authorized') and c['task_stage']['index'] == 1
            assert c['final_command_gate']['passed'] and p['command_vw'][0] >= -.06 - 1e-9
            if p['reason']=='startup_escape_route':assert abs(p['command_vw'][1])<=.30+1e-9
            else:assert p['command_vw'][1] == 0.
            negative.append(dict(time_s=row['time_s'], command_vw=p['command_vw']))
    if initial_safe is True:
        assert not any(maximum.values()) and not negative
    assert maximum['turn_actions'] <= 6 and maximum['translation_actions'] <= 4 and maximum['reverse_actions'] <= 2
    return dict(id=result['id'], target=result['target_category'], strict_outcome=result['outcome'],
        practical_outcome=result['practical_outcome'], initial_full_rotation_safe=initial_safe,
        first_panorama_command_s=panorama_started, complete_panorama_handover_s=completed,
        complete_panorama_handover=completed is not None, **maximum,
        negative_command_observations=len(negative), negative_commands=negative,
        all_negative_commands_stage_one_owned_and_full_braking_checked=True,
        events=events, decisions=decisions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', type=Path, required=True)
    args = parser.parse_args(); folder = args.evaluation.resolve()
    manifest = read_json(folder / 'manifest.json'); scores = read_json(folder / 'full_test_analysis.json')
    previous = ROOT / 'outputs/startup_reverse_regression_20261027_v1'
    baseline = Path(manifest['baseline_evaluation'])
    for name, digest in manifest['evaluation_source_sha256'].items(): assert sha256(ROOT / name) == digest
    protection = read_json(folder / 'prior_startup_evidence_sha256.json')
    for name, digest in protection['sha256'].items(): assert sha256(Path(protection['evaluation']) / name) == digest
    results = [inspect(folder, row) for row in scores['results']]
    brakes = braking_analysis(folder, manifest)
    analysis = dict(scope=manifest['scope'], new_physical_executions=len(results),
        distinct_already_observed_initial_states=len(results), results=results,
        first_stage_full_panorama_handovers=sum(r['complete_panorama_handover'] for r in results),
        strict_successes=scores['strict_successes'], practical_successes=scores['practical_successes'],
        collisions=scores['collisions'], original_scores_and_previous_startup_reports_unchanged=True,
        map_free_space_not_modified_by_information_prediction=True)
    analysis['braking_failure_replay'] = brakes
    engineering = read_json(folder / 'engineering_iteration_v1.json') if (folder / 'engineering_iteration_v1.json').exists() else None
    analysis['engineering_iteration_v1'] = engineering
    certified = (read_json(folder / 'certified_start_branch_replay.json')
                 if (folder / 'certified_start_branch_replay.json').exists() else None)
    analysis['certified_start_offline_branch_replay'] = certified
    write_json(folder / 'startup_observation_analysis.json', analysis)
    with ProcessPoolExecutor(max_workers=3) as pool:
        receipts = list(pool.map(render_case, [str(folder)] * len(results), range(1, len(results) + 1)))
    validation = [validate_video(folder, receipt, result) for receipt, result in zip(receipts, scores['results'])]
    write_json(folder / 'dashboard_validation.json', dict(passed=True, videos=validation))
    page = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>起点地图选向与小角度补扫</title><style>'
        'body{max-width:1320px;margin:auto;padding:24px;font:16px system-ui;line-height:1.65;color:#172334}'
        'video{display:block;width:100%;aspect-ratio:80/33;background:#101722}h1{font-size:26px}h2{font-size:21px}'
        'article{margin:28px 0;padding:16px;border:1px solid #cdd8e4;border-radius:8px}'
        'table{border-collapse:collapse;width:100%}td,th{padding:8px;border-bottom:1px solid #ccd;text-align:left}'
        '.scroll{overflow:auto}a{color:#1465ad}details{margin:14px 0}</style>'
        '<h1>起点地图选向与小角度补扫</h1>',
        f'<p>第一阶段完整环视并交接 {analysis["first_stage_full_panorama_handovers"]}/{len(results)}；'
        f'严格成功 {scores["strict_successes"]}/{len(results)}；实用成功 {scores["practical_successes"]}/{len(results)}；'
        f'碰撞 {scores["collisions"]}/{len(results)}。</p>',
        '<p>仅在初始C1地图不能认证完整安全环视时启用：零速制动 → 尝试通过当前前缀和完整刹停检查的小角度左右补扫 '
        '→ 停稳采集新C1帧 → 同时比较前进／后退的已知自由扫掠、端点旋转空间与预期补扫收益 '
        '→ 执行短程安全移动并重新观测 → 开始独立、逐帧认证的完整环视。</p>',
        '<p>起点已经满足安全环视时直接环视，不执行这组恢复动作。后退不再要求先走出一段来路；'
        '当前地图必须已经认证后退车体扫掠及刹停。小角度补扫只要求当次短前缀安全，无需预先认证整圈，'
        '也不计入之后的完整环视。预测补扫收益只用于候选排序，不得把未知格写成自由格。</p>',
        '<p>补扫后若未来整圈仍含未知区域，可在原有整圈障碍／风险检查通过、且当前短转动前缀获严格刹停许可时，'
        '尝试逐段环视。下一小段车体若未获当前C1已知自由证明就停车，绝不沿未知车体区域转过去。'
        '低速环视按新探索到的细角度更新进展，原地来回摆动不能刷新停滞计时；停滞后必须重新按地图选择平移，'
        '不在同一位置反复重试两侧。最终交接仍要求真实完成整圈、覆盖至少11/12方向箱，并通过原导航空间检查。</p>',
        '<p>小角度目标为起步站点朝向左右各约10.3°，速度不超过0.30 rad/s；最多6次补扫、累计角行程1.6 rad。'
        '前进候选5／10／15 cm、后退6／10 cm，前后方向放在同一次地图评估中；最多4次平移、2次倒退、累计倒退20 cm。'
        '前进限0.08 m/s、后退限0.06 m/s。原障碍余量、未知车体限制、指令租约、全部提前刹停检查，'
        '以及30秒起步、60 cm总行程、45 cm半径预算均保持。这里的停车等待依据原执行器估计，非实测持续停稳保证。</p>',
        '<p>起步平移预算只在平移动作及其刹停尾段更新；静止或原地转动时的ICP平移抖动不计作平移。'
        '完整物理路程仍另行保存在原始轨迹与评分文件，不会据此改写。</p>',
        '<p>从原起点执行完整120秒上限导航；严格8 cm／0.12 rad、实用20 cm／0.30 rad，均要求自主停稳、可见、无碰撞及无策略失败。'
        '属于同厨房已查看案例的开发回归，不能视为新留出集。同步推理暂停物理，不代表实机墙钟实时控制。'
        '所有视频同步呈现RGB与目标掩码、C1雷达、占据和规划地图、语义图、实际与参考轨迹；'
        '轨迹真值仅用于事后展示。视频已内嵌，复制本HTML即可离线播放。</p>',
        f'<p><a download="startup_observation_analysis.json" href="{data_uri(folder/"startup_observation_analysis.json","application/json")}">下载分析与逐次地图决策</a> · '
        f'<a download="manifest.json" href="{data_uri(folder/"manifest.json","application/json")}">下载冻结协议</a></p>',
        '<div class="scroll"><table><tr><th>案例</th><th>起点可环视</th><th>小角度补扫／平移／倒退</th>'
        '<th>开始完整环视</th><th>完整环视交接</th><th>严格／实用结果</th></tr>']
    for r in results:
        start = '未开始' if r['first_panorama_command_s'] is None else f'{r["first_panorama_command_s"]:.1f}s'
        end = '未交接' if r['complete_panorama_handover_s'] is None else f'{r["complete_panorama_handover_s"]:.1f}s'
        page.append(f'<tr><td><a href="#video-{r["id"]}">{r["id"]} · {r["target"]}</a></td>'
            f'<td>{"是" if r["initial_full_rotation_safe"] else "否"}</td>'
            f'<td>{r["turn_actions"]}／{r["translation_actions"]}／{r["reverse_actions"]}</td>'
            f'<td>{start}</td><td>{end}</td><td>{r["strict_outcome"]}／{r["practical_outcome"]}</td></tr>')
    page.append('</table></div>')
    if certified:
        page.append('<p>本轮四个初始观测地图均未通过整圈预检，009也进行了两次原地补扫，不能把它说成未触发恢复。'
                    '另以009在16.4秒已经取得完整自由空间证据的原C1地图作只读分支回放：'
                    '第一条指令直接为 initial_panorama、额外恢复动作0。该回放只是“已有安全地图直接环视”的条件检查，'
                    '不是一次新的原起点成功，也没有把16.4秒的地图提前给原任务。</p>')
    if brakes:
        page.append('<h2>仍未解决的制动认证失败</h2>'
            '<p>以下对停止前的原始C1地图与来源射线作事后重放。当前位置通过，不代表带有残余角速度的刹停扫掠也能通过。'
            '普通障碍／风险检查通过而严格已知车体检查不通过时，限制来自刹停扫掠缺乏已知自由证据；'
            '没有把未知格改写为自由格，也没有将这些任务记为成功。</p>'
            '<div class="scroll"><table><tr><th>案例／仿真秒</th><th>当前位置</th><th>严格刹停</th>'
            '<th>普通障碍／风险刹停</th><th>刹停车体已知自由</th><th>模型剩余刹停角</th></tr>')
        for r in brakes:
            yes = lambda value: '通过' if value else '未通过'
            page.append(f'<tr><td>{r["id"]}／{r["time_s"]:.1f}s</td>'
                f'<td>{yes(r["current_pose_passed"])}</td><td>{yes(r["strict_braking_passed"])}</td>'
                f'<td>{yes(r["ordinary_obstacle_risk_braking_passed"])}</td>'
                f'<td>{yes(r["full_braking_known_body_passed"])}</td>'
                f'<td>{np.degrees(r["modeled_braking_angle_rad"]):.3f}°</td></tr>')
        page.append('</table></div>')
    if engineering:
        page.append('<details><summary>首轮工程问题与保留的执行记录</summary>'
            '<p>v1误将原地转动与静止的定位抖动计入平移预算；049因此提前耗尽60 cm预算。'
            '三个已完成案例的失败结果均保留，009中止并保持未计分。修正预算计费、加入严格前缀逐段环视后，'
            '另建v2目录冻结四例复测。v1与v2合计7次完成执行、1次未计分中止，复用4个既有初始状态，'
            '不能视为8个独立新任务，也不从同一源码重复抽取最优结果。</p>'
            '<div class="scroll"><table><tr><th>v1案例</th><th>保留原结果</th><th>仿真时间 s</th></tr>')
        for r in engineering['committed_results']:
            page.append(f'<tr><td>{r["id"]}</td><td>{r["outcome"]}</td><td>{r["duration_sim_s"]:.1f}</td></tr>')
        page.append(f'</table></div><p>009中止时已保存 {engineering["normal009_partial_observations"]} 帧，'
                    f'末帧 {engineering["normal009_partial_last_time_s"]:.1f}s；不填补缺失终态或补记成功。</p></details>')
    media = []
    def video(source, key, title, prefix=''):
        receipt = read_json(source / 'episodes' / key / 'dashboard_receipt.json')
        file = source / receipt['dashboard']; poster = source / 'episodes' / key / 'dashboard_preview.jpg'
        tag = prefix + key
        page.extend([f'<article id="video-{tag}"><h2>{html.escape(title)}</h2>',
            f'<video data-case-id="{tag}" controls playsinline preload="none" poster="{data_uri(poster,"image/jpeg")}" '
            f'src="{data_uri(file,"video/mp4")}"></video>'])
        media.append(dict(id=tag, frames=receipt['frames'], duration_s=receipt['frames']/10,
                          width=1280, height=528, source=str(file), sha256=sha256(file)))
    for r in results:
        video(folder, r['id'], f'{r["id"]} · {r["target"]} · 地图选向与左右补扫')
        page.append('<details><summary>逐次地图选向依据</summary>')
        for decision in r['decisions']:
            page.append(f'<p>{decision["time_s"]:.1f}s，选择：{html.escape(str(decision["chosen"]))}</p>'
                        '<div class="scroll"><table><tr><th>候选动作</th><th>当前检查</th><th>旋转空间已知比例</th>'
                        '<th>预期补扫面积 m²</th><th>拒绝原因</th></tr>')
            for c in decision['candidates']:
                label = (f'左右补扫 {np.degrees(c["angle_rad"]):+.1f}°' if c['kind'] == 'peek' else
                         f'{"前进" if c["distance_m"]>0 else "后退"} {100*abs(c["distance_m"]):.0f}cm')
                safe = c.get('safe', c.get('safe_prefix', False))
                coverage = '-' if 'rotation_fraction' not in c else f'{100*c["rotation_fraction"]:.0f}%'
                gain = '-' if 'predicted_unknown_visible_m2' not in c else f'{c["predicted_unknown_visible_m2"]:.4f}'
                page.append(f'<tr><td>{label}</td><td>{"通过" if safe else "未通过"}</td><td>{coverage}</td>'
                            f'<td>{gain}</td><td>{html.escape(c.get("rejection",""))}</td></tr>')
            page.append('</table></div>')
        page.append('</details><details><summary>动作与阶段时间线</summary><div class="scroll"><table>'
                    '<tr><th>仿真秒</th><th>阶段</th><th>动作原因</th><th>v / w</th></tr>')
        for e in r['events']:
            page.append(f'<tr><td>{e["time_s"]:.1f}</td><td>{e["stage"]}</td>'
                        f'<td>{html.escape(e["reason"])}</td><td>{e["command_vw"]}</td></tr>')
        page.append('</table></div></details></article>')
    key = 'task_000049_a00'
    if any(r['id'] == key for r in results):
        video(previous, key, '049 上一版：先前向补扫，再沿来路倒退', 'previous-')
        page.append('</article>')
        video(baseline, key, '049 原R16：前向补扫后起步失败', 'baseline-')
        page.append('</article>')
    page.append('</html>')
    index = folder / 'index.html'
    if index.exists() and not (folder / 'index_before_composites.html').exists():
        shutil.copy2(index, folder / 'index_before_composites.html')
    index.write_text(''.join(page))
    write_json(folder / 'embedded_media_validation.json', dict(embedded_videos=len(media), videos=media,
        video_size=[1280,528], report_sha256=sha256(index), report_bytes=index.stat().st_size))
    for name, digest in protection['sha256'].items(): assert sha256(previous / name) == digest
    print(json.dumps(dict(report=str(index), embedded_videos=len(media),
        stage_one_handovers=analysis['first_stage_full_panorama_handovers'],
        results=[{k:r[k] for k in ['id','strict_outcome','initial_full_rotation_safe','turn_actions',
                                  'translation_actions','reverse_actions','complete_panorama_handover_s']} for r in results]),
        ensure_ascii=False))


if __name__ == '__main__': main()
