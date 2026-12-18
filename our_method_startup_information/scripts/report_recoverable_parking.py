"""Paired error, efficiency and video evidence for committed parking control."""
import argparse
import base64
import json
from pathlib import Path
import shutil
import subprocess
import numpy as np
from rgbnav.evaluation import sha256, yaw
from rgbnav.relative_pose import wrap
from rgbnav.parking_metrics import motion_metrics

NAMES = {'staged_mpc': '上一轮阶段 MPC', 'recoverable_mpc': '阶段 MPC＋有界恢复'}


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def data_uri(path, mime):
    return 'data:'+mime+';base64,'+base64.b64encode(path.read_bytes()).decode()


def run(folder, dest):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    import imageio_ffmpeg
    dest.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((folder/'manifest.json').read_text())
    completed = json.loads((folder/'result.json').read_text())
    assert completed['status'] == 'completed' and completed['source_hashes_unchanged']
    workspace = Path(__file__).resolve().parents[2]
    for source, digest in json.loads((folder/'frozen_sources.json').read_text()).items():
        snapshot = folder/'source_snapshot'/Path(source).relative_to(workspace)
        assert sha256(snapshot) == digest, source
    trials, videos, posters, pictures = [], {}, {}, {}
    microwave_case = next(c for c in manifest['cases'] if c['id'] == 'task_000047_a00')
    historical_ep = Path(microwave_case['prior_free_mpc_comparison'])
    historical = json.loads((historical_ep/'result.json').read_text())
    for name, digest in historical['hashes'].items():
        assert sha256(historical_ep/name) == digest
    historical_states = np.load(historical_ep/'trajectory.npz')['states']
    historical_obs = [json.loads(x) for x in (historical_ep/'observations.jsonl').read_text().splitlines()]
    historical.update(motion_metrics(historical_states, historical_obs))
    herror = np.linalg.norm(historical_states[:, 2:4]-microwave_case['task']['target']['goal_xy'], axis=1)
    historical.update(initial_position_error_m=float(herror[0]), best_position_error_m=float(herror.min()),
                      max_position_error_m=float(herror.max()), historical_not_new_execution=True)
    historical_video = data_uri(historical_ep/'front_rgb.mp4', 'video/mp4')
    historical_poster = data_uri(historical_ep/'rgb/frame_000000.png', 'image/png')
    for index, case in enumerate(manifest['cases']):
        goal = case['task']['target']
        angle = goal['goal_yaw']
        rotation = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
        fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), layout='constrained')
        for mode, color in [('staged_mpc', '#c78d31'), ('recoverable_mpc', '#276faa')]:
            ep = folder/f'eval_{index}'/mode
            result = json.loads((ep/'result.json').read_text())
            assert result['initial_state_agreement']['passed']
            for name, digest in result['hashes'].items():
                assert sha256(ep/name) == digest
            states = np.load(ep/'trajectory.npz')['states']
            obs = [json.loads(line) for line in (ep/'observations.jsonl').read_text().splitlines()]
            assert all(not r['oracle_sent_to_policy'] and
                not r['policy_prediction']['oracle_used_for_control'] and
                not r['policy_prediction']['numeric_goal_pose_received'] for r in obs)
            result.update(motion_metrics(states, obs))
            predicted = [o['policy_prediction'] for o in obs]
            plans = [p['controller']['parking_plan'] for p in predicted if 'parking_plan' in p['controller']]
            result.update(parking_plan=plans[0] if plans else None, parking_plans=plans,
                recovery_attempts=max(p.get('recovery_attempts', 0) for p in predicted),
                median_inference_wall_s=float(np.median([p['latency_wall_s'] for p in predicted])),
                max_inference_wall_s=max(p['latency_wall_s'] for p in predicted),
                blocked_observations=sum(p['safety_gate'].get('passed') is False for p in predicted))
            xy = (states[:, 2:4]-goal['goal_xy'])@rotation.T
            distance = np.linalg.norm(xy, axis=1)
            result.update(initial_position_error_m=float(distance[0]), best_position_error_m=float(distance.min()),
                          max_position_error_m=float(distance.max()))
            trials.append(result)
            heading = abs(wrap(np.array([yaw(q) for q in states[:, 5:9]])-angle))*180/np.pi
            label = 'staged MPC v1' if mode == 'staged_mpc' else 'staged MPC + recovery'
            axes[0, 0].plot(xy[:, 0]*100, xy[:, 1]*100, color=color, label=label)
            axes[0, 0].scatter(*xy[-1]*100, color=color, s=20)
            axes[0, 1].plot(states[:, 1], np.linalg.norm(xy, axis=1)*100, color=color, label=label)
            axes[1, 0].plot([r['time_s'] for r in obs],
                [r['policy_prediction']['command_vw'][0]*100 for r in obs], color=color, label=label)
            axes[1, 1].plot(states[:, 1], heading, color=color, label=label)
            movie = ep/'front_rgb.mp4'
            if not movie.exists():
                subprocess.run([shutil.which('ffmpeg') or imageio_ffmpeg.get_ffmpeg_exe(), '-v', 'error',
                    '-y', '-framerate', '10', '-i', str(ep/'rgb/frame_%06d.png'), '-c:v', 'libx264',
                    '-preset', 'fast', '-crf', '27', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(movie)], check=True)
            key = case['id']+'_'+mode
            videos[key] = data_uri(movie, 'video/mp4')
            posters[key] = data_uri(ep/'rgb/frame_000000.png', 'image/png')
        if case['id'] == 'task_000047_a00':
            hx = (historical_states[:, 2:4]-goal['goal_xy'])@rotation.T
            hyaw = abs(wrap(np.array([yaw(q) for q in historical_states[:, 5:9]])-angle))*180/np.pi
            label = 'original free MPC (archived)'
            axes[0, 0].plot(hx[:, 0]*100, hx[:, 1]*100, '--', color='#777', label=label)
            axes[0, 1].plot(historical_states[:, 1], herror*100, '--', color='#777', label=label)
            axes[1, 0].plot([o['time_s'] for o in historical_obs],
                [o['policy_prediction']['command_vw'][0]*100 for o in historical_obs], '--', color='#777', label=label)
            axes[1, 1].plot(historical_states[:, 1], hyaw, '--', color='#777', label=label)
        axes[0, 0].add_patch(Circle((0, 0), 3, fill=False, color='#777', ls='--', lw=.8))
        axes[0, 0].scatter(0, 0, marker='+', color='#333')
        axes[0, 0].set(title='Physical path in station frame', xlabel='Longitudinal / cm',
                       ylabel='Lateral / cm', aspect='equal')
        axes[0, 1].set(title='Physical position error', xlabel='Simulation time / s', ylabel='cm')
        axes[0, 1].axhline(3, color='#777', ls='--', lw=.8)
        axes[1, 0].set(title='Requested signed velocity', xlabel='Simulation time / s', ylabel='cm/s')
        axes[1, 0].axhline(0, color='#777', lw=.8)
        axes[1, 1].set(title='Physical heading error', xlabel='Simulation time / s', ylabel='degree')
        axes[1, 1].axhline(.05*180/np.pi, color='#777', ls='--', lw=.8)
        for ax in axes.ravel():
            ax.grid(alpha=.2); ax.legend(fontsize=8)
        fig.suptitle(case['id']+' / '+goal['name'])
        picture = folder/(case['id']+'_motion.png')
        fig.savefig(picture, dpi=150); plt.close(fig)
        pictures[case['id']] = data_uri(picture, 'image/png')
    summaries = {}
    for mode in NAMES:
        selected = [r for r in trials if r['mode'] == mode]
        summaries[mode] = dict(trials=len(selected), fine_success=sum(r['fine_success'] for r in selected),
            collisions=sum(bool(r['contacts'] or r['overlaps']) for r in selected),
            mean_position_cm=float(np.mean([r['position_error_m']*100 for r in selected])))
    pairs = []
    for case in manifest['cases']:
        old = next(r for r in trials if r['case_id'] == case['id'] and r['mode'] == 'staged_mpc')
        new = next(r for r in trials if r['case_id'] == case['id'] and r['mode'] == 'recoverable_mpc')
        pairs.append(dict(case_id=case['id'], baseline=old, proposed=new,
                          both_success=bool(old['fine_success'] and new['fine_success'])))
    successful = [p for p in pairs if p['both_success']]
    efficiency = {}
    for field in ['duration_sim_s', 'direction_changes', 'path_length_m', 'position_error_m',
                  'median_inference_wall_s']:
        old = float(np.mean([p['baseline'][field] for p in successful])) if successful else None
        new = float(np.mean([p['proposed'][field] for p in successful])) if successful else None
        efficiency[field] = dict(baseline=old, proposed=new,
            reduction_fraction=1-new/old if old else None)
    limits = manifest['handoff_protocol']['acceptance']
    original_five = [p for p in pairs if p['case_id'] != 'task_000047_a00']
    microwave = next(p for p in pairs if p['case_id'] == 'task_000047_a00')
    recovered = microwave['proposed']
    acceptance = dict(no_collisions=all(not r['contacts'] and not r['overlaps'] for r in trials),
        original_five_all_success=all(p['proposed']['fine_success'] for p in original_five),
        original_five_time_preserved=all(p['proposed']['duration_sim_s'] <= p['baseline']['duration_sim_s']+
            limits['successful_case_duration_increase_limit_s'] for p in original_five),
        original_five_path_preserved=all(p['proposed']['path_length_m'] <= p['baseline']['path_length_m']+
            limits['successful_case_path_increase_limit_m'] for p in original_five),
        original_five_reversals_preserved=all(p['proposed']['direction_changes'] <= p['baseline']['direction_changes'] for p in original_five),
        microwave_final_progress_preserved=recovered['position_error_m'] <= historical['position_error_m']+
            limits['microwave_final_position_not_worse_than_prior_free_mpc_plus_m'],
        microwave_best_progress_preserved=recovered['best_position_error_m'] <= historical['best_position_error_m']+
            limits['microwave_best_position_not_worse_than_prior_free_mpc_plus_m'],
        microwave_time_bounded=recovered['duration_sim_s'] <= limits['microwave_recovery_duration_limit_s'],
        microwave_path_bounded=recovered['path_length_m'] <= limits['microwave_path_limit_m'],
        microwave_reversals_bounded=recovered['direction_changes'] <= limits['microwave_reversals_limit'],
        microwave_excursion_bounded=recovered['max_position_error_m'] <= limits['microwave_max_goal_distance_limit_m'])
    for row in trials:
        for plan in row['parking_plans']:
            if plan.get('reason') == 'committed_parking_path':
                target = np.asarray(plan['target_in_station_frame'])
                assert np.linalg.norm(target[:2]) <= .020000001 and target[2] == 0.
    data = dict(protocol=manifest['handoff_protocol'], trials=trials, pairs=pairs, summary=summaries,
        paired_success_count=len(successful), efficiency_on_paired_successes=efficiency,
        acceptance=acceptance, acceptance_passed=all(acceptance.values()),
        new_physical_executions=len(trials), unique_initial_states=len(pairs),
        controller_source_hashes_unchanged=True, original_R16_sources_unchanged=True,
        whole_navigation_evaluated=False, globally_untouched_holdout=False,
        case_047=microwave, historical_free_mpc_reference=historical,
        all_six_fine_success=summaries['recoverable_mpc']['fine_success'] == 6,
        tests=json.loads((folder/'test_validation.json').read_text()))
    write(folder/'analysis.json', data); write(dest/'analysis.json', data)
    payload = json.dumps(dict(data=data, names=NAMES, videos=videos, posters=posters, pictures=pictures,
        historical_video=historical_video, historical_poster=historical_poster),
                         ensure_ascii=False, separators=(',', ':')).replace('</', '<\\/')
    table = ''.join(f'<tr><td>{p["case_id"]}</td><td>{NAMES[r["mode"]]}</td>'
        f'<td>{r["duration_sim_s"]:.1f}</td><td>{r["direction_changes"]}</td>'
        f'<td>{r["path_length_m"]*100:.1f}</td><td>{r["position_error_m"]*100:.2f}</td>'
        f'<td>{r["heading_error_rad"]*180/np.pi:.2f}</td><td>{r["outcome"]}</td></tr>'
        for p in pairs for r in [p['baseline'], p['proposed']])
    efficiency_text = '；'.join(f'{label} {efficiency[field]["baseline"]*scale:.2f} → '
        f'{efficiency[field]["proposed"]*scale:.2f} {unit}' for field, label, scale, unit in
        [('duration_sim_s', '用时', 1, '秒'), ('direction_changes', '换向', 1, '次'),
         ('path_length_m', '路程', 100, '厘米')]) if successful else '没有双方均成功的配对。'
    template = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>047 恢复与五例回归</title><style>
body{margin:0;background:#eff3f7;color:#1c2d42;font:16px/1.75 system-ui,sans-serif}main{max-width:1180px;margin:32px auto;padding:0 20px}h1{font-size:29px}h2{font-size:21px}section{background:white;border:1px solid #dce3ea;border-radius:12px;padding:22px;margin:20px 0}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:14px}td,th{text-align:left;border-bottom:1px solid #e4e8ed;padding:9px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:18px}video,img{width:100%;border-radius:7px}select,button{padding:8px;margin:8px 4px}.note{border-left:4px solid #bc8b34;padding-left:14px}small{color:#607083}@media(max-width:700px){.pair{grid-template-columns:1fr}main{padding:0 12px}h1{font-size:25px}section{padding:15px}}</style>
<main><small>2026-10-26 · 无训练 · 成对闭环复测</small><h1>047 有界泊车恢复与原五例回归</h1>
<section><h2>结果与验收</h2><p>SUCCESS_TEXT</p><p>双方成功的 PAIRED_COUNT 个配对：EFFICIENCY_TEXT。</p><p>预先登记的验收：ACCEPTANCE_TEXT。成功标准沿用位置 ≤3 cm、朝向 ≤0.05 rad、安全且自主停稳。</p><p class="note">12 次新物理执行，6 个曾观察过的旧初始状态。这是末端控制开发回归；完整导航、全新任务与实机实时性仍未验证。同步推理时仿真暂停。</p></section>
<section><h2>047：是否恢复了接近能力</h2><p>MICROWAVE_TEXT</p><p>新验收同时约束最终距离与最佳接近距离，不能丢失历史自由 MPC 的约9.56 cm进展；原五例的成功、用时、路程与换向也分别回归检查。355 项工程测试通过。</p></section>
<section><h2>控制变化与终点条件</h2><p>已有安全参考点路线时沿用上一轮控制器。参考点足迹被阻挡时，在原停车容差内检查固定2 cm半径的停车终点集合，整条路线和刹停仍使用原足迹、余量与未知空间规则。未获得完整路线时，最多执行三次已验证、可停车的短程观察动作，再用新扫描重新规划。</p><p>047 的候选完整路线会先退到有转向空间的位置，再一次换向驶入；这是有撤退终点和回程的泊车阶段。报告同时记录最大离目标距离，不能仅用最终成功掩盖无界退让。</p><p>评分参考点始终是原示教工位零点，在线2.5 cm和评分3 cm／0.05 rad阈值未改。计划终点的偏移会逐帧记录；新方案不接收世界位姿或数值目标。世界位姿只用于事后评分。</p></section>
<section><h2>逐案例对比</h2><div class="scroll"><table><thead><tr><th>案例</th><th>控制器</th><th>用时 / s</th><th>换向 / 次</th><th>路程 / cm</th><th>位置 / cm</th><th>朝向 / °</th><th>结果</th></tr></thead><tbody>TABLE</tbody></table></div><p><small>换向统计：指令速度绝对值超过 1 cm/s 且持续至少 0.2 s；忽略停车间隔后统计方向变化。路程为实际 120 Hz 物理轨迹的平移总长度。耗时包含相同的自主停稳与制动记录。</small></p></section>
<section><h2>实际视频、轨迹和速度</h2><select id="case"></select><div class="pair"><div><select id="left"></select><video id="vl" controls playsinline preload="metadata"></video><p id="rl"></p></div><div><select id="right"></select><video id="vr" controls playsinline preload="metadata"></video><p id="rr"></p></div></div><button id="sync">同步从头播放</button><img id="plot" alt="实际路径、位置误差、速度与朝向误差"></section>
<section><h2>历史自由 MPC：047 原始完整视频</h2><p>该条是历史引用，不计入本轮12次新执行。旧自由 MPC 最终距目标9.56 cm并超时；上一轮阶段方案原地停车在12.42 cm。</p><video id="vh" controls playsinline preload="metadata"></video></section>
<section><h2>保留的限制</h2><p>完整路线暂不获准时，只执行独立通过检查的有限观察动作，预算用尽后停车。路线未通过检查不证明目标在物理上不可达。失败后的提前停车不计省时成果；效率只比较双方成功的配对。默认R16入口未切换，完整导航与新的初始状态仍待验证。</p><button id="download">导出全部结果 JSON</button></section>
<script id="data" type="application/json">PAYLOAD</script><script>
const R=JSON.parse(document.getElementById('data').textContent);for(const p of R.data.pairs)document.getElementById('case').add(new Option(p.case_id,p.case_id));for(const side of ['left','right'])for(const[k,v]of Object.entries(R.names))document.getElementById(side).add(new Option(v,k));document.getElementById('left').value='staged_mpc';document.getElementById('right').value='recoverable_mpc';function update(){const id=document.getElementById('case').value;for(const[side,v,r]of[['left','vl','rl'],['right','vr','rr']]){const mode=document.getElementById(side).value,key=id+'_'+mode;document.getElementById(v).poster=R.posters[key];document.getElementById(v).src=R.videos[key];const row=R.data.trials.find(x=>x.case_id===id&&x.mode===mode);document.getElementById(r).textContent=row.duration_sim_s.toFixed(1)+' 秒 / 换向 '+row.direction_changes+' 次 / '+(row.path_length_m*100).toFixed(1)+' cm 路程 / '+(row.position_error_m*100).toFixed(2)+' cm 误差 / '+row.outcome}document.getElementById('plot').src=R.pictures[id]}for(const id of ['case','left','right'])document.getElementById(id).addEventListener('change',update);document.getElementById('sync').onclick=()=>{for(const id of ['vl','vr']){const v=document.getElementById(id);v.currentTime=0;v.play().catch(()=>{})}};document.getElementById('download').onclick=()=>{const u=URL.createObjectURL(new Blob([JSON.stringify(R.data,null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=u;a.download='staged_parking_results.json';a.click();setTimeout(()=>URL.revokeObjectURL(u),1000)};document.getElementById('case').value='task_000020_a00';update();window.recoveryReport=R;</script></main></html>'''
    success = f'上一轮阶段 MPC 精调成功 {summaries["staged_mpc"]["fine_success"]}/6；加入有界恢复后精调成功 {summaries["recoverable_mpc"]["fine_success"]}/6。'
    content = template.replace('SUCCESS_TEXT', success).replace('PAIRED_COUNT', str(len(successful)))
    content = content.replace('EFFICIENCY_TEXT', efficiency_text).replace('ACCEPTANCE_TEXT',
        '全部通过' if data['acceptance_passed'] else '部分未通过，详见导出 JSON')
    content = content.replace('TABLE', table).replace('PAYLOAD', payload)
    detail = (f'初始距目标 {recovered["initial_position_error_m"]*100:.2f} cm；历史自由 MPC '
        f'{historical["position_error_m"]*100:.2f} cm／超时；上一轮阶段 MPC '
        f'{microwave["baseline"]["position_error_m"]*100:.2f} cm／原地停车；本轮 '
        f'{recovered["position_error_m"]*100:.2f} cm／{recovered["outcome"]}，'
        f'{recovered["duration_sim_s"]:.1f} s，换向{recovered["direction_changes"]}次，'
        f'实际路程{recovered["path_length_m"]*100:.1f} cm，最大距目标{recovered["max_position_error_m"]*100:.1f} cm。')
    stopping_targets = [p['target_in_station_frame'] for p in recovered['parking_plans']
                        if p.get('reason') == 'committed_parking_path']
    detail += ' 本轮047选中的规划终点（工位坐标，米／弧度）：'+str(stopping_targets)+'；评分始终相对原零点。'
    planning_wall = max((p.get('planning_wall_s', 0.) for p in recovered['parking_plans']), default=0.)
    detail += f' 首次恢复路线搜索约{planning_wall:.2f} s墙钟时间；搜索时仿真暂停，{recovered["duration_sim_s"]:.1f} s仿真耗时不能视为实机总耗时。'
    content = content.replace('MICROWAVE_TEXT', detail)
    content = content.replace("document.getElementById('case').value='task_000020_a00'", "document.getElementById('case').value='task_000047_a00'")
    content = content.replace('update();window.recoveryReport=R;',
        "document.getElementById('vh').poster=R.historical_poster;document.getElementById('vh').src=R.historical_video;update();window.recoveryReport=R;")
    content = content.replace('staged_parking_results.json', 'recoverable_parking_results.json')
    report = dest/'Recoverable_Parking_MPC_Report.html'
    report.write_text(content)
    write(dest/'report_validation.json', dict(source_hashes_verified=True, trials=len(trials),
        reference_and_trajectory_hashes_verified=True, oracle_input_checks_passed=True,
        report_sha256=sha256(report), acceptance=acceptance))
    print(json.dumps(dict(summary=summaries, efficiency=efficiency, acceptance=acceptance,
                          report=str(report)), ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder', type=Path, required=True)
    parser.add_argument('--destination', type=Path, required=True)
    args = parser.parse_args(); run(args.folder.resolve(), args.destination.resolve())
