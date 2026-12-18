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

NAMES = {'restored_mpc': '旧 MPC：自由重规划', 'staged_mpc': '固定泊车轨迹＋阶段跟踪 MPC'}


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
    for source, digest in json.loads((folder/'frozen_sources.json').read_text()).items():
        assert sha256(Path(source)) == digest, source
    trials, videos, posters, pictures = [], {}, {}, {}
    for index, case in enumerate(manifest['cases']):
        goal = case['task']['target']
        angle = goal['goal_yaw']
        rotation = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
        fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), layout='constrained')
        for mode, color in [('restored_mpc', '#c78d31'), ('staged_mpc', '#276faa')]:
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
            result.update(parking_plan=plans[0] if plans else None,
                median_inference_wall_s=float(np.median([p['latency_wall_s'] for p in predicted])),
                max_inference_wall_s=max(p['latency_wall_s'] for p in predicted),
                blocked_observations=sum(p['safety_gate'].get('passed') is False for p in predicted))
            trials.append(result)
            xy = (states[:, 2:4]-goal['goal_xy'])@rotation.T
            heading = abs(wrap(np.array([yaw(q) for q in states[:, 5:9]])-angle))*180/np.pi
            label = 'previous MPC' if mode == 'restored_mpc' else 'staged parking MPC'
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
        old = next(r for r in trials if r['case_id'] == case['id'] and r['mode'] == 'restored_mpc')
        new = next(r for r in trials if r['case_id'] == case['id'] and r['mode'] == 'staged_mpc')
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
    new_success = [p['proposed'] for p in pairs if p['proposed']['fine_success']]
    acceptance = dict(no_collisions=all(not r['contacts'] and not r['overlaps'] for r in trials),
        success_not_lower=summaries['staged_mpc']['fine_success'] >= summaries['restored_mpc']['fine_success'],
        no_previously_successful_case_lost=all(not p['baseline']['fine_success'] or p['proposed']['fine_success'] for p in pairs),
        has_paired_success=bool(successful),
        successful_times_below_limit=all(r['duration_sim_s'] <= limits['successful_trial_duration_limit_s'] for r in new_success),
        successful_reversals_below_limit=all(r['direction_changes'] <= limits['successful_trial_direction_changes_limit'] for r in new_success),
        successful_paths_below_limit=all(r['path_length_m'] <= limits['successful_trial_path_length_limit_m'] for r in new_success),
        mean_time_reduction=bool(successful) and efficiency['duration_sim_s']['reduction_fraction'] >= limits['paired_success_mean_time_reduction_min'],
        mean_path_reduction=bool(successful) and efficiency['path_length_m']['reduction_fraction'] >= limits['paired_success_mean_path_reduction_min'])
    data = dict(protocol=manifest['handoff_protocol'], trials=trials, pairs=pairs, summary=summaries,
        paired_success_count=len(successful), efficiency_on_paired_successes=efficiency,
        acceptance=acceptance, acceptance_passed=all(acceptance.values()),
        new_physical_executions=len(trials), unique_initial_states=len(pairs),
        controller_source_hashes_unchanged=True, original_R16_sources_unchanged=True,
        whole_navigation_evaluated=False, globally_untouched_holdout=False)
    write(folder/'analysis.json', data); write(dest/'analysis.json', data)
    payload = json.dumps(dict(data=data, names=NAMES, videos=videos, posters=posters, pictures=pictures),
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
    template = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>阶段泊车轨迹与 MPC 跟踪</title><style>
body{margin:0;background:#eff3f7;color:#1c2d42;font:16px/1.75 system-ui,sans-serif}main{max-width:1180px;margin:32px auto;padding:0 20px}h1{font-size:29px}h2{font-size:21px}section{background:white;border:1px solid #dce3ea;border-radius:12px;padding:22px;margin:20px 0}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:14px}td,th{text-align:left;border-bottom:1px solid #e4e8ed;padding:9px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:18px}video,img{width:100%;border-radius:7px}select,button{padding:8px;margin:8px 4px}.note{border-left:4px solid #bc8b34;padding-left:14px}small{color:#607083}@media(max-width:700px){.pair{grid-template-columns:1fr}main{padding:0 12px}h1{font-size:25px}section{padding:15px}}</style>
<main><small>2026-10-26 · 无训练 · 成对闭环复测</small><h1>固定泊车轨迹＋阶段跟踪 MPC</h1>
<section><h2>结果与验收</h2><p>SUCCESS_TEXT</p><p>双方成功的 PAIRED_COUNT 个配对：EFFICIENCY_TEXT。</p><p>预先登记的验收：ACCEPTANCE_TEXT。成功标准沿用位置 ≤3 cm、朝向 ≤0.05 rad、安全且自主停稳。</p><p class="note">12 次新物理执行，6 个曾观察过的旧初始状态。这是末端控制开发回归；完整导航、全新任务与实机实时性仍未验证。同步推理时仿真暂停。</p></section>
<section><h2>控制变化</h2><p>在同一 SLAM 地图和原安全余量下，先检查并选定完整泊车轨迹：转向对准、固定方向行驶、末端对正。空间受限时才考虑一次换向。每段交接前先停车，MPC 按真实经过时间跟踪当前段，段内限制行驶方向，不自由改换前进或后退。</p><p>原控制器、历史结果和默认 R16 导航入口保留。新方案不接收世界位姿或数值目标；世界位姿只用于本报告的事后评分。</p></section>
<section><h2>逐案例对比</h2><div class="scroll"><table><thead><tr><th>案例</th><th>控制器</th><th>用时 / s</th><th>换向 / 次</th><th>路程 / cm</th><th>位置 / cm</th><th>朝向 / °</th><th>结果</th></tr></thead><tbody>TABLE</tbody></table></div><p><small>换向统计：指令速度绝对值超过 1 cm/s 且持续至少 0.2 s；忽略停车间隔后统计方向变化。路程为实际 120 Hz 物理轨迹的平移总长度。耗时包含相同的自主停稳与制动记录。</small></p></section>
<section><h2>实际视频、轨迹和速度</h2><select id="case"></select><div class="pair"><div><select id="left"></select><video id="vl" controls playsinline preload="metadata"></video><p id="rl"></p></div><div><select id="right"></select><video id="vr" controls playsinline preload="metadata"></video><p id="rr"></p></div></div><button id="sync">同步从头播放</button><img id="plot" alt="实际路径、位置误差、速度与朝向误差"></section>
<section><h2>保留的限制</h2><p>未找到安全完整路线时明确停车。该结果只表示当前地图证据与所枚举路线族未通过检查，不证明目标在物理上不可达。失败案例不会作为省时成果计入效率改善；效率只比较双方成功的配对。</p><button id="download">导出全部结果 JSON</button></section>
<script id="data" type="application/json">PAYLOAD</script><script>
const R=JSON.parse(document.getElementById('data').textContent);for(const p of R.data.pairs)document.getElementById('case').add(new Option(p.case_id,p.case_id));for(const side of ['left','right'])for(const[k,v]of Object.entries(R.names))document.getElementById(side).add(new Option(v,k));document.getElementById('left').value='restored_mpc';document.getElementById('right').value='staged_mpc';function update(){const id=document.getElementById('case').value;for(const[side,v,r]of[['left','vl','rl'],['right','vr','rr']]){const mode=document.getElementById(side).value,key=id+'_'+mode;document.getElementById(v).poster=R.posters[key];document.getElementById(v).src=R.videos[key];const row=R.data.trials.find(x=>x.case_id===id&&x.mode===mode);document.getElementById(r).textContent=row.duration_sim_s.toFixed(1)+' 秒 / 换向 '+row.direction_changes+' 次 / '+(row.path_length_m*100).toFixed(1)+' cm 路程 / '+(row.position_error_m*100).toFixed(2)+' cm 误差 / '+row.outcome}document.getElementById('plot').src=R.pictures[id]}for(const id of ['case','left','right'])document.getElementById(id).addEventListener('change',update);document.getElementById('sync').onclick=()=>{for(const id of ['vl','vr']){const v=document.getElementById(id);v.currentTime=0;v.play().catch(()=>{})}};document.getElementById('download').onclick=()=>{const u=URL.createObjectURL(new Blob([JSON.stringify(R.data,null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=u;a.download='staged_parking_results.json';a.click();setTimeout(()=>URL.revokeObjectURL(u),1000)};document.getElementById('case').value='task_000020_a00';update();window.parkingReport=R;</script></main></html>'''
    success = f'旧 MPC 精调成功 {summaries["restored_mpc"]["fine_success"]}/6；阶段跟踪 MPC 精调成功 {summaries["staged_mpc"]["fine_success"]}/6。'
    content = template.replace('SUCCESS_TEXT', success).replace('PAIRED_COUNT', str(len(successful)))
    content = content.replace('EFFICIENCY_TEXT', efficiency_text).replace('ACCEPTANCE_TEXT',
        '全部通过' if data['acceptance_passed'] else '部分未通过，详见导出 JSON')
    content = content.replace('TABLE', table).replace('PAYLOAD', payload)
    report = dest/'Staged_Parking_MPC_Report.html'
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
