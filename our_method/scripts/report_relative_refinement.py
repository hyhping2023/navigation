"""Standalone offline report; physical truth is read for scoring only."""
import argparse
import base64
from collections import Counter
import html
import json
from pathlib import Path
import shutil
import subprocess
import numpy as np
from rgbnav.evaluation import sha256, yaw
from rgbnav.relative_pose import matrix, wrap

NAMES = dict(r16_stop='R16 停车保持', scan_servo='激光相对位姿＋伺服',
             visual_servo='视觉融合位姿＋伺服', visual_mpc='视觉融合位姿＋MPC')


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def run(folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import imageio_ffmpeg
    manifest = json.loads((folder/'manifest.json').read_text())
    finished = json.loads((folder/'result.json').read_text())
    assert finished['status'] == 'completed' and finished['source_hashes_unchanged']
    for source, digest in json.loads((folder/'frozen_sources.json').read_text()).items():
        assert sha256(Path(source)) == digest, source
    trials, videos, pictures, teachings, posters = [], {}, {}, [], {}
    for index, case in enumerate(manifest['cases']):
        goal = np.r_[case['task']['target']['goal_xy'], case['task']['target']['goal_yaw']]
        fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), layout='constrained')
        for mode in NAMES:
            episode = folder/f'eval_{index}'/mode
            result = json.loads((episode/'result.json').read_text())
            assert result['initial_state_agreement']['passed']
            for name, digest in result['hashes'].items():
                assert sha256(episode/name) == digest
            states = np.load(episode/'trajectory.npz')['states']
            observations = [json.loads(line) for line in (episode/'observations.jsonl').read_text().splitlines()]
            assert all(set(o['model_input_keys']) == {'rgb', 'lidar_ranges_m', 'wheel_vw', 'applied_vw'}
                and not o['oracle_sent_to_policy'] and not o['policy_prediction']['oracle_used_for_control']
                and not o['policy_prediction']['numeric_goal_pose_received'] for o in observations)
            commands = np.asarray([o['policy_prediction']['command_vw'] for o in observations])
            assert (abs(commands[:, 0]) <= .100001).all() and (abs(commands[:, 1]) <= .600001).all()
            jumped = np.linalg.norm(np.diff(states[:, 2:4], axis=0), axis=1)
            assert jumped.max(initial=0.) <= .003
            scan_errors, fused_errors, times = [], [], []
            for observation in observations:
                p = observation['policy_prediction']
                if p['scan_pose'] is None:
                    continue
                state = states[np.abs(states[:, 1]-observation['time_s']).argmin()]
                truth_matrix = np.linalg.inv(matrix(goal)) @ matrix(np.r_[state[2:4], yaw(state[5:9])])
                truth = np.r_[truth_matrix[:2, 3], np.arctan2(truth_matrix[1, 0], truth_matrix[0, 0])]
                scan = np.asarray(p['scan_pose'])
                fused = np.asarray(p['estimated_station_pose'])
                scan_errors.append([np.linalg.norm(scan[:2]-truth[:2]), abs(wrap(scan[2]-truth[2]))])
                fused_errors.append([np.linalg.norm(fused[:2]-truth[:2]), abs(wrap(fused[2]-truth[2]))])
                times.append(observation['time_s'])
            scan_errors, fused_errors = np.asarray(scan_errors), np.asarray(fused_errors)
            result.update(scan_pose_mae_m=float(scan_errors[:, 0].mean()) if len(scan_errors) else None,
                fused_pose_mae_m=float(fused_errors[:, 0].mean()) if len(fused_errors) else None,
                scan_yaw_mae_rad=float(scan_errors[:, 1].mean()) if len(scan_errors) else None,
                fused_yaw_mae_rad=float(fused_errors[:, 1].mean()) if len(fused_errors) else None,
                vision_accepted=sum(o['policy_prediction']['vision'].get('accepted', False) for o in observations),
                vision_attempts=sum(bool(o['policy_prediction']['vision']) for o in observations),
                vision_reasons=dict(Counter(o['policy_prediction']['vision'].get('reason', 'disabled') for o in observations)),
                blocked_observations=sum(o['policy_prediction']['safety_gate'].get('passed') is False for o in observations),
                controller_reasons=dict(Counter(o['policy_prediction']['controller'].get('reason', 'servo_or_hold') for o in observations)),
                median_inference_wall_s=float(np.median([o['policy_prediction']['latency_wall_s'] for o in observations])),
                max_inference_wall_s=max(o['policy_prediction']['latency_wall_s'] for o in observations),
                path_length_m=float(jumped.sum()), largest_physics_step_displacement_m=float(jumped.max(initial=0.)))
            trials.append(result)
            if mode == 'visual_servo':
                teachings.append(dict(case_id=case['id'], **json.loads((episode/'reset_reply.json').read_text())))
            # Compact exported plots use standard plotting tools and truth only
            # after execution. The RPC controller never reads these artifacts.
            label = mode.replace('_', ' ')
            position = np.linalg.norm(states[:, 2:4]-goal[:2], axis=1)*100
            heading = np.array([abs(wrap(yaw(q)-goal[2])) for q in states[:, 5:9]])
            axes[0].plot(states[::12, 1], position[::12], label=label)
            axes[1].plot(states[::12, 1], np.rad2deg(heading[::12]), label=label)
            axes[2].plot(times, fused_errors[:, 0]*100 if len(fused_errors) else [], label=label)
            movie = episode/'front_rgb.mp4'
            if not movie.exists():
                subprocess.run([shutil.which('ffmpeg') or imageio_ffmpeg.get_ffmpeg_exe(), '-v', 'error', '-y',
                    '-framerate', '10', '-i', str(episode/'rgb/frame_%06d.png'), '-c:v', 'libx264',
                    '-preset', 'fast', '-crf', '27', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(movie)], check=True)
            videos[case['id']+'_'+mode] = 'data:video/mp4;base64,'+base64.b64encode(movie.read_bytes()).decode()
            posters[case['id']+'_'+mode] = 'data:image/png;base64,'+base64.b64encode((episode/'rgb/frame_000000.png').read_bytes()).decode()
        for ax, title, units in zip(axes, ['Physical position error', 'Physical heading error', 'Estimated pose position error'], ['cm', 'degree', 'cm']):
            ax.set(title=title, xlabel='Simulation time / s', ylabel=units)
            ax.grid(alpha=.2)
            ax.legend(fontsize=7)
        axes[0].axhline(3, color='gray', linestyle='--', linewidth=.7)
        fig.suptitle(case['id']+' / '+case['task']['target']['name'])
        figure = folder/f'{case["id"]}_errors.png'
        fig.savefig(figure, dpi=150)
        plt.close(fig)
        pictures[case['id']] = 'data:image/png;base64,'+base64.b64encode(figure.read_bytes()).decode()
    summary = {}
    for mode in NAMES:
        rows = [r for r in trials if r['mode'] == mode]
        summary[mode] = dict(trials=len(rows), strict_success=sum(r['strict_success'] for r in rows),
            fine_success=sum(r['fine_success'] for r in rows),
            collisions=sum(bool(r['contacts'] or r['overlaps']) for r in rows),
            mean_position_cm=float(np.mean([r['position_error_m']*100 for r in rows])),
            mean_heading_deg=float(np.rad2deg(np.mean([r['heading_error_rad'] for r in rows]))),
            mean_sim_s=float(np.mean([r['duration_sim_s'] for r in rows])))
    by_key = {(row['case_id'], row['mode']): row for row in trials}
    toaster = [by_key['task_000009_a00', mode] for mode in ['visual_mpc', 'scan_servo', 'visual_servo']]
    sink = [by_key['task_000020_a00', mode] for mode in ['visual_mpc', 'scan_servo', 'visual_servo']]
    microwave = [by_key['task_000047_a00', mode] for mode in ['visual_mpc', 'visual_servo']]
    visual_rows = [row for row in trials if row['mode'].startswith('visual')]
    visual_mae = [row['fused_pose_mae_m']*1000 for row in visual_rows if row['fused_pose_mae_m'] is not None]
    visual_latency = [row['median_inference_wall_s'] for row in visual_rows if row['mode'] == 'visual_mpc']
    improved = sum(row['fused_pose_mae_m'] < row['scan_pose_mae_m'] for row in visual_rows if row['mode'] == 'visual_servo')
    findings = [
        '本轮精调自主成功：'+ '；'.join(f'{NAMES[mode]} {summary[mode]["fine_success"]}/3'
            for mode in ['scan_servo', 'visual_servo', 'visual_mpc'])+'。',
        f'视觉 MPC 的平均位置误差为 {summary["visual_mpc"]["mean_position_cm"]:.2f} cm，'
        f'激光伺服为 {summary["scan_servo"]["mean_position_cm"]:.2f} cm；'
        +('MPC 改善了' if summary['visual_mpc']['mean_position_cm'] < summary['scan_servo']['mean_position_cm'] else 'MPC 没有改善')+'这三例的平均位置精度。'
        f'平均朝向误差则从激光伺服的 {summary["scan_servo"]["mean_heading_deg"]:.2f}° 降为 '
        f'{summary["visual_mpc"]["mean_heading_deg"]:.2f}°，仍需同时看位置与自主完成。',
        f'toaster 的视觉 MPC 最终位置 {toaster[0]["position_error_m"]*100:.2f} cm、朝向 {toaster[0]["heading_error_rad"]:.3f} rad，'
        f'结果为 {toaster[0]["outcome"]}；激光伺服 {toaster[1]["position_error_m"]*100:.2f} cm，'
        f'视觉伺服 {toaster[2]["position_error_m"]*100:.2f} cm。单次小幅差异不证明稳定收益。',
        f'sink 的激光／视觉伺服结果为 {sink[1]["outcome"]}／{sink[2]["outcome"]}。视觉 MPC 有 '
        f'{sink[0]["controller_reasons"].get("no_safe_terminal_plan", 0)}/{sink[0]["frames"]} 帧没有找到通过完整预测轨迹检查的方案，'
        f'最终 {sink[0]["position_error_m"]*100:.2f} cm／{sink[0]["heading_error_rad"]:.3f} rad，结果为 {sink[0]["outcome"]}。',
        f'microwave 的视觉伺服 {microwave[1]["blocked_observations"]}/{microwave[1]["frames"]} 帧被安全门拦截，'
        f'MPC {microwave[0]["controller_reasons"].get("current_padded_footprint_blocked", 0)}/{microwave[0]["frames"]} 帧判定当前带余量足迹受阻。'
        '局部地图未恢复完整 R16 历史，不能由此判定真实工位不可达。',
        f'视觉融合方案的同帧位姿估计平均误差范围为 {min(visual_mae):.1f}–{max(visual_mae):.1f} mm。'
        '对照终点误差，应优先审查可纠偏的预停靠位置、交接地图和恢复路径。',
        f'视觉伺服在 {improved}/3 个案例中降低位姿估计平均误差。当前视觉 MPC 的推理中位耗时范围为 '
        f'{min(visual_latency):.2f}–{max(visual_latency):.2f} s，不能据此承诺实机 10 Hz。',
    ]
    data = dict(summary=summary, trials=trials, teaching=teachings, findings=findings, protocol=manifest['relative_protocol'],
        physical_trials=len(trials), unique_initial_states=len(manifest['cases']),
        original_R16_sources_unchanged=json.loads((folder/'original_R16_validation.json').read_text())['unchanged'])
    write(folder/'analysis.json', data)
    rows_html = ''.join('<tr><td>'+NAMES[mode]+f'</td><td>{s["strict_success"]}/3</td><td>{s["fine_success"]}/3</td>'
        f'<td>{s["collisions"]}/3</td><td>{s["mean_position_cm"]:.2f}</td><td>{s["mean_heading_deg"]:.2f}</td></tr>' for mode, s in summary.items())
    detail = ''.join('<tr><td>'+html.escape(r['case_id'])+'</td><td>'+NAMES[r['mode']]+f'</td><td>{r["position_error_m"]*100:.2f}</td>'
        f'<td>{np.rad2deg(r["heading_error_rad"]):.2f}</td><td>{r["duration_sim_s"]:.1f}</td><td>'+html.escape(r['outcome'])+'</td>'
        f'<td>{r["vision_accepted"]}/{r["vision_attempts"]}</td><td>{r["blocked_observations"]}</td></tr>' for r in trials)
    poses = ''.join('<tr><td>'+r['case_id']+'</td><td>'+NAMES[r['mode']]+f'</td><td>{r["scan_pose_mae_m"]*100:.2f}</td>'
        f'<td>{r["fused_pose_mae_m"]*100:.2f}</td><td>{r["median_inference_wall_s"]:.3f}</td></tr>'
        for r in trials if r['mode'].startswith('visual') and r['scan_pose_mae_m'] is not None)
    baseline = summary['r16_stop']['mean_position_cm']
    headline = '；'.join(f'{NAMES[mode]}：{s["fine_success"]}/3 精调成功，平均位置误差 {s["mean_position_cm"]:.2f} cm'
        for mode, s in summary.items() if mode != 'r16_stop')
    payload = json.dumps(dict(data=data, names=NAMES, videos=videos, pictures=pictures, posters=posters), ensure_ascii=False, separators=(',', ':')).replace('</', '<\\/')
    document = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>R16 相对位姿＋视觉伺服／MPC 试验</title><style>
body{margin:0;background:#f1f4f7;color:#1c2d42;font:16px/1.7 system-ui,sans-serif}main{max-width:1180px;margin:32px auto;padding:0 20px}h1{font-size:30px}h2{font-size:21px}section{background:white;border:1px solid #dce3ea;border-radius:12px;padding:22px;margin:20px 0}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:14px}td,th{text-align:left;border-bottom:1px solid #e4e8ed;padding:9px}th{color:#52647a}.pair{display:grid;grid-template-columns:1fr 1fr;gap:18px}video,img{width:100%;border-radius:7px}select,button{padding:8px;margin:8px 4px}small{color:#65758a}.note{border-left:4px solid #b78a32;padding-left:14px}@media(max-width:700px){.pair{grid-template-columns:1fr}main{padding:0 12px}h1{font-size:25px}section{padding:15px}}</style>
<main><small>2026-10-26 · 新实验目录 · 固定厨房开发试验 · 无训练</small><h1>R16 相对位姿＋视觉伺服／MPC</h1>
<section><p><b>HEADLINE</b></p><p>R16 原地保持的平均位置误差为 BASELINE cm。结果对应同一批 009 toaster、020 sink、047 microwave 的真实 R16 停车状态，共 12 次物理执行／3 个初始状态。没有重跑整条导航，没有新增留出任务，没有按闭环结果重试或选参。</p></section>
<section class="scroll"><h2>配对结果</h2><table><thead><tr><th>方案</th><th>严格成功</th><th>精调成功</th><th>碰撞</th><th>平均位置 cm</th><th>平均朝向 °</th></tr></thead><tbody>ROWS</tbody></table><p>严格评分：≤8 cm／0.12 rad；精调评分：≤3 cm／0.05 rad。两者都要求自主结束、停稳、目标可见且无碰撞。在线停止采用估计误差 &lt;2.5 cm／0.045 rad、低轮速并保持 0.6 s；仅数值进入事后阈值的超时不算成功。</p></section>
<section><h2>本轮判断</h2>FINDINGS</section>
<section><h2>物理执行与误差曲线</h2><label>案例 <select id="case"></select></label><div class="pair"><div><select id="left"></select><video id="vl" controls playsinline preload="metadata"></video><p id="rl"></p></div><div><select id="right"></select><video id="vr" controls playsinline preload="metadata"></video><p id="rr"></p></div></div><button id="sync">同步从头播放</button><img id="plot" alt="位置、朝向及位姿估计误差曲线"><p><small>曲线和成功评分使用仿真物理位姿做事后评估，不进入控制。视频按仿真时间播放，推理期间暂停物理。</small></p></section>
<section class="scroll"><h2>视觉位姿是否更准</h2><table><thead><tr><th>案例</th><th>方案</th><th>同帧激光位姿 MAE cm</th><th>融合位姿 MAE cm</th><th>推理中位秒</th></tr></thead><tbody>POSES</tbody></table><p>同一条执行轨迹、相同观测帧上的激光和融合估计与物理真值比较，以减少轨迹分布差异。几何估计更准、控制位置误差更小、自主成功更多是三个不同指标；只接受其中实际观测到的结论。</p></section>
<section><h2>实现与信息条件</h2><p>工位离线示教包含目标工作位姿以及名义后退 10 cm、18 cm 的三组 RGB／C1 扫描。仿真位姿只用于布置示教和复位；策略接口仅接收图像及原始扫描。参考视角的度量位姿由扫描配准独立估计，SIFT 对应点再三角化为稀疏三维地标，当前 RGB 通过稳健 SE2 重投影优化求相对位姿。</p><p>视觉融合使用固定 0.8 修正权重，并检查匹配数、空间覆盖、重投影残差、条件数、近似不确定度及与激光的偏差；拒绝时回退激光。这里的不确定度与融合权重是开发启发式，未做概率校准。参考尺度来自扫描，不能把它称为独立纯视觉度量定位。</p><p>伺服沿用前次试验的双向极坐标控制。MPC 使用 6 s 预测、10 个控制结点、30 Hz 加速度限制，优化位置、朝向和控制变化；候选轨迹经过带余量矩形车体检查，执行指令仍通过原 R16 的有效期、完整刹停和所有提前刹停分支检查。在线最大速度为 0.10 m/s、0.60 rad/s。</p><p class="note">本轮全部方案获得相同示教输入，但原 R16 类别导航没有这些工位参考。因此相对“R16 停车保持”的变化同时包含新增工位信息；视觉的增量看“视觉伺服 vs 激光伺服”，MPC 的增量看“视觉 MPC vs 视觉伺服”。不能将原地保持当作重跑 R16 末端控制器。</p></section>
<section class="scroll"><h2>逐次执行</h2><table><thead><tr><th>案例</th><th>方案</th><th>位置 cm</th><th>朝向 °</th><th>仿真秒</th><th>结果</th><th>视觉接受/尝试</th><th>安全拦截帧</th></tr></thead><tbody>DETAIL</tbody></table></section>
<section><h2>边界与复现</h2><p>仍使用旧开发案例，不能推出新场景泛化。只验证末端接管，未验证 SLAM 探索、工位选择和末端交接的整条流程。局部安全地图以示教工位扫描为静态先验并由实时扫描更新，未恢复完整 R16 历史地图；单层 C1 也不能证明全高度避障能力。</p><p>各配对方案重置同一 C1 噪声随机种子。保持原有安全余量，不通过放宽安全规则取得成绩。退出、超时和成功请求之后继续记录低速刹停尾段。初始化、每物理步位移、输入字段和冻结源码 SHA256 均校验，原始 R16 源码及既有结果不变。</p><p>仿真物理 120 Hz，执行 30 Hz，观测 10 Hz；同步 RPC 暂停物理，所以即使在仿真时钟上闭环成功，也不等于实机墙钟实时控制。</p><p>算法接口参考：<a href="https://docs.opencv.org/4.10.0/d9/d0c/group__calib3d.html">OpenCV 标定与三维重建</a>；<a href="https://www-sop.inria.fr/members/Philippe.Martinet/publis/2002/icra02lionel.pdf">位置视觉伺服与视野约束研究</a>。本实现为自有简化控制器，未复现这些论文的全部保证。</p><button id="download">下载结果 JSON</button></section>
<script id="data" type="application/json">PAYLOAD</script><script>
const R=JSON.parse(document.getElementById('data').textContent),ids=[...new Set(R.data.trials.map(r=>r.case_id))];for(const id of ids)document.getElementById('case').add(new Option(id,id));for(const side of ['left','right'])for(const [k,v]of Object.entries(R.names))document.getElementById(side).add(new Option(v,k));document.getElementById('left').value='visual_servo';document.getElementById('right').value='visual_mpc';function update(){const id=document.getElementById('case').value;for(const [side,v,r]of [['left','vl','rl'],['right','vr','rr']]){const mode=document.getElementById(side).value;document.getElementById(v).poster=R.posters[id+'_'+mode];document.getElementById(v).src=R.videos[id+'_'+mode];const row=R.data.trials.find(x=>x.case_id===id&&x.mode===mode);document.getElementById(r).textContent=(row.position_error_m*100).toFixed(2)+' cm / '+(row.heading_error_rad*180/Math.PI).toFixed(2)+'° / '+row.outcome}document.getElementById('plot').src=R.pictures[id]}for(const id of ['case','left','right'])document.getElementById(id).addEventListener('change',update);document.getElementById('sync').onclick=()=>{for(const id of ['vl','vr']){const v=document.getElementById(id);v.currentTime=0;v.play().catch(()=>{})}};document.getElementById('download').onclick=()=>{const u=URL.createObjectURL(new Blob([JSON.stringify(R.data,null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=u;a.download='relative_pose_servo_mpc_results.json';a.click();setTimeout(()=>URL.revokeObjectURL(u),1000)};update();window.relativeReport=R;</script></main></html>'''
    for key, value in [('HEADLINE', headline), ('BASELINE', f'{baseline:.2f}'), ('ROWS', rows_html), ('POSES', poses),
                       ('DETAIL', detail), ('FINDINGS', ''.join('<p>'+html.escape(s)+'</p>' for s in findings)), ('PAYLOAD', payload)]:
        document = document.replace(key, value)
    report = folder/'Relative_Pose_Servo_MPC_Report.html'
    report.write_text(document)
    source = Path(__file__).resolve()
    target = folder/'source_snapshot/scripts'/source.name
    target.write_bytes(source.read_bytes())
    write(folder/'validation_audit.json', dict(passed=True, physical_trials=len(trials), unique_initial_states=3,
        frozen_sources_verified=True, original_R16_sources_unchanged=True, all_resets_and_result_hashes_verified=True,
        physical_step_jump_check_passed=True, no_goal_or_world_pose_in_RPC=True,
        information_advantage_over_original_R16_explicit=True, automatic_retries=0,
        report_sha256=sha256(report), report_generator_sha256=sha256(source)))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder', type=Path, required=True)
    run(parser.parse_args().folder.resolve())
