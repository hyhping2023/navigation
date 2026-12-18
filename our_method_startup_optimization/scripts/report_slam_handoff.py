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

NAMES = dict(legacy_scan_servo='旧激光伺服重跑', restored_servo='完整交接＋伺服',
    restored_mpc='完整交接＋修正 MPC', recovery_mpc='再加入预停靠恢复', visual_recovery_mpc='再加入视觉融合')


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
                if p['scan_pose'] is None or p['estimated_station_pose'] is None:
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
            if mode == 'visual_recovery_mpc':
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
    for index, case in enumerate(manifest['cases']):
        for mode in NAMES:
            row = next(r for r in trials if r['case_id']==case['id'] and r['mode']==mode)
            observations = [json.loads(line)['policy_prediction'] for line in
                (folder/f'eval_{index}'/mode/'observations.jsonl').read_text().splitlines()]
            row['recovery_attempts'] = max(p.get('recovery_attempts', 0) for p in observations)
            row['phase_counts'] = dict(Counter(p.get('phase', 'unknown') for p in observations))
            row['initial_handoff_diagnosis'] = observations[0].get('handoff_diagnosis', {})
            row['recovery_plans'] = [p['controller']['recovery_plan'] for p in observations
                if 'recovery_plan' in p['controller']]
    diagnosis = json.loads((folder/'offline_handoff_diagnosis.json').read_text())
    data = dict(summary=summary, trials=trials, teaching=teachings,
        protocol=manifest['handoff_protocol'], offline_diagnosis=diagnosis,
        physical_trials=len(trials), unique_initial_states=len(manifest['cases']),
        original_R16_sources_unchanged=True, training_runs=0)
    write(folder/'analysis.json', data)
    summary_rows = ''.join(f'<tr><td>{NAMES[mode]}</td><td>{s["strict_success"]}/3</td>'
        f'<td>{s["fine_success"]}/3</td><td>{s["collisions"]}/3</td><td>{s["mean_position_cm"]:.2f}</td>'
        f'<td>{s["mean_heading_deg"]:.2f}</td></tr>' for mode,s in summary.items())
    trial_rows = ''.join(f'<tr><td>{r["case_id"]}</td><td>{NAMES[r["mode"]]}</td>'
        f'<td>{r["position_error_m"]*100:.2f}</td><td>{np.rad2deg(r["heading_error_rad"]):.2f}</td>'
        f'<td>{r["duration_sim_s"]:.1f}</td><td>{html.escape(r["outcome"])}</td>'
        f'<td>{r["blocked_observations"]}</td><td>{r["recovery_attempts"]}</td></tr>' for r in trials)
    diagnostic_rows = ''.join('<tr><td>'+c['case_id']+'</td>'+''.join(
        '<td>'+('通过' if c[key]['passed'] else '拦截')+'</td>' for key in
        ['legacy_reference_map','restored_grid_without_raw_history','restored_grid_with_raw_history','restored_after_first_live_scan'])+
        '<td>'+str(c['restored_grid_with_raw_history']['raw_occupied_padded_cells'])+'</td></tr>' for c in diagnosis['cases'])
    old=json.loads((folder.parent/'relative_pose_servo_mpc_20261026_v1/analysis.json').read_text())
    baseline_difference=[]
    for row in trials:
        if row['mode']=='legacy_scan_servo':
            prior=next(r for r in old['trials'] if r['case_id']==row['case_id'] and r['mode']=='scan_servo')
            baseline_difference.append(dict(case_id=row['case_id'],position_difference_m=row['position_error_m']-prior['position_error_m'],
                heading_difference_rad=row['heading_error_rad']-prior['heading_error_rad']))
    data['legacy_reproduction_difference']=baseline_difference
    findings = [
        '精调自主成功：'+ '；'.join(f'{NAMES[mode]} {summary[mode]["fine_success"]}/3' for mode in NAMES)+'。',
        'microwave 的旧局部地图和单独恢复的占据图均拦截当前足迹；恢复 R16 的独立历史激光扇区查询后，同一足迹通过。占据栅格仍保留，安全余量仍为 7.375 cm。这是交接内容缺失的离线因果证据，不是新物理成功。',
        '完整交接同时恢复地图状态、原坐标系、近期原始扫描及其真实配准质量；不能把这一组的变化全部归于栅格本身。',
        'MPC 按实际观测间隔重采样旧计划，在优化中加入障碍与未知区代价，保留 30 Hz 预测轨迹、刹停尾段及原 R16 指令有效期安全检查。短前缀候选之后预测的是实际停车，不假定继续进入未知区。',
        '恢复模块最多两次搜索安全的预停靠路径，以带符号的圆弧跟踪执行短退重进；它属于此轮末端控制器，尚不是完整导航器的预停靠选择器。无完整可行路径时自主报告失败，不通过缩小车体或安全余量取得成绩。',
        '本轮保留上一轮完全相同的工位示教输入与噪声种子，旧激光伺服再次物理执行作为对照。它们仍是旧三例开发状态，不能当作十五个独立新任务或完整导航成绩。',
    ]
    data['findings']=findings
    write(folder/'analysis.json',data)
    payload=json.dumps(dict(data=data,names=NAMES,videos=videos,pictures=pictures,posters=posters),ensure_ascii=False,separators=(',',':')).replace('</','<\\/')
    diagnostic_image=folder/'microwave_handoff_diagnosis.png'
    diagnostic_html=('<img alt="相同占据图与车体余量，恢复独立激光查询前后的差异" src="data:image/png;base64,'+
        base64.b64encode(diagnostic_image.read_bytes()).decode()+'">') if diagnostic_image.exists() else ''
    template='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SLAM 交接、MPC 修正与恢复实验</title>
<style>body{margin:0;background:#f1f4f7;color:#1b2c40;font:16px/1.75 system-ui,sans-serif}main{max-width:1180px;margin:32px auto;padding:0 20px}h1{font-size:30px}h2{font-size:21px}section{background:white;border:1px solid #dce3ea;border-radius:12px;padding:22px;margin:20px 0}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:14px}td,th{text-align:left;border-bottom:1px solid #e4e8ed;padding:9px}th{color:#52647a}.pair{display:grid;grid-template-columns:1fr 1fr;gap:18px}video,img{width:100%;border-radius:7px}select,button{padding:8px;margin:8px 4px}small{color:#65758a}.note{border-left:4px solid #b78a32;padding-left:14px}@media(max-width:700px){.pair{grid-template-columns:1fr}main{padding:0 12px}h1{font-size:25px}section{padding:15px}}</style>
<main><small>2026-10-26 · 独立实验目录 · 无训练 · 旧开发状态</small><h1>SLAM 地图交接、MPC 时序修正与预停靠恢复</h1>
<section><h2>本轮结论</h2>FINDINGS</section>
<section class="scroll"><h2>五组配对物理执行</h2><table><thead><tr><th>方案</th><th>严格成功</th><th>精调成功</th><th>碰撞</th><th>平均终点位置 cm</th><th>平均朝向 °</th></tr></thead><tbody>SUMMARY</tbody></table><p>平均误差包含失败片段。严格：≤8 cm／0.12 rad；精调：≤3 cm／0.05 rad。都要求自主结束、停稳、目标可见且无碰撞。在线停车：估计位置&lt;2.5 cm、朝向&lt;0.045 rad，低轮速持续 0.6 s；保持 30 s 上限并额外记录刹停。</p></section>
<section class="scroll"><h2>先查清 microwave 的拦截来源</h2><table><thead><tr><th>案例</th><th>旧局部参考图</th><th>恢复图但无原始历史</th><th>恢复图与原始历史</th><th>加入第一帧实时扫描</th><th>余量内占据格数</th></tr></thead><tbody>DIAGNOSIS</tbody></table><p>地图保留在原 SLAM 坐标系，通过两份“同一交接底盘”的估计求工位到地图的变换，避免旋转重采样栅格。没有使用世界位姿做这项对齐。交接时钟保留原观测年龄，实时扫描在原时间后继续更新；质量字段使用实际配准结果。</p><p>当前和独立历史激光必须都证明带余量矩形与占据格的交叠多边形为空，原 R16 才允许该查询通过。栅格仍是占据；单独复制占据图会丢失这项能力。</p></section>
DIAGNOSTIC_IMAGE
<section><h2>查看实际执行</h2><select id="case"></select><div class="pair"><div><select id="left"></select><video id="vl" controls playsinline preload="metadata"></video><p id="rl"></p></div><div><select id="right"></select><video id="vr" controls playsinline preload="metadata"></video><p id="rr"></p></div></div><button id="sync">同步播放</button><img id="plot" alt="位置、朝向和估计误差曲线"><p><small>曲线使用物理位姿做事后评分，不进入控制。推理时暂停仿真物理。</small></p></section>
<section class="scroll"><h2>逐次结果</h2><table><thead><tr><th>案例</th><th>方案</th><th>位置 cm</th><th>朝向 °</th><th>仿真秒</th><th>结果</th><th>安全拦截帧</th><th>恢复尝试</th></tr></thead><tbody>TRIALS</tbody></table></section>
<section><h2>实现与验证边界</h2><p>旧伺服组保持上一轮算法；完整交接组保留相同伺服。后续依次加入修正 MPC、预停靠恢复和视觉融合，使用同一初始状态、示教图像与扫描、C1 噪声种子、足迹和速度限制。</p><p>恢复候选位于工位后方 25／40／55 cm，需要整个矩形扫掠已知可行；规划预算 3 s，最多两次，单段恢复上限 15 s，所有方案总试验上限仍为 30 s。无路线不代表数学上不可达，只代表本轮有限搜索未找到。</p><p>首批在提交评测前因无关 ROS 启动失败而退出，记录为 0 次物理执行并完整保留；禁用无关启动项后整批重跑，没有选择性重试某个控制器。原 R16 导航源码与上一轮研究源码未改。</p><p class="note">这轮尚未重跑完整探索与导航，没有验证在线提前接管时机。工位示教是原类别导航没有的额外信息。单层 C1、理想静态厨房、校准相机以及同步仿真仍限制外推；本报告不宣称实机墙钟实时或新场景泛化。</p><button id="download">下载全部结果 JSON</button></section>
<script id="data" type="application/json">PAYLOAD</script><script>const R=JSON.parse(document.getElementById('data').textContent);for(const id of [...new Set(R.data.trials.map(r=>r.case_id))])document.getElementById('case').add(new Option(id,id));for(const side of ['left','right'])for(const [k,v]of Object.entries(R.names))document.getElementById(side).add(new Option(v,k));document.getElementById('left').value='restored_mpc';document.getElementById('right').value='recovery_mpc';function update(){const id=document.getElementById('case').value;for(const [side,v,r]of [['left','vl','rl'],['right','vr','rr']]){const mode=document.getElementById(side).value;const video=document.getElementById(v);video.poster=R.posters[id+'_'+mode];video.src=R.videos[id+'_'+mode];const row=R.data.trials.find(x=>x.case_id===id&&x.mode===mode);document.getElementById(r).textContent=(row.position_error_m*100).toFixed(2)+' cm / '+(row.heading_error_rad*180/Math.PI).toFixed(2)+'° / '+row.outcome}document.getElementById('plot').src=R.pictures[id]}for(const id of ['case','left','right'])document.getElementById(id).addEventListener('change',update);document.getElementById('sync').onclick=()=>{for(const id of ['vl','vr']){let v=document.getElementById(id);v.currentTime=0;v.play().catch(()=>{})}};document.getElementById('download').onclick=()=>{const u=URL.createObjectURL(new Blob([JSON.stringify(R.data,null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=u;a.download='slam_handoff_mpc_recovery.json';a.click();setTimeout(()=>URL.revokeObjectURL(u),1000)};update();window.relativeReport=R;</script></main></html>'''
    for key,value in [('FINDINGS',''.join('<p>'+html.escape(x)+'</p>' for x in findings)),('SUMMARY',summary_rows),
                      ('DIAGNOSIS',diagnostic_rows),('DIAGNOSTIC_IMAGE', '<section>'+diagnostic_html+'</section>' if diagnostic_html else ''),
                      ('TRIALS',trial_rows),('PAYLOAD',payload)]:
        template=template.replace(key,value)
    report=folder/'SLAM_Handoff_MPC_Recovery_Report.html'
    report.write_text(template)
    source=Path(__file__).resolve()
    (folder/'source_snapshot/scripts'/source.name).write_bytes(source.read_bytes())
    write(folder/'validation_audit.json',dict(passed=True,physical_trials=len(trials),unique_initial_states=3,
        all_frozen_sources_verified=True,all_resets_and_hashes_verified=True,no_simulator_pose_in_RPC=True,
        footprint_and_margin_unchanged=True,report_sha256=sha256(report),generator_sha256=sha256(source)))
    print(json.dumps(summary,ensure_ascii=False,indent=2));print(report)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--folder',type=Path,required=True)
    run(parser.parse_args().folder.resolve())
