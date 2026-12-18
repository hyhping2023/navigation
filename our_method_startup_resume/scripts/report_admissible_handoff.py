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

NAMES = dict(restored_mpc='精确参考点 MPC', region_mpc='容差内可行停车集 MPC')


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
    for index,case in enumerate(manifest['cases']):
        for mode in NAMES:
            row=next(r for r in trials if r['case_id']==case['id'] and r['mode']==mode)
            observations=[json.loads(s)['policy_prediction'] for s in (folder/f'eval_{index}'/mode/'observations.jsonl').read_text().splitlines()]
            selection=[p['controller']['goal_selection'] for p in observations if 'goal_selection' in p['controller']]
            for choice in selection:
                target=np.asarray(choice['target_in_station_frame'])
                assert np.linalg.norm(target[:2])<=.02000001 and target[2]==0.
                assert choice['unchanged_online_tolerance_m']==.025 and choice['unchanged_scoring_tolerance_m']==.03
            row['selected_stopping_poses']=list({tuple(x['target_in_station_frame']) for x in selection})
            row['goal_selection_frames']=len(selection)
    data=dict(summary=summary,trials=trials,protocol=manifest['handoff_protocol'],
        physical_trials=len(trials),unique_initial_states=len(manifest['cases']),
        controller_frozen=True,thresholds_unchanged=True,original_R16_sources_unchanged=True)
    write(folder/'analysis.json',data)
    rows=''.join(f'<tr><td>{NAMES[mode]}</td><td>{s["strict_success"]}/3</td><td>{s["fine_success"]}/3</td>'
        f'<td>{s["collisions"]}/3</td><td>{s["mean_position_cm"]:.2f}</td><td>{s["mean_heading_deg"]:.2f}</td></tr>' for mode,s in summary.items())
    detail=''.join(f'<tr><td>{r["case_id"]}</td><td>{NAMES[r["mode"]]}</td><td>{r["position_error_m"]*100:.2f}</td>'
        f'<td>{np.rad2deg(r["heading_error_rad"]):.2f}</td><td>{r["duration_sim_s"]:.1f}</td><td>{html.escape(r["outcome"])}</td></tr>' for r in trials)
    payload=json.dumps(dict(data=data,names=NAMES,videos=videos,pictures=pictures,posters=posters),ensure_ascii=False,separators=(',',':')).replace('</','<\\/')
    template='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>原停车容差内的可行终点验证</title><style>body{margin:0;background:#f1f4f7;color:#1c2d42;font:16px/1.7 system-ui,sans-serif}main{max-width:1180px;margin:32px auto;padding:0 20px}h1{font-size:30px}h2{font-size:21px}section{background:white;border:1px solid #dce3ea;border-radius:12px;padding:22px;margin:20px 0}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:14px}td,th{text-align:left;border-bottom:1px solid #e4e8ed;padding:9px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:18px}video,img{width:100%;border-radius:7px}select,button{padding:8px;margin:8px 4px}@media(max-width:700px){.pair{grid-template-columns:1fr}main{padding:0 12px}h1{font-size:25px}section{padding:15px}}</style><main><small>2026-10-26 · 固定协议 · 无训练</small><h1>在原停车容差内选择可行终点</h1>
<section><p>两个方案沿用同一完整 SLAM 地图／原始扫描交接、MPC 时序修正、障碍代价、足迹和指令刹停检查。基线追踪精确工位参考；新方案仅从半径≤2 cm、相对朝向为零的固定候选中选地图允许的终点，并锁定到它不再安全为止。两组均禁用恢复与视觉融合，单独检验终点集合的作用。</p><p>在线停车仍要求估计误差&lt;2.5 cm／0.045 rad、低轮速保持0.6 s；事后精调仍要求≤3 cm／0.05 rad、自主完成、停稳、可见、无碰撞。评分始终相对于原始工位坐标，候选终点不替换评分目标。</p><p>SCOPE</p></section>
<section class="scroll"><h2>物理对照</h2><table><thead><tr><th>方案</th><th>严格成功</th><th>精调成功</th><th>碰撞</th><th>平均位置 cm</th><th>平均朝向 °</th></tr></thead><tbody>ROWS</tbody></table><p>平均误差包含失败执行；两组各3次，重复使用3个相同的初始状态。</p></section>
<section><select id="case"></select><div class="pair"><div><select id="left"></select><video id="vl" controls playsinline preload="metadata"></video><p id="rl"></p></div><div><select id="right"></select><video id="vr" controls playsinline preload="metadata"></video><p id="rr"></p></div></div><button id="sync">同步播放</button><img id="plot" alt="位置、朝向和估计误差曲线"></section>
<section class="scroll"><h2>逐次结果</h2><table><thead><tr><th>案例</th><th>方案</th><th>位置 cm</th><th>朝向 °</th><th>仿真秒</th><th>结果</th></tr></thead><tbody>DETAIL</tbody></table></section>
<section><p>所有候选都在原在线停车集合以内，没有放宽安全余量、改写原始任务坐标或重计历史评分。候选由当前因果地图查询选择，不使用事后真值。相机校准、单层C1、固定静态厨房和同步仿真仍限制结论；推理期间暂停物理，不代表实机墙钟实时。</p><button id="download">下载结果 JSON</button></section>
<script id="data" type="application/json">PAYLOAD</script><script>const R=JSON.parse(document.getElementById('data').textContent);for(const id of [...new Set(R.data.trials.map(r=>r.case_id))])document.getElementById('case').add(new Option(id,id));for(const side of ['left','right'])for(const [k,v]of Object.entries(R.names))document.getElementById(side).add(new Option(v,k));document.getElementById('left').value='restored_mpc';document.getElementById('right').value='region_mpc';function update(){const id=document.getElementById('case').value;for(const [side,v,r]of [['left','vl','rl'],['right','vr','rr']]){const mode=document.getElementById(side).value;document.getElementById(v).poster=R.posters[id+'_'+mode];document.getElementById(v).src=R.videos[id+'_'+mode];const row=R.data.trials.find(x=>x.case_id===id&&x.mode===mode);document.getElementById(r).textContent=(row.position_error_m*100).toFixed(2)+' cm / '+(row.heading_error_rad*180/Math.PI).toFixed(2)+'° / '+row.outcome}document.getElementById('plot').src=R.pictures[id]}for(const id of ['case','left','right'])document.getElementById(id).addEventListener('change',update);document.getElementById('sync').onclick=()=>{for(const id of ['vl','vr']){const v=document.getElementById(id);v.currentTime=0;v.play().catch(()=>{})}};document.getElementById('download').onclick=()=>{const u=URL.createObjectURL(new Blob([JSON.stringify(R.data,null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=u;a.download='admissible_stopping_set_results.json';a.click();setTimeout(()=>URL.revokeObjectURL(u),1000)};update();window.relativeReport=R;</script></main></html>'''
    scope=('此处是另三个R16既有开发案例的终端初始化：未用于本轮精调调参，仍属同厨房旧数据，不能称为整个工程全新的留出集。控制器在它们执行前已冻结，未按结果再调参。'
        if manifest['purpose']=='frozen_refinement_transfer_same_kitchen' else
        '此处仍使用009／020／047三个旧开发状态。新假设来自前一轮失败诊断，这是开发验证，不能视为独立留出成绩。')
    for key,value in [('ROWS',rows),('DETAIL',detail),('SCOPE',scope),('PAYLOAD',payload)]:template=template.replace(key,value)
    report=folder/'Admissible_Stopping_Set_Report.html';report.write_text(template)
    source=Path(__file__).resolve();(folder/'source_snapshot/scripts'/source.name).write_bytes(source.read_bytes())
    write(folder/'validation_audit.json',dict(passed=True,physical_trials=len(trials),unique_initial_states=3,
        all_source_and_result_hashes_verified=True,stopping_candidates_inside_original_thresholds=True,
        no_oracle_in_policy=True,original_R16_unchanged=True,report_sha256=sha256(report)))
    print(json.dumps(summary,ensure_ascii=False,indent=2));print(report)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--folder',type=Path,required=True)
    run(parser.parse_args().folder.resolve())
