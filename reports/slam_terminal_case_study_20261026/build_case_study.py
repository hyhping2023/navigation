"""Read-only visualization of original R16 stops and archived terminal replay.

No simulation or policy is run. World pose is used only for post-hoc plotting.
The original SLAM final image is explicitly held as a reference, not presented
as a newly simulated baseline. Full original recordings retain their own clock.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import base64
import hashlib
import json
import subprocess
import numpy as np
import imageio_ffmpeg
from PIL import Image

DEST = Path(__file__).resolve().parent
ROOT = DEST.parents[1]
ORIGINAL = ROOT/'our_method/outputs/test_v76_r16_three_stage_10_20261024'
REFINED = ROOT/'our_method/outputs/recoverable_parking_mpc_20261026_v2'
CATEGORIES = {'sink': '水槽', 'microwave': '微波炉', 'toaster': '烤面包机', 'stove': '灶台'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def uri(path, mime):
    return 'data:'+mime+';base64,'+base64.b64encode(path.read_bytes()).decode()


def relative(states, goal):
    angle = goal['goal_yaw']
    rotation = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    xy = (states[:, 2:4]-goal['goal_xy'])@rotation.T*100
    q = states[:, 5:9]
    heading = np.arctan2(2*(q[:, 0]*q[:, 3]+q[:, 1]*q[:, 2]), 1-2*(q[:, 2]**2+q[:, 3]**2))
    heading = np.arctan2(np.sin(heading-angle), np.cos(heading-angle))
    return xy, heading


def phase(prediction, case_id):
    control = prediction.get('controller', {})
    if prediction.get('terminal') or prediction.get('phase', '').startswith('braking_after_terminal'):
        return '自主停车完成'
    if control.get('reason') == 'recovery_replan_requested':
        return '选择安全泊车路线'
    if control.get('stage_kind') == 'drive':
        if control.get('stage_gear', 0) < 0:
            return '后退至转向位置' if case_id == 'task_000047_a00' else '倒车驶向工位'
        return '前进驶向工位'
    if control.get('stage_kind') == 'turn':
        if control.get('stage_index') == 0:
            return '转向对准'
        if case_id == 'task_000047_a00' and control.get('stage_index') == 2:
            return '退让后转向'
        return '末端朝向对正'
    return '停稳与姿态确认'


def compress_original(case):
    src = ORIGINAL/'episodes'/case/'front_rgb.mp4'
    target = DEST/'media'/(case+'_original.mp4')
    target.parent.mkdir(exist_ok=True)
    if not target.exists():
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-v', 'error', '-y', '-i', str(src),
            '-an', '-vf', 'fps=10,scale=640:480', '-c:v', 'libx264', '-threads', '2',
            '-preset', 'fast', '-crf', '30', '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
            str(target)], check=True)
    return target


def build():
    manifest = json.loads((REFINED/'manifest.json').read_text())
    analysis = json.loads((REFINED/'analysis.json').read_text())
    cases = sorted(manifest['cases'], key=lambda c: c['id'])
    with ThreadPoolExecutor(max_workers=3) as pool:
        originals = dict(zip([c['id'] for c in cases], pool.map(compress_original, [c['id'] for c in cases])))
    rows, media, evidence = [], {}, []
    for case in cases:
        index = manifest['cases'].index(case)
        case_id = case['id']; goal = case['task']['target']
        old_ep = ORIGINAL/'episodes'/case_id
        new_ep = REFINED/f'eval_{index}'/'recoverable_mpc'
        before = json.loads((old_ep/'result.json').read_text())
        after = json.loads((new_ep/'result.json').read_text())
        old = np.load(old_ep/'trajectory.npz')['states']
        new = np.load(new_ep/'trajectory.npz')['states']
        observations = [json.loads(s) for s in (new_ep/'observations.jsonl').read_text().splitlines()]
        old_observations = [json.loads(s) for s in (old_ep/'observations.jsonl').read_text().splitlines()]
        old_xy, old_yaw = relative(old, goal)
        xy, heading = relative(new, goal)
        gap = float(np.linalg.norm(old[-1, 2:4]-new[0, 2:4]))
        yaw_gap = float(abs(np.arctan2(np.sin(old_yaw[-1]-heading[0]), np.cos(old_yaw[-1]-heading[0]))))
        assert gap <= .002 and yaw_gap <= .002
        assert np.isclose(np.linalg.norm(old_xy[-1])/100, before['position_error_m'])
        for name, value in after['hashes'].items():
            assert sha(new_ep/name) == value
        assert all(not o['oracle_sent_to_policy'] and not o['policy_prediction']['oracle_used_for_control']
                   for o in observations)
        details = next(r for r in analysis['trials'] if r['case_id'] == case_id and r['mode'] == 'recoverable_mpc')
        distance = np.linalg.norm(xy, axis=1)
        travelled = np.r_[0., np.cumsum(np.linalg.norm(np.diff(new[:, 2:4], axis=0), axis=1))]*100
        samples, segments = [], []
        for o in observations:
            t = o['time_s']; j = int(abs(new[:, 1]-t).argmin()); p = o['policy_prediction']
            label = phase(p, case_id)
            samples.append(dict(t=t, x=float(xy[j, 0]), y=float(xy[j, 1]), yaw=float(heading[j]),
                distance=float(distance[j]), heading_deg=float(abs(heading[j])*180/np.pi),
                path=float(travelled[j]), v=float(new[j, -2]), w=float(new[j, -1]), phase=label))
            if not segments or segments[-1]['label'] != label:
                if segments:
                    segments[-1]['end'] = t
                segments.append(dict(start=t, end=t, label=label))
        segments[-1]['end'] = float(new[-1, 1])
        original_samples = []
        for o in old_observations:
            t = o['time_s']; j = int(abs(old[:, 1]-t).argmin())
            stage = o['policy_prediction'].get('controller_state', {}).get('task_stage', {})
            original_samples.append(dict(t=t, x=float(old_xy[j, 0]), y=float(old_xy[j, 1]),
                yaw=float(old_yaw[j]), stage_index=stage.get('index'), stage_name=stage.get('name')))
        plans = details.get('parking_plans', [])
        targets = [p['target_in_station_frame'] for p in plans if p.get('reason') == 'committed_parking_path']
        record = dict(id=case_id, short=case_id.split('_')[1][-3:], category=goal['name'],
            name=CATEGORIES[goal['name']], before_cm=float(before['position_error_m']*100),
            after_cm=float(after['position_error_m']*100),
            before_yaw_deg=float(before['heading_error_rad']*180/np.pi),
            after_yaw_deg=float(after['heading_error_rad']*180/np.pi),
            original_duration=float(before['duration_sim_s']), original_frames=before['frames'],
            original_path_cm=float(before['path_length_m']*100),
            duration=float(after['duration_sim_s']), frames=after['frames'],
            path_cm=details['path_length_m']*100, reversals=details['direction_changes'],
            success=after['fine_success'], collision=bool(after['contacts'] or after['overlaps']),
            max_distance_cm=float(distance.max()), peak_time=float(new[distance.argmax(), 1]),
            start=xy[0].tolist()+[float(heading[0])], samples=samples, segments=segments,
            original_samples=original_samples, selected_targets=targets,
            handoff_position_difference_m=gap, handoff_yaw_difference_rad=yaw_gap,
            planning_peak_wall_s=max((p.get('planning_wall_s', 0.) for p in plans), default=0.))
        rows.append(record)
        old_last = sorted((old_ep/'rgb').glob('frame_*.png'))[-1]
        still = DEST/'media'/(case_id+'_original_stop.png')
        Image.open(old_last).convert('RGB').save(still)
        media[case_id] = dict(before=uri(still, 'image/png'),
            after=uri(new_ep/'front_rgb.mp4', 'video/mp4'),
            after_poster=uri(sorted((new_ep/'rgb').glob('frame_*.png'))[-1], 'image/png'),
            original_poster=uri(old_ep/'rgb/frame_000000.png', 'image/png'),
            original=uri(originals[case_id], 'video/mp4'))
        for path in [old_ep/'result.json', old_ep/'trajectory.npz', old_last, old_ep/'front_rgb.mp4',
                     new_ep/'result.json', new_ep/'trajectory.npz', new_ep/'observations.jsonl',
                     new_ep/'front_rgb.mp4', originals[case_id]]:
            evidence.append(dict(case=case_id, path=str(path.relative_to(ROOT)), bytes=path.stat().st_size, sha256=sha(path)))
    data = dict(cases=rows, mean_before_cm=float(np.mean([r['before_cm'] for r in rows])),
        mean_after_cm=float(np.mean([r['after_cm'] for r in rows])), evidence=evidence,
        protocol=dict(new_experiments_run=0, unique_archived_terminal_poses=6,
            whole_navigation_with_refinement_evaluated=False, globally_untouched_holdout=False,
            baseline_display='Actual original SLAM final image, held as an explicit reference; no new baseline simulation.',
            original_video='Independent original full-navigation clock; recompressed only, no speed change.',
            scoring_reference='Same original task station; planar robot-reference-point error, not object clearance.',
            fine_position_m=.03, fine_heading_rad=.05, oracle_used_for_control=False,
            attribution='Station teaching, relative localization, staged paths, recovery and MPC change together; MPC-only gain is not isolated.',
            physics_paused_during_inference=True))
    (DEST/'case_study_data.json').write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n')
    overview(rows)
    payload = json.dumps(dict(data=data, media=media, overview=uri(DEST/'overview.png', 'image/png')),
                         ensure_ascii=False, separators=(',', ':')).replace('</', '<\\/')
    template = (DEST/'case_study_template.html').read_text()
    report = DEST/'SLAM_Terminal_Case_Study.html'
    report.write_text(template.replace('__PAYLOAD__', payload))
    print(json.dumps(dict(cases=len(rows), before_cm=data['mean_before_cm'], after_cm=data['mean_after_cm'],
        report_bytes=report.stat().st_size, new_experiments=0), ensure_ascii=False))


def overview(rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    font = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    plt.rcParams['font.family'] = font.get_name()
    # Register the local font explicitly for a portable Chinese export.
    from matplotlib import font_manager
    font_manager.fontManager.addfont(font.get_file())
    fig, ax = plt.subplots(figsize=(11, 5.3))
    fig.subplots_adjust(left=.12, right=.97, top=.79, bottom=.17)
    y = np.arange(len(rows))
    ax.barh(y-.17, [r['before_cm'] for r in rows], height=.29, color='#bd8541', label='原 SLAM 三阶段停车')
    ax.barh(y+.17, [r['after_cm'] for r in rows], height=.29, color='#168b83', label='同停车位姿接管后的末端精调')
    for i, row in enumerate(rows):
        ax.text(row['before_cm']+.18, i-.17, f"{row['before_cm']:.2f}", va='center', fontsize=11, color='#845923')
        ax.text(row['after_cm']+.18, i+.17, f"{row['after_cm']:.2f}", va='center', fontsize=11, color='#0d6f68')
    ax.set_yticks(y, [r['short']+'  '+r['name'] for r in rows], fontsize=11)
    ax.invert_yaxis(); ax.set_xlim(0, 20); ax.set_xlabel('到原目标工位参考点的平面误差 / cm')
    ax.axvline(3, ls='--', lw=1, color='#84929e', label='3 cm 位置精度线')
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.55, .91),
               ncol=3, fontsize=9, frameon=False)
    ax.grid(axis='x', alpha=.14); ax.set_axisbelow(True)
    ax.spines[['top', 'right', 'left']].set_visible(False)
    fig.suptitle('原 SLAM 停车后，末端精调能让机器人更靠近参考工位', fontsize=15, fontweight='bold', y=.98)
    fig.text(.12, .025, '六个已观察归档末端位姿；新增了工位参考与精调模块。尚非完整导航联跑，也未隔离 MPC 独立贡献。', fontsize=8, color='#677581')
    fig.savefig(DEST/'overview.png', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    build()
