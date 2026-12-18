"""Evidence-only narrated layouts: held real SLAM stop versus actual replay.

The held baseline and the extra end hold are explicitly labelled. No frames
are synthesized, and motion is replayed at its original 10 Hz simulation clock.
"""
from pathlib import Path
import json
import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import imageio_ffmpeg
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle

DEST = Path(__file__).resolve().parent
ROOT = DEST.parents[1]
FONT = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
font_manager.fontManager.addfont(FONT)
plt.rcParams['font.family'] = font_manager.FontProperties(fname=FONT).get_name()


def run(short, data, manifest):
    case = next(c for c in data['cases'] if c['short'] == short)
    index = next(i for i, c in enumerate(manifest['cases']) if c['id'] == case['id'])
    episode = ROOT/f'our_method/outputs/recoverable_parking_mpc_20261026_v2/eval_{index}/recoverable_mpc'
    frames = sorted((episode/'rgb').glob('frame_*.png'))
    fixed = Image.open(DEST/'media'/(case['id']+'_original_stop.png')).convert('RGB')
    samples = case['samples']; points = np.array([[s['x'], s['y']] for s in samples])
    times = np.array([s['t'] for s in samples]); distances = np.array([s['distance'] for s in samples])
    title_font = ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc', 23)
    font, small = ImageFont.truetype(FONT, 19), ImageFont.truetype(FONT, 17)
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 3.2), dpi=100)
    fig.subplots_adjust(left=.065, right=.975, bottom=.20, top=.86, wspace=.25)
    path_ax, error_ax = axes
    path_ax.plot(points[:, 0], points[:, 1], color='#c7ddd6', lw=2)
    path_ax.scatter(*points[0], s=40, color='#b87e37', label='原 SLAM 停车位姿', zorder=3)
    path_ax.add_patch(Circle((0, 0), 3, fill=False, ls='--', color='#8ea59b', lw=1))
    path_ax.scatter(0, 0, marker='+', color='#263d45', s=45)
    path_line, = path_ax.plot([], [], color='#118b82', lw=2.5, label='精调已执行轨迹')
    current, = path_ax.plot([], [], 'o', color='#118b82', ms=5)
    low = np.minimum(points.min(0), -3); high = np.maximum(points.max(0), 3)
    span = max(*(high-low), 12)
    path_ax.set(xlim=(low[0]-.1*span, high[0]+.1*span),
        ylim=(low[1]-.1*span, high[1]+.1*span), aspect='equal',
        title='俯视：到同一参考工位的位置变化', xlabel='纵向 / cm', ylabel='横向 / cm')
    path_ax.legend(loc='best', fontsize=8, frameon=False)
    error_ax.axhline(case['before_cm'], color='#b87e37', lw=1.5, label='原停车误差（固定参考）')
    error_ax.axhline(3, color='#8ea59b', ls='--', lw=1, label='3 cm位置精度线')
    error_ax.plot(times, distances, color='#c7ddd6', lw=1.5)
    error_line, = error_ax.plot([], [], color='#118b82', lw=2.5)
    cursor = error_ax.axvline(0, color='#78a49a', ls=':', lw=1)
    error_ax.set(xlim=(0, case['duration']), ylim=(0, max(case['max_distance_cm'], case['before_cm'])*1.18),
        title='误差随精调仿真时间变化', xlabel='精调仿真时间 / s', ylabel='到参考工位的误差 / cm')
    error_ax.legend(loc='upper right', fontsize=8, frameon=True,
                    facecolor='white', framealpha=.95, edgecolor='#dce5e6')
    for ax in axes:
        ax.grid(alpha=.16); ax.spines[['top', 'right']].set_visible(False)
    target = DEST/f'Case_{short}_SLAM_vs_Refinement.mp4'
    command = [imageio_ffmpeg.get_ffmpeg_exe(), '-v', 'error', '-y', '-f', 'rawvideo',
        '-pix_fmt', 'rgb24', '-s', '1280x960', '-r', '10', '-i', '-', '-an',
        '-c:v', 'libx264', '-threads', '2', '-preset', 'fast', '-crf', '23',
        '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(target)]
    encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
    for frame in range(len(frames)+15):
        i = min(frame, len(frames)-1); sample = samples[i]
        held = frame >= len(frames)
        path_line.set_data(points[:i+1, 0], points[:i+1, 1]); current.set_data([points[i, 0]], [points[i, 1]])
        error_line.set_data(times[:i+1], distances[:i+1]); cursor.set_xdata([times[i], times[i]])
        fig.canvas.draw(); plot = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3])
        canvas = Image.new('RGB', (1280, 960), '#f1f6f4'); draw = ImageDraw.Draw(canvas)
        draw.text((19, 7), f'{short} {case["name"]}｜原 SLAM 三阶段停车', font=title_font, fill='#9b682c')
        draw.text((19, 43), f'原停车误差 {case["before_cm"]:.2f} cm · 真实终帧固定显示', font=font, fill='#5d6870')
        draw.text((660, 7), '同停车位姿接管后｜末端精调实际录像', font=title_font, fill='#0e7e76')
        draw.text((660, 43), f'当前 {sample["distance"]:.2f} cm → 最终 {case["after_cm"]:.2f} cm', font=font, fill='#0e7e76')
        canvas.paste(fixed, (0, 80)); canvas.paste(Image.open(frames[i]).convert('RGB'), (640, 80))
        canvas.paste(plot, (0, 560))
        draw.text((24, 884), f'精调仿真时钟 {sample["t"]:.1f} / {case["duration"]:.1f} s  ｜  '+
            ('演示结束，保持终帧' if held else sample['phase'])+
            f'  ｜  累计路程 {sample["path"]:.1f} cm', font=font, fill='#213d46')
        note = ('先退到可转向位置，再一次换向驶入；最远距目标26.29 cm，最终1.66 cm。' if short == '047'
                else '对准后沿固定方向驶入，再对正朝向；没有反复切换前进和后退。')
        draw.text((24, 913), note, font=small, fill='#54746f')
        draw.text((24, 938), '左侧为原真实停车终帧的说明性参考；右侧为归档末端接管，非从任务起点连续联跑。',
                  font=small, fill='#70818a')
        encoder.stdin.write(canvas.tobytes())
    encoder.stdin.close()
    if encoder.wait() != 0:
        raise RuntimeError('Video encoder failed')
    plt.close(fig)
    print(json.dumps(dict(case=case['id'], path=str(target), encoded_frames=len(frames)+15,
                          actual_recording_frames=len(frames), added_explicit_end_hold_frames=15)), flush=True)


if __name__ == '__main__':
    data = json.loads((DEST/'case_study_data.json').read_text())
    manifest = json.loads((ROOT/'our_method/outputs/recoverable_parking_mpc_20261026_v2/manifest.json').read_text())
    for short in ['020', '047']:
        run(short, data, manifest)
