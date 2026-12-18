"""Validate a recorded episode and compose a video from its actual sensor frames."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


def compose(episode: Path, ffmpeg: str) -> dict:
    """Validate timestamps and saved modalities, then produce an annotated MP4."""
    report = json.loads((episode / 'episode.json').read_text())
    frames = [json.loads(line) for line in (episode / 'frames.jsonl').read_text().splitlines()]
    times = np.array([item['time_s'] for item in frames])
    if len(frames) < 30 or not np.allclose(np.diff(times), 0.1, atol=1e-7):
        raise RuntimeError('Insufficient frames or unexpected observation time intervals')
    trajectory = np.load(episode / 'trajectory.npz')
    states = trajectory['states']
    if not np.allclose(np.diff(states[:, 1]), 1 / 120, atol=1e-7):
        raise RuntimeError('Unexpected physical-state time intervals')
    for item in frames:
        row = states[item['physics_step']]
        if not np.allclose(row[2:5], item['position_m'], atol=1e-6):
            raise RuntimeError('Image metadata and recorded physical state disagree')
    names = [f'frame_{i:05d}.png' for i in range(len(frames))]
    for modality in ['rgb', 'depth_mm', 'third_person']:
        if sorted(path.name for path in (episode / modality).glob('frame_*.png')) != names:
            raise RuntimeError(f'Non-contiguous or missing {modality} frames')
    videos = episode / 'videos'
    videos.mkdir(exist_ok=True)
    output = videos / 'l1_recording_demo.mp4'
    font_path = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
    title_font = ImageFont.truetype(font_path, 25)
    normal_font = ImageFont.truetype(font_path, 20)
    small_font = ImageFont.truetype(font_path, 16)
    command = [ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo',
               '-vcodec', 'rawvideo', '-s', '1280x720', '-pix_fmt', 'rgb24', '-r', '10',
               '-i', '-', '-an', '-c:v', 'libx264', '-preset', 'fast', '-crf', '19',
               '-pix_fmt', 'yuv420p', '-movflags', '+faststart', '-threads', '4', str(output)]
    selected = {0: 'demo_start.png', len(frames) // 2: 'demo_middle.png', len(frames) - 1: 'demo_end.png'}
    depth_valid_fractions = []
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        for index, metadata in enumerate(frames):
            name = names[index]
            rgb = Image.open(episode / 'rgb' / name).convert('RGB')
            third = Image.open(episode / 'third_person' / name).convert('RGB')
            depth = np.asarray(Image.open(episode / 'depth_mm' / name))
            valid = depth > 0
            depth_valid_fractions.append(float(valid.mean()))
            value = np.clip(depth.astype(np.float32) / 8000, 0, 1)
            color = np.stack([np.clip(1.5 - np.abs(4 * value - 3), 0, 1),
                              np.clip(1.5 - np.abs(4 * value - 2), 0, 1),
                              np.clip(1.5 - np.abs(4 * value - 1), 0, 1)], axis=-1)
            color[~valid] = 0
            depth_view = Image.fromarray((color * 255).astype(np.uint8))
            canvas = Image.new('RGB', (1280, 720), (17, 22, 30))
            canvas.paste(third.resize((960, 540), Image.Resampling.LANCZOS), (0, 58))
            # The small presentation panel also needs spatial antialiasing for fine blinds.
            rgb_preview = rgb.resize((320, 240), Image.Resampling.BOX).filter(ImageFilter.GaussianBlur(0.5))
            canvas.paste(rgb_preview, (960, 58))
            canvas.paste(depth_view.resize((320, 240), Image.Resampling.NEAREST), (960, 338))
            draw = ImageDraw.Draw(canvas)
            draw.text((16, 14), 'L1 Kitchen | Physics Recording Demo', font=title_font, fill=(240, 245, 250))
            draw.text((780, 20), 'Estimated chassis parameters | 10 Hz RGB-D', font=small_font, fill=(251, 197, 105))
            draw.text((971, 306), 'Front RGB | 640 x 480', font=small_font, fill=(225, 235, 245))
            draw.text((971, 581), 'Depth 0.2-8 m | black = invalid', font=small_font, fill=(225, 235, 245))
            phase = metadata['phase'].replace('_', ' ')
            draw.text((16, 615), f"t = {metadata['time_s']:5.1f} s   |   {phase}", font=normal_font, fill=(240, 245, 250))
            draw.text((690, 615), f"Goal distance: {metadata['distance_to_goal_m']:.3f} m", font=normal_font, fill=(128, 219, 208))
            v, w = metadata['command_vw']
            x, y, _ = metadata['position_m']
            draw.text((16, 650), f'Command: v={v:+.3f} m/s, w={w:+.3f} rad/s     Position: ({x:+.3f}, {y:+.3f}) m',
                      font=normal_font, fill=(205, 218, 232))
            draw.text((16, 689), report.get('render_description', 'Wheel-joint drive; no base pose writes during execution. One short feedback-controlled task.'),
                      font=small_font, fill=(162, 177, 195))
            if index in selected:
                canvas.save(videos / selected[index])
            process.stdin.write(canvas.tobytes())
        process.stdin.close()
        if process.wait(timeout=60) != 0:
            raise RuntimeError('Video encoding failed')
    except BaseException:
        process.kill()
        process.wait()
        raise
    subprocess.run([ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-framerate', '10',
                    '-i', str(episode / 'rgb/frame_%05d.png'), '-an', '-c:v', 'libx264',
                    '-crf', '18', '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
                    '-threads', '4', str(videos / 'front_rgb.mp4')], check=True, timeout=60)
    subprocess.run([ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-i', str(output),
                    '-filter_complex', 'fps=6,scale=768:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer',
                    '-loop', '0', '-threads', '4', str(videos / 'demo_preview.gif')], check=True, timeout=60)
    validation = {
        'episode_id': report['episode_id'], 'outcome': report['outcome'], 'frames': len(frames),
        'physics_states': len(states), 'observation_intervals_s': [float(np.diff(times).min()), float(np.diff(times).max())],
        'state_rate_hz': 120, 'control_rate_hz': 30, 'observation_rate_hz': 10,
        'modalities_complete': True, 'frame_to_state_alignment_pass': True,
        'rgb_presentation_panel': '320x240 area resize with sigma=0.5px low-pass; front_rgb.mp4 retains full 640x480 images',
        'minimum_valid_depth_fraction': min(depth_valid_fractions),
        'position_error_m': report['position_error_m'], 'heading_error_deg': report['heading_error_deg'],
        'contact_reports_received': report['contact_reports_received'],
        'obstacle_contacts': report['obstacle_contacts'], 'obstacle_overlaps': report['obstacle_overlap_paths'],
        'combined_video': str(output), 'preview_gif': str(videos / 'demo_preview.gif'),
        'front_video': str(videos / 'front_rgb.mp4'),
        'limitations': report['parameters']['limitations'],
    }
    (videos / 'video_validation.json').write_text(json.dumps(validation, indent=2) + '\n')
    print(json.dumps(validation, indent=2))
    return validation


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episode', type=Path, required=True)
    parser.add_argument('--ffmpeg', default=shutil.which('ffmpeg'))
    args = parser.parse_args()
    if not args.ffmpeg:
        parser.error('Specify --ffmpeg or install ffmpeg on PATH')
    compose(args.episode, args.ffmpeg)
