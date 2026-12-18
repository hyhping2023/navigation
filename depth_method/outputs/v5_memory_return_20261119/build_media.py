"""Compose actual closed-loop RGB/depth/consumed SAM/causal map evidence."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from matplotlib import colormaps
from PIL import Image, ImageDraw, ImageFont


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--case', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--label', default='v29 actual closed loop')
    args = parser.parse_args()
    case, dest = args.case.resolve(), args.output.resolve()
    import sys
    sys.path.insert(0, str(case / 'source_snapshot/depth_method'))
    from rgbd_v4.navigation_diagnostics import read_decisions
    rows = list(read_decisions(case / 'decisions.jsonl'))
    if (case / 'result.json').exists():
        assert json.loads((case / 'result.json').read_text())['frames'] == len(rows)
    else:
        progress = json.loads((case / 'progress.json').read_text())
        control = json.loads((case / 'control_execution.json').read_text())
        assert control['status'] == 'completed'
        assert progress['frames'] == len(rows)
        assert rows[-1]['observation_sequence'] == len(rows) - 1
        assert all((case / 'rgb' / f'{i:06d}.png').exists() and
                   (case / 'depth_f32' / f'{i:06d}.npy').exists() for i in range(len(rows)))
    map_ids = np.array(sorted(int(p.stem) for p in (case / 'maps').glob('*.npz')))
    assert len(rows) and len(map_ids)
    dest.parent.mkdir(parents=True, exist_ok=True)
    assert not dest.exists(), 'Keep earlier media attempts'
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error',
           '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '960x360', '-r', '5',
           '-i', '-', '-an', '-c:v', 'libvpx-vp9', '-deadline', 'realtime',
           '-cpu-used', '6', '-crf', '36', '-b:v', '0', '-pix_fmt', 'yuv420p',
           '-threads', '2', str(dest)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 11)
    selected = list(range(0, len(rows), 2))
    if selected[-1] != len(rows) - 1:
        selected.append(len(rows) - 1)
    alignment, last_sam, last_map, sam_image, maps = [], None, None, None, None
    for seq in selected:
        row = rows[seq]
        assert row['observation_sequence'] == seq
        stamp, pose = row['observation_time_s'], np.array(row['estimated_pose_se2'])
        canvas = Image.new('RGB', (960, 360), (12, 20, 30))
        rgb = Image.open(case / 'rgb' / f'{seq:06d}.png').convert('RGB')
        canvas.paste(rgb.resize((640, 360)), (0, 0))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle((0, 0, 639, 33), fill=(12, 20, 30))
        draw.text((7, 2), f'{args.label} | {stamp:.1f}s | {row["goal_category"]} stage {row["stage"]}', font=font, fill='white')
        draw.text((7, 18), row['status'], font=font, fill=(255, 208, 100))
        depth = np.load(case / 'depth_f32' / f'{seq:06d}.npy')
        valid = np.isfinite(depth) & (depth > 0)
        scaled = np.clip(np.nan_to_num(depth, nan=3., posinf=3., neginf=0.) / 3., 0., 1.)
        colored = (colormaps['turbo'](scaled)[..., :3] * 255).astype(np.uint8)
        colored[~valid] = 0
        canvas.paste(Image.fromarray(colored).resize((160, 140)), (640, 25))
        draw.text((644, 5), 'Depth now (0-3m)', font=font, fill='white')
        consumed = [s for s in row['v4']['semantic_sources']
                    if s.get('accepted') and s['sequence'] <= seq]
        sam = max((s['sequence'] for s in consumed), default=None)
        if sam is not None:
            if sam != last_sam:
                preview = np.asarray(Image.open(case / 'rgb' / f'{sam:06d}.png').convert('RGB')).copy()
                with np.load(case / 'inference' / f'{sam:06d}.response.npz') as data:
                    for mask in data['masks']:
                        preview[mask] = (preview[mask] * .45 + np.array([0., 255., 230.]) * .55).astype(np.uint8)
                sam_image = Image.fromarray(preview).resize((160, 140))
                last_sam = sam
            canvas.paste(sam_image, (800, 25))
            draw.text((804, 5), f'SAM src {sam/10:.1f}s', font=font, fill='white')
            draw.text((804, 170), f'age {stamp-sam/10:.1f}s', font=font, fill=(255, 208, 100))
        else:
            draw.text((804, 5), 'SAM not consumed', font=font, fill='white')
        prior = map_ids[map_ids <= seq]
        assert len(prior), 'No future map allowed'
        index = int(prior[-1])
        if index != last_map:
            with np.load(case / 'maps' / f'{index:06d}.npz') as data:
                maps = {k: data[k].copy() for k in ('origin', 'resolution',
                        'v4_local_free', 'v4_local_occupied', 'v4_longterm_free', 'v4_longterm_occupied')}
                objects = json.loads(str(data['v5_semantic_objects_json'])) if 'v5_semantic_objects_json' in data else []
            last_map = index
        cell = np.floor((pose[:2] - maps['origin']) / float(maps['resolution'])).astype(int)
        for col, (label, prefix) in enumerate((('Recent', 'v4_local'), ('Long-term', 'v4_longterm'))):
            free, occupied = maps[prefix + '_free'], maps[prefix + '_occupied']
            pixels = np.full((*free.shape, 3), 70, np.uint8)
            pixels[free], pixels[occupied] = (34, 80, 72), (225, 85, 62)
            view = Image.fromarray(np.flipud(pixels.transpose(1, 0, 2)))
            x, y = int(cell[0]), free.shape[1] - 1 - int(cell[1])
            view = view.crop((x - 48, y - 48, x + 48, y + 48)).resize((160, 160))
            marker = ImageDraw.Draw(view)
            if col == 1:
                colors = {'board':'#ffbd72', 'sink':'#8ee1ff', 'fridge':'#e0b1ff'}
                for obj in objects:
                    label = obj['label']
                    position = obj['center_xy'] if obj['center_xy'] is not None else obj['view_xy']
                    xy = (np.asarray(position) - maps['origin']) / float(maps['resolution'])
                    u, v = 80+(xy[0]-cell[0])*160/96, 80-(xy[1]-cell[1])*160/96
                    if not 2<=u<=157 or not 2<=v<=157:
                        continue
                    color = colors.get(label, '#d1d1ce')
                    if obj['center_xy'] is None:
                        angle = obj['bearing_rad']
                        marker.line((u,v,u+8*np.cos(angle),v-8*np.sin(angle)),fill=color,width=1)
                    else:
                        marker.ellipse((u-2,v-2,u+2,v+2),fill=color)
                        if label in colors:
                            marker.text((u+3,v-8),label,font=font,fill=color,stroke_width=1,stroke_fill='black')
            marker.ellipse((76, 76, 84, 84), fill='yellow')
            tip = (80 + 14*np.cos(pose[2]), 80 - 14*np.sin(pose[2]))
            marker.line((80, 80, *tip), fill='yellow', width=2)
            canvas.paste(view, (640 + 160*col, 200))
            draw.text((644 + 160*col, 185), f'{label} {index/10:.1f}s', font=font, fill='white')
        proc.stdin.write(np.asarray(canvas).tobytes())
        alignment.append(dict(sequence=seq, time_s=stamp, sam_source_sequence=sam, map_source_sequence=index))
    proc.stdin.close()
    assert proc.wait() == 0
    assert all((r['sam_source_sequence'] is None or r['sam_source_sequence'] <= r['sequence'])
               and r['map_source_sequence'] <= r['sequence'] for r in alignment)
    receipt = dict(passed=True, scope='Actual frozen-policy execution; consumed original SAM and causal maps',
                   case=str(case), frames=len(selected), fps=5, width=960, height=360,
                   duration_s=len(selected)/5, original_frames=len(rows),
                   final_sensor_time_s=rows[-1]['observation_time_s'],
                   video_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(), alignment=alignment)
    dest.with_suffix('.validation.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({k: v for k, v in receipt.items() if k != 'alignment'}))


if __name__ == '__main__':
    main()
