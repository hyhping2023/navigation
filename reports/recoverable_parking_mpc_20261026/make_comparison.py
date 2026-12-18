"""Paired genuine RGB recordings at their original simulation timestamps."""
from pathlib import Path
import json
import subprocess
import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

DEST = Path(__file__).resolve().parent
ROOT = DEST.parents[1]
EPISODES = [ROOT/'our_method/outputs/staged_parking_mpc_20261026_v1/eval_2/restored_mpc',
            ROOT/'our_method/outputs/recoverable_parking_mpc_20261026_v2/eval_0/recoverable_mpc']


def run():
    frames = [sorted((ep/'rgb').glob('frame_*.png')) for ep in EPISODES]
    results = [json.loads((ep/'result.json').read_text()) for ep in EPISODES]
    observations = [[json.loads(x) for x in (ep/'observations.jsonl').read_text().splitlines()]
                    for ep in EPISODES]
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 19)
    small = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 15)
    target = DEST/'task_000047_before_after.mp4'
    process = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), '-v', 'error', '-y',
        '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '1280x608', '-r', '10', '-i', '-',
        '-an', '-c:v', 'libx264', '-preset', 'fast', '-crf', '23', '-pix_fmt', 'yuv420p',
        '-movflags', '+faststart', str(target)], stdin=subprocess.PIPE)
    stages = {0: 'ALIGN BEFORE RETREAT', 1: 'REVERSE TO TURN SPACE',
              2: 'TURN IN FREE SPACE', 3: 'APPROACH', 4: 'FINAL ALIGNMENT'}
    for index in range(max(map(len, frames))):
        canvas = Image.new('RGB', (1280, 608), '#172638'); draw = ImageDraw.Draw(canvas)
        for side, listing in enumerate(frames):
            x, local = side*640, min(index, len(listing)-1)
            held = index >= len(listing)
            draw.text((x+16, 6), ['ORIGINAL FREE MPC (ARCHIVED)', 'STAGED MPC + BOUNDED RECOVERY'][side],
                      font=font, fill=['#f6c77b', '#88d4bc'][side])
            result = results[side]
            label = f"{result['duration_sim_s']:.1f}s | {result['position_error_m']*100:.2f}cm final | {result['outcome']}"
            draw.text((x+16, 32), label, font=small, fill='white')
            control = observations[side][local]['policy_prediction']['controller']
            phase = 'FREE REPLANNING' if side == 0 else stages.get(control.get('stage_index'), 'PLAN / STOP')
            if held:
                phase = 'FINAL FRAME HELD'
            draw.text((x+16, 54), 'Phase: '+phase, font=small, fill='white')
            canvas.paste(Image.open(listing[local]).convert('RGB'), (x, 80))
            draw.text((x+16, 562), f't = {local/10:.1f}s (simulation time)', font=small, fill='white')
            if side == 1:
                draw.text((x+16, 584), 'Planned retreat: max 26.3cm from goal; then 1 gear change.',
                          font=small, fill='#88d4bc')
        process.stdin.write(canvas.tobytes())
    process.stdin.close()
    if process.wait() != 0:
        raise RuntimeError('Comparison video encoder failed')
    print(target)


if __name__ == '__main__':
    run()
