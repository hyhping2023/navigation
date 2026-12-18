"""Compose genuine paired 10 Hz frames; hold each final frame after its stop."""
from pathlib import Path
import json
import subprocess
import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

DEST = Path(__file__).resolve().parent
ROOT = DEST.parents[1]
TRIAL = ROOT/'our_method/outputs/staged_parking_mpc_20261026_v1/eval_1'


def run():
    modes = ['restored_mpc', 'staged_mpc']
    frames = [sorted((TRIAL/m/'rgb').glob('frame_*.png')) for m in modes]
    results = [json.loads((TRIAL/m/'result.json').read_text()) for m in modes]
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 19)
    small = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 15)
    target = DEST/'task_000020_before_after.mp4'
    process = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), '-v', 'error', '-y',
        '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '1280x576', '-r', '10', '-i', '-',
        '-an', '-c:v', 'libx264', '-preset', 'fast', '-crf', '23', '-pix_fmt', 'yuv420p',
        '-movflags', '+faststart', str(target)], stdin=subprocess.PIPE)
    for index in range(max(map(len, frames))):
        canvas = Image.new('RGB', (1280, 576), '#172638')
        draw = ImageDraw.Draw(canvas)
        for side, listing in enumerate(frames):
            x = side*640
            held = index >= len(listing)
            draw.text((x+16, 8), ['PREVIOUS MPC', 'STAGED PARKING + TRACKING MPC'][side],
                      font=font, fill=['#f6c77b', '#88d4bc'][side])
            result = results[side]
            label = f"{result['duration_sim_s']:.1f}s total | {result['position_error_m']*100:.2f}cm final error"
            draw.text((x+16, 34), label, font=small, fill='white')
            frame = Image.open(listing[min(index, len(listing)-1)]).convert('RGB')
            canvas.paste(frame, (x, 64))
            draw.text((x+16, 549), f"t = {min(index, len(listing)-1)/10:.1f}s"+
                      (' | STOPPED: final frame held' if held else ''), font=small, fill='white')
        process.stdin.write(canvas.tobytes())
    process.stdin.close()
    if process.wait() != 0:
        raise RuntimeError('Comparison video encoder failed')
    print(target)


if __name__ == '__main__':
    run()
