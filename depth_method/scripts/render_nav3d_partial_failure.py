"""Render a terminated partial run without inventing results, scores or GT."""
import argparse
import base64
import hashlib
import html
import json
from pathlib import Path
import shutil
import subprocess

import imageio_ffmpeg
import numpy as np
from PIL import Image,ImageDraw
from matplotlib import colormaps
from build_three_stage_report import map3d,font
from nav3d_viewmaps import top_map


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def render(case,out):
    if not (case/'failure.json').exists() or (case/'result.json').exists():
        raise ValueError('Requires a terminated incomplete run, never an active or normally completed case')
    out.mkdir(exist_ok=False,parents=True)
    rows=[json.loads(line) for line in (case/'decisions.jsonl').read_text().splitlines()]
    poses=np.asarray([row['estimated_pose_se2'] for row in rows])
    inputs=[case/'failure.json',case/'decisions.jsonl',case/'source_sha256.json']
    maps={int(path.stem):path for path in (case/'maps').glob('*.npz')}
    inputs+=list(maps.values())
    for i in range(len(rows)):
        inputs+=[case/'rgb'/f'{i:06d}.png',case/'depth_f32'/f'{i:06d}.npy']
    before={str(path.relative_to(case)):sha(path) for path in inputs}
    video=out/(case.name+'_partial.mp4')
    encoder=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-n',
        '-f','rawvideo','-pixel_format','rgb24','-video_size','1600x1080','-framerate','10','-i','-',
        '-an','-c:v','libx264','-threads','2','-preset','fast','-crf','25','-pix_fmt','yuv420p',
        '-movflags','+faststart',str(video)],stdin=subprocess.PIPE)
    pictures={}
    try:
        for i,row in enumerate(rows):
            canvas=Image.new('RGB',(1600,1080),'#0c1928');draw=ImageDraw.Draw(canvas)
            draw.text((20,12),case.name+'｜执行中断 · 部分录像',font=font(28),fill='#ffcb7b')
            rgb=Image.open(case/'rgb'/f'{i:06d}.png').convert('RGB')
            canvas.paste(rgb.resize((760,428)),(20,75))
            z=np.load(case/'depth_f32'/f'{i:06d}.npy')
            valid=np.isfinite(z)&(z>=.25)&(z<=2.88)
            color=(colormaps['turbo'](np.clip(1-(np.nan_to_num(z)-.25)/2.63,0,1))[...,:3]*255).astype(np.uint8)
            color[~valid]=[8,17,29]
            canvas.paste(Image.fromarray(color).resize((428,428)),(800,75))
            details=[f"已记录仿真 {row['observation_time_s']:.1f} s",f"阶段 {row['stage']}／3",
                f"定位 {'有效' if row['tracking']['tracked'] else '拒绝'}",
                f"v {row['command_vw'][0]:.3f} m/s",f"ω {row['command_vw'][1]:.3f} rad/s",
                '完整到达结果：缺失','严格／实用评分：缺失','完整碰撞评分：缺失','GT轨迹：未补造']
            for j,line in enumerate(details):draw.text((1244,90+39*j),line,font=font(17),fill='#c5d9ed')
            available=[key for key in maps if key<=i]
            if available:
                key=max(available)
                if key not in pictures:
                    with np.load(maps[key],allow_pickle=False) as saved:
                        display={name:saved[name] for name in saved.files}
                    pictures[key]=(top_map(display,poses[:key+1],np.empty((0,2)),display['prior_anchor']),
                                   map3d(display,poses[:key+1])[0])
                canvas.paste(pictures[key][0],(20,550));canvas.paste(pictures[key][1],(800,550))
            draw.text((20,512),'仅原始RGB-D与在线估计地图／轨迹；没有使用或补造GT轨迹',font=font(23),fill='#c5d9ed')
            draw.text((20,972),row['status']+' / '+row['tracking']['reason'],font=font(21),fill='#ffca79')
            draw.text((20,1013),'录像覆盖全部已落盘帧；中断后没有虚构到达、碰撞统计或后续帧。',font=font(21),fill='#c2d3e5')
            draw.text((20,1047),'部分录像不是完整导航验收，也不是完整安全回放通过的证明。',font=font(21),fill='#8da7c0')
            encoder.stdin.write(np.asarray(canvas).tobytes())
        encoder.stdin.close()
        if encoder.wait():raise RuntimeError('Partial encoder failed')
    except BaseException:
        if encoder.poll() is None:encoder.terminate()
        raise
    frames,seconds=imageio_ffmpeg.count_frames_and_secs(str(video))
    unchanged=all(sha(case/name)==value for name,value in before.items())
    record=dict(scope='terminated_partial_run_media_only_not_navigation_acceptance',case=case.name,
        frames=len(rows),encoded_frames=frames,seconds=seconds,last_sim_s=rows[-1]['observation_time_s'],
        all_recorded_frames_included=frames==len(rows),inputs_unchanged=unchanged,
        result_available=False,strict_score_available=False,practical_score_available=False,
        complete_collision_score_available=False,GT_trajectory_fabricated=False,
        source=str(case.resolve()),input_sha256=before,video_sha256=sha(video),
        renderer_sha256=sha(Path(__file__)))
    (out/'partial_media_receipt.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
    encoded=base64.b64encode(video.read_bytes()).decode()
    document='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>body{max-width:1200px;margin:24px auto;padding:16px;background:#102030;color:#d9eafa;font:17px/1.7 system-ui;overflow-wrap:anywhere}video{width:100%}pre{white-space:pre-wrap}</style>
<h1>'''+html.escape(case.name)+'''：中断实验部分录像</h1><p>本片包括全部已记录帧。原生任务未完成，完整到达、严格／实用与碰撞评分缺失，不能计为成功或零碰撞验收；原失败日志与源码保持。画面只使用原始RGB-D、估计位姿和因果地图快照，没有补造GT或后续轨迹。</p>
<video controls preload="metadata" src="data:video/mp4;base64,'''+encoded+'''"></video><pre>'''+html.escape(json.dumps({k:v for k,v in record.items() if k!='input_sha256'},ensure_ascii=False,indent=2))+'''</pre></html>'''
    (out/'Partial_Failure_Report.html').write_text(document)
    processing=out/'processing_source';processing.mkdir()
    for source in [Path(__file__),Path(__file__).with_name('nav3d_viewmaps.py'),Path(__file__).with_name('build_three_stage_report.py')]:
        shutil.copy2(source,processing/source.name)
    print(json.dumps({k:v for k,v in record.items() if k!='input_sha256'}),flush=True)
    if frames!=len(rows) or not unchanged:raise RuntimeError('Partial media verification failed')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--case',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();render(a.case.resolve(),a.output.resolve())
