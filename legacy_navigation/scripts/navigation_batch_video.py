"""Validate and visualize recorded physical trajectories with replayed sensor images."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps


def compose_episode(episode: Path, workspace: Path, encoder: str) -> dict:
    """Make a full trajectory reference video, preserving actual simulation timestamps."""
    report = json.loads((episode/"episode.json").read_text())
    frames = [json.loads(x) for x in (episode/"frames.jsonl").read_text().splitlines()]
    trace = np.load(episode/"trajectory.npz")["states"]
    if len(frames)<10 or not np.allclose(np.diff([f["time_s"] for f in frames]),.4,atol=1e-7):
        raise RuntimeError("Reference image cadence is not 2.5Hz")
    if not np.allclose(np.diff(trace[:,1]),1/120,atol=1e-7):
        raise RuntimeError("Invalid physical state cadence")
    names=[f"frame_{i:05d}.png" for i in range(len(frames))]
    for modality in ["rgb","depth_mm","third_person"]:
        if sorted(p.name for p in (episode/modality).glob('*.png'))!=names:
            raise RuntimeError("Incomplete modality "+modality)
    for frame in frames:
        row=trace[frame["physics_step"]]
        if not np.allclose(row[2:9],[*frame["position_m"],*frame["orientation_wxyz"]],atol=1e-6):
            raise RuntimeError("Image pose and physics trace disagree")
    videos=episode/"videos";videos.mkdir(exist_ok=True)
    output=videos/"trajectory_demo.mp4"
    command=[encoder,'-hide_banner','-loglevel','error','-y','-f','rawvideo','-vcodec','rawvideo',
             '-s','1280x720','-pix_fmt','rgb24','-r','5','-i','-','-an','-c:v','libx264',
             '-preset','fast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart','-threads','4',str(output)]
    process=subprocess.Popen(command,stdin=subprocess.PIPE)
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',20)
    small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',15)
    map_image=Image.open(workspace/'maps/kitchen.pgm').convert('RGB')
    def pixel(point: list | np.ndarray) -> tuple[float,float]:
        col=(point[0]+2.65)/.05
        row=map_image.height-(point[1]+1.85)/.05
        return float(col),float(row)
    try:
        for i,frame in enumerate(frames):
            name=names[i]
            rgb=Image.open(episode/'rgb'/name).convert('RGB')
            overview=Image.open(episode/'third_person'/name).convert('RGB')
            canvas=Image.new('RGB',(1280,720),(18,23,30))
            canvas.paste(rgb,(0,0));canvas.paste(overview,(640,0))
            draw=ImageDraw.Draw(canvas)
            draw.rectangle((0,0,180,26),fill=(18,23,30))
            draw.text((8,3),'Front RGB-D view',font=small,fill='white')
            draw.rectangle((640,0,890,26),fill=(18,23,30))
            draw.text((648,3),'Overhead view of recorded motion',font=small,fill='white')
            draw.text((16,498),f'{report["id"]} | target: {report["task"]["target"]["name"]}',font=font,fill='white')
            draw.text((16,532),f't={frame["time_s"]:.1f}s | {frame["phase"]} | visible={frame["target_visible"]}',font=font,fill=(145,220,205))
            v,w=frame['command_vw']
            draw.text((16,566),f'v={v:+.2f} m/s, w={w:+.2f} rad/s | goal {frame["distance_to_goal_m"]:.2f} m',font=font,fill=(215,225,238))
            draw.text((16,606),f'Outcome: {report["outcome"]} | physics 120Hz, control 30Hz',font=small,fill=(235,205,135))
            draw.text((16,635),'Physical wheel drive | RGB-D replay 2.5Hz | 2x playback.',font=small,fill=(190,200,215))
            draw.text((16,661),'Semantic visibility is simulation ground truth, not learned detection.',font=small,fill=(190,200,215))
            draw.text((16,687),'Estimated chassis dynamics | pilot reference, excluded from training',font=small,fill=(160,175,195))
            depth=np.asarray(Image.open(episode/'depth_mm'/name))
            value=np.clip(depth.astype(np.float32)/8000,0,1)
            color=np.stack([np.clip(1.5-np.abs(4*value-3),0,1),np.clip(1.5-np.abs(4*value-2),0,1),
                            np.clip(1.5-np.abs(4*value-1),0,1)],axis=-1)
            color[depth==0]=0
            canvas.paste(Image.fromarray((color*255).astype(np.uint8)).resize((320,240),Image.Resampling.NEAREST),(640,480))
            route=map_image.copy();pen=ImageDraw.Draw(route)
            points=[pixel(p) for p in trace[:frame['physics_step']+1:6,2:4]]
            if len(points)>1:pen.line(points,fill=(50,150,255),width=2)
            x,y=pixel(frame['position_m']);pen.ellipse((x-2,y-2,x+2,y+2),fill=(245,80,70))
            gx,gy=pixel(report['task']['target']['goal_xy']);pen.ellipse((gx-2,gy-2,gx+2,gy+2),fill=(30,200,90))
            fitted=ImageOps.contain(route,(320,240),Image.Resampling.NEAREST)
            canvas.paste(fitted,(960+(320-fitted.width)//2,480+(240-fitted.height)//2))
            if i in [0,len(frames)//2,len(frames)-1]:
                canvas.save(videos/f'preview_{i:04d}.png')
            process.stdin.write(canvas.tobytes())
        process.stdin.close()
        if process.wait(timeout=60):raise RuntimeError('Video encoding failed')
    except BaseException:
        process.kill();process.wait();raise
    subprocess.run([encoder,'-v','error','-y','-framerate','5','-i',str(episode/'rgb/frame_%05d.png'),
                    '-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart','-threads','4',
                    str(videos/'front_rgb.mp4')],check=True,timeout=60)
    subprocess.run([encoder,'-v','error','-y','-i',str(output),'-vf','fps=4,scale=768:-1:flags=area',
                    '-loop','0','-threads','4',str(videos/'preview.gif')],check=True,timeout=60)
    subprocess.run([encoder,'-v','error','-i',str(output),'-f','null','-'],check=True,timeout=60)
    validation={'id':report['id'],'outcome':report['outcome'],'frames':len(frames),'physics_states':len(trace),
                'frame_pose_alignment_pass':True,'modalities_complete':True,'full_mp4_decode_pass':True,
                'observation_hz':2.5,'playback_speed':2,'physical_execution':True,'visuals_are_replay':True,
                'video':str(output),'preview':str(videos/'preview.gif'),'front_video':str(videos/'front_rgb.mp4')}
    (videos/'validation.json').write_text(json.dumps(validation,indent=2)+'\n')
    return validation


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch',type=Path,required=True)
    parser.add_argument('--workspace',type=Path,required=True)
    parser.add_argument('--ffmpeg',required=True)
    args=parser.parse_args()
    results=[]
    for episode in sorted((args.batch/'episodes').iterdir()):
        if (episode/'episode.json').exists():
            results.append(compose_episode(episode,args.workspace,args.ffmpeg))
            print(json.dumps(results[-1]))
    (args.batch/'videos.json').write_text(json.dumps(results,indent=2)+'\n')
