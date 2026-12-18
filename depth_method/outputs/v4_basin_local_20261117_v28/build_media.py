"""Old executed views + NEW basin inference; never present as new motion."""
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg
from matplotlib import colormaps

OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2]
CASE=ROOT/'classroom_scene/evaluations/kitchen20_sim62_transfer12_v27_20261117_v1/runs/kitchen20_12'
read=lambda p:json.loads(p.read_text())

def main():
    rows=list(map(json.loads,(CASE/'decisions.jsonl').open()))
    inferred=read(OUT/'inference_validation.json')['records']
    semantic_ids=np.array([r['sequence'] for r in inferred]);sem_by={r['sequence']:r for r in inferred}
    snapshots=sorted((CASE/'maps').glob('*.npz'));map_ids=np.array([int(p.stem) for p in snapshots])
    dest=OUT/'diagnostic_replay.webm'
    command=[imageio_ffmpeg.get_ffmpeg_exe(),'-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24',
        '-s','960x360','-r','5','-i','-','-an','-c:v','libvpx-vp9','-deadline','realtime','-cpu-used','6','-crf','36','-b:v','0',
        '-pix_fmt','yuv420p','-threads','2',str(dest)]
    proc=subprocess.Popen(command,stdin=subprocess.PIPE)
    frames=list(range(780,len(rows),2));frames += [] if frames[-1]==len(rows)-1 else [len(rows)-1]
    align=[];font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',11)
    lastmap=-1;mapdata=None;lastsam=-1;samimage=None
    for seq in frames:
        row=rows[seq];pose=np.asarray(row['estimated_pose_se2'])
        rgb=Image.open(CASE/'rgb'/f'{seq:06d}.png').convert('RGB')
        canvas=Image.new('RGB',(960,360),(12,20,30));canvas.paste(rgb.resize((640,360)),(0,0))
        draw=ImageDraw.Draw(canvas);draw.rectangle((0,0,640,35),fill=(12,20,30))
        draw.text((8,3),f'OLD v27 executed RGB | t={seq/10:.1f}s | NEW basin analysis only',font=font,fill='white')
        draw.text((8,19),'No new motion / no new closed-loop outcome',font=font,fill=(255,208,100))
        depth=np.load(CASE/'depth_f32'/f'{seq:06d}.npy');good=np.isfinite(depth)&(depth>0)
        z=np.clip(np.nan_to_num(depth,nan=3.,posinf=3.,neginf=0.)/3.,0.,1.)
        colors=(colormaps['turbo'](z)[...,:3]*255).astype(np.uint8);colors[~good]=0
        canvas.paste(Image.fromarray(colors).resize((160,140)),(640,25))
        draw.text((644,5),'Current depth (0-3m)',font=font,fill='white')
        prior=semantic_ids[semantic_ids<=seq];sam=int(prior[-1]) if len(prior) else None
        if sam is not None:
            if sam!=lastsam:
                preview=np.asarray(Image.open(CASE/'rgb'/f'{sam:06d}.png').convert('RGB')).copy()
                with np.load(OUT/'inference'/f'{sam:06d}.npz') as z:
                    for mask in z['masks']:
                        preview[mask]=(preview[mask]*.45+np.array([0.,255.,230.])*.55).astype(np.uint8)
                samimage=Image.fromarray(preview).resize((160,140));lastsam=sam
            canvas.paste(samimage,(800,25))
            draw.text((804,5),f'SAM t={sam/10:.1f} n={sem_by[sam]["targets"]}',font=font,fill='white')
            draw.text((804,170),f'age={(seq-sam)/10:.1f}s',font=font,fill=(255,208,100))
        idx=int(map_ids[map_ids<=seq][-1])
        if idx!=lastmap:
            with np.load(CASE/'maps'/f'{idx:06d}.npz') as d:mapdata={k:d[k].copy() for k in (
                'origin','resolution','v4_local_free','v4_local_occupied','v4_longterm_free','v4_longterm_occupied')}
            lastmap=idx
        ij=np.floor((pose[:2]-mapdata['origin'])/float(mapdata['resolution'])).astype(int)
        for col,(label,prefix) in enumerate((('Recent','v4_local'),('Long-term','v4_longterm'))):
            occupied=mapdata[prefix+'_occupied'];free=mapdata[prefix+'_free']
            image=np.full((*free.shape,3),70,np.uint8);image[free]=(34,80,72);image[occupied]=(225,85,62)
            im=Image.fromarray(np.flipud(image.transpose(1,0,2)))
            x,y=int(ij[0]),free.shape[1]-1-int(ij[1]);im=im.crop((x-48,y-48,x+48,y+48)).resize((160,160))
            d=ImageDraw.Draw(im);d.ellipse((76,76,84,84),fill='yellow')
            tip=(80+14*np.cos(pose[2]),80-14*np.sin(pose[2]));d.line((80,80,*tip),fill='yellow',width=2)
            canvas.paste(im,(640+160*col,200));draw.text((644+160*col,185),f'{label} t={idx/10:.1f}',font=font,fill='white')
        proc.stdin.write(np.asarray(canvas).tobytes())
        align.append(dict(original_sequence=seq,sam_source_sequence=sam,map_source_sequence=idx))
    proc.stdin.close();assert proc.wait()==0
    assert all(r['sam_source_sequence']<=r['original_sequence'] and r['map_source_sequence']<=r['original_sequence'] for r in align)
    data=dict(passed=True,scope='Original executed v27 sensor/map sequence, new offline basin masks, NOT new navigation',
        frames=len(frames),fps=5,width=960,height=360,duration_s=len(frames)/5,
        original_start_time_s=78.,original_end_time_s=(len(rows)-1)/10,
        video_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),alignment=align)
    (OUT/'media_validation.json').write_text(json.dumps(data,indent=2)+'\n')
    print(json.dumps({k:v for k,v in data.items() if k!='alignment'}))

if __name__=='__main__':main()
