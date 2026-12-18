"""Rebuild a complete offline report with timestamped diagnostics beside every video.

Reads archived observations only. No simulator, policy, inference, or scoring is run.
"""
from __future__ import annotations

import argparse
import base64
from bisect import bisect_right
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import hashlib
import html
import json
import math
from pathlib import Path
import re
import subprocess
import time

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[4]
OLD=ROOT/'classroom_scene/evaluations/kitchen20_sim62_20261115_v1'
FIX=ROOT/'classroom_scene/evaluations/kitchen20_sim62_visual_fix_20261116_v1'
FONT='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'


def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
def uri(path,mime):return 'data:'+mime+';base64,'+base64.b64encode(path.read_bytes()).decode()


def jobs():
    result=[]
    for i in range(1,13):
        case=f'kitchen20_{i:02d}';folder=OLD/'runs'/case
        result.append(dict(key=case+'_isaacsim_rtx',kind='navigation',folder=str(folder),backend='isaacsim_rtx',case=case))
    for backend in ['newton_warp','ovrtx']:
        result.append(dict(key='kitchen20_03_'+backend,kind='navigation',
            folder=str(OLD/'comparison_closed_loop'/backend/'kitchen20_03'),backend=backend,case='kitchen20_03'))
    for backend in ['isaacsim_rtx','newton_warp','ovrtx']:
        result.append(dict(key=backend+'_same_trajectory',kind='fixed_trajectory',
            folder=str(OLD/'runs/kitchen20_03'),backend=backend,case='kitchen20_03'))
    result.append(dict(key='corrected_visual_trajectory',kind='corrected_visual_replay',
        folder=str(OLD/'runs/kitchen20_03'),backend='isaacsim_rtx',case='kitchen20_03'))
    return result


class Diagnostics:
    def __init__(self,folder):
        self.folder=folder
        # Keep only display fields; original detailed decisions remain untouched.
        self.rows=[]
        for line in (folder/'decisions.jsonl').read_text().splitlines():
            r=json.loads(line)
            self.rows.append({k:r.get(k) for k in ['observation_sequence','observation_time_s','stage','status','leg','command_vw','tracking']})
        self.times=[r['observation_time_s'] for r in self.rows]
        self.maps={int(p.stem):p for p in (folder/'maps').glob('*.npz')};self.map_indices=sorted(self.maps)
        self.semantics={int(r['sequence']):dict(r,response=p.with_name(p.name.replace('.receipt.json','.response.npz')))
            for p in (folder/'inference').glob('*.receipt.json') for r in [read(p)]}
        self.semantic_indices=sorted(self.semantics)
        self.font=ImageFont.truetype(FONT,24);self.small=ImageFont.truetype(FONT,21)

    @lru_cache(maxsize=3)
    def semantic_image(self,index):
        color=np.asarray(Image.open(self.folder/'rgb'/f'{index:06d}.png').convert('RGB')).copy()
        response=self.semantics[index]['response'];pixels=0
        if response.exists():
            with np.load(response) as data:
                masks=data['masks'];mask=np.any(masks,axis=0) if len(masks) else np.zeros(color.shape[:2],bool)
                taps=data['identity_landmark_masks'] if 'identity_landmark_masks' in data else []
                tap=np.any(taps,axis=0) if len(taps) else np.zeros(color.shape[:2],bool)
            pixels=int(mask.sum());color[mask]=(color[mask]*.55+np.array([255,196,80])*.45).astype(np.uint8)
            color[tap]=(color[tap]*.35+np.array([60,235,255])*.65).astype(np.uint8)
        return Image.fromarray(color).resize((300,169),Image.Resampling.BILINEAR),pixels

    @lru_cache(maxsize=3)
    def map_images(self,index):
        with np.load(self.maps[index]) as data:
            local_free=data['v4_local_free'];local_occ=data['v4_local_occupied']
            long_free=data['v4_longterm_free'];long_occ=data['v4_longterm_occupied']
            pose=data['pose'].copy();origin=data['origin'].copy();resolution=float(data['resolution'])
            stamp=float(data['time_s']);goal=data['goal'].copy();target=data['target_center'].copy()
            route=data['v3_transit_path'].copy() if 'v3_transit_path' in data else np.array([])
        active=local_free|local_occ|long_free|long_occ
        points=np.argwhere(active)
        robot_cell=(pose[:2]-origin)/resolution
        if len(points):points=np.vstack([points,robot_cell])
        else:points=np.array([robot_cell])
        lower=np.floor(points.min(axis=0)-8).astype(int);upper=np.ceil(points.max(axis=0)+9).astype(int)
        side=max(40,int((upper-lower).max()));center=(lower+upper)/2
        x0,y0=np.floor(center-side/2).astype(int)
        x0=max(0,min(int(x0),active.shape[0]-side));y0=max(0,min(int(y0),active.shape[1]-side))
        side=min(side,*active.shape)
        images=[]
        for free,occupied in [(local_free,local_occ),(long_free,long_occ)]:
            array=np.full((*free.shape,3),(53,64,76),dtype=np.uint8)
            array[free]=(45,160,120);array[occupied]=(240,111,95)
            crop=array[x0:x0+side,y0:y0+side].transpose(1,0,2)[::-1]
            picture=Image.fromarray(crop).resize((288,288),Image.Resampling.NEAREST);draw=ImageDraw.Draw(picture)
            def xy(point):
                cell=(np.asarray(point[:2])-origin)/resolution
                return ((cell[0]-x0)*288/side,(side-(cell[1]-y0))*288/side)
            if route.ndim==2 and len(route)>1:draw.line([xy(p) for p in route],fill=(255,210,95),width=3)
            for point,color,radius in [(target,(255,210,95),6),(goal,(107,200,255),4)]:
                if len(point)>=2:
                    x,y=xy(point);draw.ellipse((x-radius,y-radius,x+radius,y+radius),outline=color,width=2)
            x,y=xy(pose);angle=float(pose[2]);tip=(x+13*math.cos(angle),y-13*math.sin(angle))
            draw.ellipse((x-4,y-4,x+4,y+4),fill='white');draw.line((x,y,*tip),fill='white',width=3)
            bar=max(8,int(1/resolution*288/side));bar=min(bar,180)
            draw.line((12,274,12+bar,274),fill='white',width=3)
            draw.text((12,247),f'{bar*side*resolution/288:.1f} m',font=self.small,fill='white')
            images.append(picture)
        return images,stamp

    def panel(self,sequence,depth_path,depth_stamp,kind,backend):
        row=self.rows[sequence];stamp=float(row['observation_time_s'])
        p=Image.new('RGB',(640,720),(17,27,37));draw=ImageDraw.Draw(p)
        title=('原 RTX 导航诊断' if kind=='fixed_trajectory' else
               '历史导航诊断' if kind=='corrected_visual_replay' else '实际闭环记录')
        draw.text((12,3),f'{title}  t={stamp:.1f}s',font=self.font,fill=(152,224,212))
        # Measured/rendered depth is never recomputed from a different camera.
        z=np.load(depth_path);valid=np.isfinite(z)&(z>0)
        scaled=np.clip(np.nan_to_num(z,nan=0,posinf=2.88)/2.88,0,1)
        color=np.stack([scaled*255,(1-abs(scaled-.5)*2)*210,(1-scaled)*255],axis=-1).astype(np.uint8);color[~valid]=0
        label='该后端深度' if kind=='fixed_trajectory' else '原导航相机深度'
        draw.text((12,42),label,font=self.font,fill='white')
        p.paste(Image.fromarray(color).resize((280,280),Image.Resampling.NEAREST),(12,76))
        draw.text((12,357),f'0–2.88m | 深度 {depth_stamp:.1f}s',font=self.small,fill=(190,206,219))
        previous=bisect_right(self.semantic_indices,sequence)-1
        semantic_index=self.semantic_indices[previous] if previous>=0 else None
        if semantic_index is not None:
            category=self.semantics[semantic_index]['category']
            draw.text((330,42),f'SAM · {category} 原始 RGB',font=self.font,fill='white')
            sem,pixels=self.semantic_image(semantic_index);p.paste(sem,(330,76))
            sem_stamp=float(self.semantics[semantic_index]['time_s'])
            draw.text((330,249),f'SAM {sem_stamp:.1f}s · {pixels} 像素',font=self.small,fill=(255,211,127))
        else:
            draw.text((330,42),'SAM · 对应原始 RGB',font=self.font,fill='white')
            sem_stamp=None;draw.text((330,120),'此时尚无 SAM 观测',font=self.small,fill='white')
        velocity,omega=row['command_vw'];draw.text((330,278),f'阶段 {row["stage"]} / 段 {row["leg"]}',font=self.font,fill='white')
        draw.text((330,307),f'v={velocity:.3f}  w={omega:.3f}',font=self.small,fill='white')
        status=str(row['status'])
        for y,text in [(334,status[:24]),(359,status[24:48])]:draw.text((330,y),text,font=self.small,fill=(192,207,219))
        previous=bisect_right(self.map_indices,sequence)-1
        map_index=self.map_indices[previous] if previous>=0 else None
        if map_index is not None:
            maps,map_stamp=self.map_images(map_index)
            draw.text((12,390),f'近期地图 {map_stamp:.1f}s',font=self.font,fill='white')
            draw.text((330,390),f'长期地图 {map_stamp:.1f}s',font=self.font,fill='white')
            p.paste(maps[0],(12,424));p.paste(maps[1],(330,424))
        else:map_stamp=None
        assert depth_stamp<=stamp+1e-5,('future depth',sequence,depth_stamp,stamp)
        assert sem_stamp is None or sem_stamp<=stamp+1e-5,('future semantics',sequence)
        assert map_stamp is None or map_stamp<=stamp+1e-5,('future map',sequence)
        return p,dict(sequence=sequence,source_time_s=stamp,depth_time_s=depth_stamp,
            depth_source=str(depth_path),semantic_sequence=semantic_index,semantic_time_s=sem_stamp,
            map_sequence=map_index,map_time_s=map_stamp,map_source=str(self.maps[map_index]) if map_index is not None else None,
            stage=row['stage'],leg=row['leg'],status=row['status'],all_diagnostics_not_from_future=True)


def frame_sources(job,diagnostics):
    folder=Path(job['folder']);kind=job['kind']
    if kind=='navigation':
        indices=list(range(0,len(diagnostics.rows),2))
        if indices[-1]!=len(diagnostics.rows)-1:indices.append(len(diagnostics.rows)-1)
        return [(i,folder/'rgb'/f'{i:06d}.png',folder/'depth_f32'/f'{i:06d}.npy',float(diagnostics.rows[i]['observation_time_s'])) for i in indices]
    if kind=='corrected_visual_replay':
        requests=[r for r in read(FIX/'after/isaacsim_rtx/observer_requests.json') if r['label'].startswith('trajectory_')]
        return [(bisect_right(diagnostics.times,r['frame']['time_s']+1e-6)-1,
            FIX/'after/isaacsim_rtx'/(r['label']+'.png'),
            folder/'depth_f32'/f'{bisect_right(diagnostics.times,r["frame"]["time_s"]+1e-6)-1:06d}.npy',
            float(r['frame']['time_s'])) for r in requests]
    frames=read(OLD/'fixed_replay/shared_trajectory.json')['frames'];source=OLD/'fixed_replay'/job['backend']
    depths={int(p.stem.removeprefix('depth_')):p for p in source.glob('depth_*.npy')};depth_indices=sorted(depths)
    return [(bisect_right(diagnostics.times,f['time_s']+1e-6)-1,source/'rgb'/f'{i:06d}.png',
        depths[depth_indices[bisect_right(depth_indices,i)-1]],
        float(frames[depth_indices[bisect_right(depth_indices,i)-1]]['time_s'])) for i,f in enumerate(frames)]


def encode(job,output,preview=False):
    started=time.monotonic();dest=Path(output)/'videos'/job['key'];dest.mkdir(parents=True,exist_ok=False)
    diagnostics=Diagnostics(Path(job['folder']));frames=frame_sources(job,diagnostics)
    selected=sorted(set([0,len(frames)//2,len(frames)-1]));records=[]
    video=dest/'right_panel_960x360_5fps.webm'
    command=[imageio_ffmpeg.get_ffmpeg_exe(),'-y','-loglevel','error','-f','rawvideo','-vcodec','rawvideo',
        '-pix_fmt','rgb24','-s','960x360','-r','5','-i','pipe:0','-an','-c:v','libvpx-vp9',
        '-threads','2','-deadline','realtime','-cpu-used','6','-crf','33','-b:v','0','-pix_fmt','yuv420p',str(video)]
    process=None if preview else subprocess.Popen(command,stdin=subprocess.PIPE,stderr=(dest/'ffmpeg.log').open('wb'))
    try:
        for i,(sequence,rgb,depth,depth_time) in enumerate(frames):
            if preview and i not in selected:continue
            panel,record=diagnostics.panel(sequence,depth,depth_time,job['kind'],job['backend'])
            canvas=Image.new('RGB',(1920,720));canvas.paste(Image.open(rgb).convert('RGB'),(0,0));canvas.paste(panel,(1280,0))
            if i in selected:canvas.save(dest/f'sample_{i:06d}.png')
            reduced=canvas.resize((960,360),Image.Resampling.LANCZOS)
            if process:process.stdin.write(reduced.tobytes())
            records.append(dict(frame=i,video_time_s=i/5,left_source=str(rgb),**record))
        if process:
            process.stdin.close()
            if process.wait(timeout=120):raise RuntimeError('ffmpeg failed: '+str(dest/'ffmpeg.log'))
    except BaseException:
        if process:
            process.kill();process.wait()
        raise
    if preview:
        write(dest/'preview.json',dict(job=job,samples=records));return dict(key=job['key'],preview=True)
    count,seconds=imageio_ffmpeg.count_frames_and_secs(str(video));assert count==len(frames)
    reader=imageio_ffmpeg.read_frames(str(video));metadata=next(reader);reader.close()
    assert metadata['size']==(960,360) and metadata['fps']==5
    write(dest/'frame_alignment.json',dict(job=job,frames=records,
        diagnostic_source='Archived RGB-D, SAM and depth-derived 2D maps; never LiDAR data',
        corrected_visual_replay_uses_historical_navigation_diagnostics=job['kind']=='corrected_visual_replay',
        maps_and_semantics_use_latest_saved_frame_at_or_before_current_time=True))
    result=dict(key=job['key'],kind=job['kind'],backend=job['backend'],case=job['case'],
        path=str(video),frames=count,duration_s=seconds,size=list(metadata['size']),fps=metadata['fps'],
        sha256=sha(video),bytes=video.stat().st_size,source_frames_unchanged=True,
        no_future_diagnostic_frames=True,wall_s=time.monotonic()-started)
    write(dest/'media_validation.json',result);return result


def build(output,records):
    by_key={r['key']:r for r in records};old= (OLD/'index.html').read_text();fix=(FIX/'index.html').read_text()
    # Keep the complete original HTML, score tables, charts, evidence and timeline JS.
    video_index=iter(['isaacsim_rtx_same_trajectory','newton_warp_same_trajectory','ovrtx_same_trajectory']+
        [j['key'] for j in jobs() if j['kind']=='navigation'])
    def replace_old(match):
        key=next(video_index);return match.group(1)+uri(Path(by_key[key]['path']),'video/webm')+match.group(3)
    old,count=re.subn(r'(<video\b[^>]*\bsrc=")([^"]+)("[^>]*>)',replace_old,old);assert count==17
    repair_body=fix.split('<main>',1)[1].split('</main>',1)[0]
    repair_body=re.sub(r'(<video\b[^>]*\bsrc=")([^"]+)("[^>]*>)',
        lambda m:m.group(1)+uri(Path(by_key['corrected_visual_trajectory']['path']),'video/webm')+m.group(3),repair_body)
    repair_body=repair_body.replace('<h1>','<h2>').replace('</h1>','</h2>')
    repair_body=repair_body.replace('640×360、5 fps','960×360、5 fps（左 640×360 原画面，右 320×360 诊断）')
    repair_body=repair_body.replace('geometry_validation.json">','../kitchen20_sim62_visual_fix_20261116_v1/geometry_validation.json">')
    repair_body=repair_body.replace('href="delivery_receipt.json"','href="../kitchen20_sim62_visual_fix_20261116_v1/delivery_receipt.json"')
    repair_body=repair_body.replace('<video controls','<p class="note">左侧为修正后的第三人称重渲染；右侧为原 case03 同时刻的导航深度、SAM 和近期／长期二维地图。右侧地图没有用修正画面重新推理或重建，各采样时间独立标出。</p><video controls',1)
    chapter='<section id="visual-fix" class="visual-fix">'+repair_body+'</section>'
    banner='''<section class="note" id="panel-guide"><h2>整合报告 · 原结果保留，全部视频右侧增加诊断</h2>
<p>保留原 12 例 RTX、case03 两个额外后端、三后端同轨迹画质／耗时对照，以及洗手槽与整机随动修复。共 18 段视频直接内嵌，统一 960×360、5 fps：左侧 640×360 保留原视频画面，右侧 320×360 显示深度、SAM、近期／长期二维地图与控制状态。</p>
<p>地图为深度射线累计得到的二维空间图，并非新增雷达扫描。绿色为实测自由、红色为占据、灰色为未知；白箭头为地图中的机器人估计位姿，黄色线为已保存规划路径。所有诊断取当前时刻或此前最近一份记录，并单独标注时间，不展示未来地图。</p>
<p>原 14 次闭环与评分属于修复前；修复重放不增加导航结果。三后端固定轨迹右侧地图／SAM引用原 RTX 导航记录，深度来自各自后端原始保存文件；OVRTX／Newton 的部分深度每 2 秒保存一次，因此显示时间可能早于视频，并已明确标注。未新增模型推理或运动。</p>
<p><a href="#visual-fix">修复前后与带诊断的重放</a> · <a href="#results">保留的十二例结果</a> · <a href="#runs">全部闭环视频</a> · <a href="delivery_receipt.json">本次报告回执</a></p></section>'''
    style='''<style>.visual-fix{margin:28px 0;padding:20px;border:1px solid #4d697a;border-radius:12px}.visual-fix section{margin:24px 0}.pair{display:grid;grid-template-columns:1fr 1fr;gap:14px}.three{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}.visual-fix figure{margin:0;min-width:0}.visual-fix img{width:100%}.visual-fix figcaption{padding:8px;color:#b9cedb}video{max-width:1280px!important}.visual-fix table{table-layout:fixed;overflow-wrap:anywhere}@media(max-width:760px){body{padding:12px}.pair,.three{grid-template-columns:1fr}.visual-fix{padding:12px}}</style>'''
    old=old.replace('<title>深度导航 · Isaac Lab 3 / Sim 6.2 十二例与三渲染后端报告</title>',
        '<title>深度导航完整报告 · 右侧深度与二维地图 · 保留原结果及修复对照</title>')
    old=old.replace('<div class="metrics">',style+banner+chapter+'<div class="metrics">',1)
    (output/'index.html').write_text(old)
    write(output/'report_build.json',dict(completed=True,embedded_videos=18,embedded_images=71,
        html_bytes=len(old.encode()),html_sha256=sha(output/'index.html'),original_results_preserved=True,
        original_formal_navigation_records=14,original_distinct_cases=12,new_navigation_runs=0,new_model_calls=0,
        diagnostic_layout='left RGB 640x360; right diagnostics 320x360',fps=5,video_size=[960,360]))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4);parser.add_argument('--preview',action='store_true');a=parser.parse_args()
    output=a.output.resolve();output.mkdir(parents=True,exist_ok=False)
    protected={str(p.relative_to(ROOT)):sha(p) for p in [OLD/'index.html',OLD/'summary.json',OLD/'v4_task_scores.json',
        FIX/'index.html',FIX/'delivery_receipt.json',ROOT/'classroom_scene/current_evaluation.json']}
    for job in jobs():
        if job['kind']=='navigation':
            for name in ['result.json','decisions.jsonl']:
                p=Path(job['folder'])/name;protected[str(p.relative_to(ROOT))]=sha(p)
    write(output/'source_fingerprints_before.json',protected)
    if a.preview:
        result=encode(jobs()[-1],str(output),True);print(json.dumps(result));return
    results=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures=[pool.submit(encode,job,str(output)) for job in jobs()]
        for future in as_completed(futures):
            result=future.result();results.append(result);write(output/'media_progress.json',dict(completed=len(results),total=18,runs=results))
            print(json.dumps(dict(completed=len(results),key=result['key'],frames=result['frames'],seconds=result['wall_s'])),flush=True)
    assert len(results)==18
    assert all(sha(ROOT/name)==digest for name,digest in protected.items())
    write(output/'media_validation.json',dict(passed=True,videos=results,count=18,original_source_fingerprints_unchanged=True,
        video_size=[960,360],fps=5,new_navigation_runs=0,new_model_calls=0))
    build(output,results)
    print(json.dumps(dict(completed=True,report=str(output/'index.html'),videos=18)),flush=True)


if __name__=='__main__':main()
