"""Render one completed task and export estimated-target map data."""
import argparse
import json
import math
import subprocess
from pathlib import Path
import base64
import imageio_ffmpeg
import numpy as np
from PIL import Image,ImageDraw
from matplotlib import colormaps
from build_three_stage_report import map3d,font,load
from nav3d_viewmaps import top_map,LABELS


def render(folder,out):
    out.mkdir(parents=True,exist_ok=False)
    result=load(folder/'result.json');score=load(folder/'scoring_eval_only.json')
    decisions=[json.loads(s)for s in(folder/'decisions.jsonl').read_text().splitlines()]
    poses=np.array([d['estimated_pose_se2']for d in decisions]);states=np.load(folder/'states_eval_only.npy')
    # GT is a labelled trajectory for independent evaluation only; target
    # markers always come from the policy's camera-map snapshot.
    base=states[0,1:3];yaw=states[0,4];cs,sn=math.cos(yaw),math.sin(yaw)
    truth=(states[:,1:3]-base)@np.array([[cs,-sn],[sn,cs]])
    maps={int(f.stem):f for f in(folder/'maps').glob('*.npz')};cache={}
    video=out/(folder.name+'.mp4')
    proc=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-y','-f','rawvideo','-pixel_format','rgb24','-video_size','1600x1080','-framerate','10','-i','-','-an','-c:v','libx264','-threads','2','-preset','fast','-crf','25','-pix_fmt','yuv420p','-movflags','+faststart',str(video)],stdin=subprocess.PIPE)
    try:
        for i,d in enumerate(decisions):
            image=Image.new('RGB',(1600,1080),'#0c1928');draw=ImageDraw.Draw(image)
            draw.text((20,12),folder.name+'｜RGB-D图SLAM＋分层三维导航',font=font(28),fill='white')
            rgb=np.asarray(Image.open(folder/'rgb'/f'{i:06d}.png').convert('RGB')).copy();maskfile=folder/'inference'/f'{i:06d}.response.npz'
            if maskfile.exists():
                with np.load(maskfile)as f:
                    if len(f['masks']):mask=f['masks'].any(axis=0);rgb[mask]=(rgb[mask]*.45+np.array([70,240,155])*.55).astype(np.uint8)
            image.paste(Image.fromarray(rgb).resize((760,428)),(20,75))
            z=np.asarray(Image.open(folder/'depth_mm'/f'{i:06d}.png'),float)/1000;yy,xx=np.mgrid[:512,:512]
            valid=(z>=.25)&(z<=2.88)&((xx+.5-256)**2+(yy+.5-256)**2<=256**2)
            color=(colormaps['turbo'](np.clip(1-(z-.25)/2.63,0,1))[...,:3]*255).astype(np.uint8);color[~valid]=[8,17,29]
            image.paste(Image.fromarray(color).resize((428,428)),(800,75))
            target={'fridge':'冰箱','board':'案板','sink':'洗手槽'}[d['goal_category']]
            texts=[f"仿真 {d['observation_time_s']:.1f} s",f"阶段 {d['stage']}／3",f"第{d['leg']+1}段 · {target}",f"定位 {'有效'if d['tracking']['tracked']else'拒绝'}",f"目标确认 {'是'if d['target_confirmed']else'否'}",f"模型调用 {d['actual_semantic_calls']}",f"v {d['command_vw'][0]:.3f} m/s",f"ω {d['command_vw'][1]:.3f} rad/s"]
            if 'measured_normal_heading_error_rad'in d:texts.append(f"估计偏角 {math.degrees(d['measured_normal_heading_error_rad']):.1f}°")
            state=d['docking_candidate_assessment']['status']
            texts.append('观察次数 '+str(d['stage2_observation_count']))
            texts.append(LABELS.get(state,state))
            for j,t in enumerate(texts):draw.text((1244,90+j*39),t,font=font(17),fill='#c5d9ed')
            key=max(k for k in maps if k<=i)
            if key not in cache:
                with np.load(maps[key])as m:
                    visible=truth[states[:,0]<=float(m['time_s'])]
                    display={k:m[k]for k in m.files}
                    if m['target_center'].size:
                        age=decisions[key]['observation_time_s']-float(m['target_time_s'])
                        display['target_confirmed']=bool(m['target_confirmed'])and 0<=age<=1. and decisions[key]['tracking']['tracked']
                    cache[key]=(top_map(display,poses[:key+1],visible,m['prior_anchor']),map3d(m,poses[:key+1])[0])
            image.paste(cache[key][0],(20,550));image.paste(cache[key][1],(800,550))
            draw.text((20,512),'T=相机估计物体位置；P=几何停靠候选，颜色表示认证状态；没有观测时不填GT坐标',font=font(22),fill='#bbd0e6')
            draw.text((20,972),d['status']+' / '+d['tracking']['reason'],font=font(21),fill='#ffca79')
            draw.text((20,1013),'固定原起点0.50 m物理先验，不写地图；优先12 cm，备选14.5／17 cm停距。',font=font(21),fill='#c2d3e5')
            draw.text((20,1047),'原先验物理锚点保持；回环后地图坐标可变。同步推理暂停物理，非实机实时验收。',font=font(20),fill='#8da7c0')
            if i==len(decisions)-1:image.save(out/'final.png')
            proc.stdin.write(np.asarray(image).tobytes())
        proc.stdin.close()
        if proc.wait()!=0:raise RuntimeError('Video encoder failed')
    except BaseException:
        if proc.poll()is None:proc.terminate()
        raise
    with np.load(maps[max(maps)])as m:
        _,cloud=map3d(m,poses)
        # Conservative 2x2 display aggregation: retain any obstacle and
        # require all four native columns before displaying full freedom.
        def blocks(a):
            nx,ny=a.shape
            return a.reshape(nx//2,2,ny//2,2)
        hit=blocks(m['occupied_2d']).any(axis=(1,3))
        free=blocks(m['full_height_free']).all(axis=(1,3))
        seen=blocks(m['observed_height_fraction']>0).any(axis=(1,3))
        cells=np.zeros(hit.shape,np.uint8);cells[seen]=1;cells[free]=2;cells[hit]=3
        marker=None
        if m['target_center'].size:
            marker=dict(center=m['target_center'].tolist(),surface=m['target_surface'].tolist(),normal=m['target_normal'].tolist(),
                parking=m['goal'].tolist(),certification_state=str(m['goal_certification_state'].item()),category=str(m['target_category'].item()),confirmed=bool(m['target_confirmed'])and 0<=decisions[-1]['observation_time_s']-float(m['target_time_s'])<=1. and decisions[-1]['tracking']['tracked'],source_time_s=float(m['target_time_s']),
                source='camera_estimate_only_not_GT')
        mapdata=dict(origin=m['origin'].tolist(),resolution=float(m['resolution'])*2,shape=list(cells.shape),cells_b64=base64.b64encode(cells.tobytes()).decode(),
            cloud=cloud[::max(1,len(cloud)//6000)].round(3).tolist(),path=poses[:,:2].round(4).tolist(),pose=poses[-1].tolist(),
            prior_anchor=m['prior_anchor'].tolist(),time_s=decisions[-1]['observation_time_s'],
            last_integration_s=float(m['time_s'])if np.isfinite(m['time_s'])else None,target=marker,
            display_aggregation='2x2_any_occupied_all_free; original_5cm_map_unchanged')
    receipts=[load(f)for f in(folder/'inference').glob('*.receipt.json')]
    summary=dict(policy_revision=result['last_decision'].get('policy_revision','rgbd-stage2-nav3d-v3'),active_observation_views=max(d['stage2_observation_count'] for d in decisions),case=folder.name,outcome=result['outcome'],strict=score['strict_success'],practical=score['practical_success'],
        gap_m=score['GT_nearest_body_front_gap_m'],yaw_deg=math.degrees(score['GT_yaw_error_rad']),lateral_m=score['GT_lateral_error_m'],
        seconds=result['sim_seconds'],handover_s=result['panorama_handover_s'],model_calls=result['semantic_calls'],mask_frames=sum(r['targets']>0 for r in receipts),
        target_observed=marker is not None,any_target_observed=any('measured_target'in d for d in decisions),
        stage3=any(d['stage']==3 for d in decisions),contacts=len(result['contacts']),leg_results=result['leg_results'],
        nonzero_commands=int(sum(np.any(d['command_vw'])for d in decisions)),source=str(folder.resolve()),frames=len(decisions),
        video=video.name,estimated_map=mapdata,external_view=str(folder/'terminal_external_eval_only.png'))
    (out/'media.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    (out/'complete.json').write_text(json.dumps({'complete':True,'frames':len(decisions),'video':video.name,'markers_source':'frozen_policy_estimates_only'},indent=2)+'\n')
    print(json.dumps({'case':folder.name,'video':str(video)}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--case',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();render(a.case,a.output)
