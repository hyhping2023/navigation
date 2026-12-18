"""Package startup-only evidence, including all failed rounds and native clips."""
import argparse,base64,html,json,math,subprocess
from pathlib import Path
import numpy as np
import imageio_ffmpeg
from PIL import Image,ImageDraw,ImageFont
from matplotlib import colormaps

ROOT=Path(__file__).resolve().parents[1]
FONT='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'


def main():
    p=argparse.ArgumentParser();p.add_argument('--round',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    source=a.round.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    rows=[];cards=[];font=lambda size:ImageFont.truetype(FONT,size)
    for folder in sorted(source.iterdir()):
        if not folder.is_dir() or not (folder/'result.json').exists():continue
        result=json.loads((folder/'result.json').read_text());decisions=[json.loads(x) for x in (folder/'decisions.jsonl').read_text().splitlines()]
        states=np.load(folder/'states_eval_only.npy');video=out/(folder.name+'.mp4')
        cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-y','-f','rawvideo','-pixel_format','rgb24','-video_size','1600x900','-framerate','10','-i','-','-an','-c:v','libx264','-threads','2','-preset','fast','-crf','24','-pix_fmt','yuv420p','-movflags','+faststart',str(video)]
        proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
        for i,d in enumerate(decisions):
            image=Image.new('RGB',(1600,900),'#101c2c');draw=ImageDraw.Draw(image)
            draw.text((28,16),folder.name+'｜深度相机原地环视开发测试',font=font(31),fill='#edf5ff')
            rgb=Image.open(folder/'rgb'/f'{i:06d}.png').convert('RGB').resize((1000,562),Image.Resampling.LANCZOS);image.paste(rgb,(28,80))
            z=np.asarray(Image.open(folder/'depth_mm'/f'{i:06d}.png'),float)/1000
            yy,xx=np.mgrid[:512,:512];valid=(z>=.25)&(z<=2.88)&((xx+.5-256)**2+(yy+.5-256)**2<=256**2)
            color=(colormaps['turbo'](np.clip(1-(z-.25)/2.63,0,1))[...,:3]*255).astype(np.uint8);color[~valid]=[6,13,23]
            image.paste(Image.fromarray(color).resize((470,470)),(1090,80))
            draw.text((1090,565),'原生深度｜红近、蓝远',font=font(23),fill='#b8cbe0')
            draw.text((28,666),f"仿真时间 {d['observation_time_s']:.1f} s　阶段 {d['stage']}　停稳观察 {d['stationary_views']} 次",font=font(27),fill='#ecf4ff')
            draw.text((28,710),f"RGB-D估计累计转角 {math.degrees(d['measured_panorama_rotation_rad']):.1f}°　实际观测方位覆盖 {d['panorama_fraction']:.1%}",font=font(26),fill='#ffb14c')
            draw.text((28,754),d['status']+' / '+d['tracking']['reason'],font=font(23),fill='#c2d4e9')
            draw.text((28,807),'协议：起点可完整转动；XY在启动中受原地运动模型约束。没有平移／脱困动作。',font=font(23),fill='#b8cbe0')
            draw.text((28,849),'仅第一阶段原生轮式闭环；非完整导航成绩。推理暂停物理，不代表实机实时性。',font=font(22),fill='#93a9c1')
            if i==0:image.save(out/(folder.name+'_poster.png'))
            proc.stdin.write(np.asarray(image).tobytes())
        proc.stdin.close();code=proc.wait();assert code==0
        native_deg=math.degrees(result['native_rotation_rad_evaluation_only'])
        item={'case':folder.name,'outcome':result['outcome'],'seconds':result['sim_seconds'],'frames':result['frames'],'native_rotation_deg':native_deg,'estimated_rotation_deg':math.degrees(result['last_decision']['measured_panorama_rotation_rad']),'max_native_center_drift_m':result['max_native_center_drift_m'],'contacts':len(result['contacts']),'algorithm_handover':result['outcome']=='panorama_handover','native_full_turn_within_0p1rad':result['native_rotation_rad_evaluation_only']>=2*math.pi-.1,'source':str(folder.relative_to(ROOT))}
        rows.append(item)
        clip=base64.b64encode(video.read_bytes()).decode()
        cards.append(f'<section><h2>{html.escape(folder.name)}</h2><p>{html.escape(item["outcome"])} · {item["seconds"]:.1f} s · 真实转角 {native_deg:.1f}° · 原生中心漂移 {item["max_native_center_drift_m"]*1000:.2f} mm</p><video controls playsinline preload="metadata" src="data:video/mp4;base64,{clip}"></video></section>')
    history=[]
    for round_path in sorted((ROOT/'outputs').glob('femto_startup_native_20261029_v*')):
        for folder in sorted(round_path.iterdir()):
            if not folder.is_dir():continue
            if (folder/'result.json').exists():
                r=json.loads((folder/'result.json').read_text());history.append({'round':round_path.name,'case':folder.name,'status':r['outcome'],'native_startup_executions':r['native_startup_executions']})
            elif (folder/'failure.json').exists():history.append({'round':round_path.name,'case':folder.name,'status':'infrastructure_failure','native_startup_executions':0})
    table=''.join('<tr>'+''.join('<td>'+html.escape(str(x[k]))+'</td>' for k in ['round','case','status','native_startup_executions'])+'</tr>' for x in history)
    report={'scope':'startup_only_development_regression_new_information_condition','final_round':source.name,'cases':rows,'all_rounds':history,'total_native_startup_executions_all_rounds':sum(h['native_startup_executions'] for h in history),'complete_navigation_executions':0,'full_navigation_success_rate':None,'lidar_used':False,'rotation_clearance_prior_used':True,'stationary_xy_constraint_used':True,'real_hardware_slip_detection_accepted':False,'semantic_model_executed':False}
    (out/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    document='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Femto 深度版：简化第一阶段</title><style>body{margin:0;background:#111d2b;color:#e2edf9;font:16px/1.7 system-ui,sans-serif}main{max-width:1260px;margin:auto;padding:24px}section{background:#1a2b3e;border:1px solid #344a63;padding:20px;border-radius:14px;margin:22px 0}video{width:100%;border-radius:8px;background:#050b12}p{color:#b9cbdf}table{width:100%;border-collapse:collapse}td,th{text-align:left;border-bottom:1px solid #344a63;padding:8px}.scroll{overflow:auto}.note{border-left:3px solid #f5ae48;padding-left:14px}</style><main><h1>固定 Femto Bolt：简化第一阶段</h1><p>新协议默认起点可完整原地转动，阶段一固定执行停稳、分段旋转、真实观测和交接；不搜索前进／倒车脱困点。启动空间保证只授权原地转动，不写入自由地图。</p><p class="note">启动中XY按原地运动模型约束，偏航来自RGB-D匹配；相机不足以直接保证实机打滑检测。碰撞与真实漂移只在独立仿真评估中检查。下列是第一阶段开发回归，完整导航执行为0。</p>'''+''.join(cards)+'''<section><h2>保留全部尝试</h2><p>初轮脚本加载失败、车体返回误判、定位漂移停车与后续修订均保留，不从历史中删除。这些反复使用同一组三个起点，不是独立留出任务。</p><div class="scroll"><table><tr><th>轮次</th><th>案例</th><th>结果</th><th>原生启动执行</th></tr>'''+table+'''</table></div></section><section><h2>输入与验收边界</h2><p>单台相机的原生RGB 1280×720与深度512×512分别接入；RGB采样到深度网格仅用于当前局部里程计，原生RGB仍用于语义接口。保留RGB范围外的深度，未补洞为自由空间。当前使用名义针孔、圆形有效区和零光心平移代理，没有实际Femto标定。</p><p>36个任务单元已重新采样，权重为门口40%、连续切换40%、课桌10%、L区冷启动10%；它们不是36条已完成的导航。第二、三阶段仍保留保守地图与制动检查，完整闭环、语义模型与实机实时性均未验收。</p></section></main></html>'''
    (out/'index.html').write_text(document)
    print(json.dumps({'output':str(out),'cases':len(rows),'algorithm_handovers':sum(x['algorithm_handover'] for x in rows),'total_native_startups_with_history':report['total_native_startup_executions_all_rounds']},ensure_ascii=False))


if __name__=='__main__':main()
