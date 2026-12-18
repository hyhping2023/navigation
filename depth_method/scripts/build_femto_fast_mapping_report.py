"""Render recorded camera evidence and policy maps; never use evaluation GT."""
import argparse,base64,hashlib,html,json,math,subprocess,shutil
from pathlib import Path
import numpy as np
import imageio_ffmpeg
from functools import lru_cache
from PIL import Image,ImageDraw,ImageFont
from matplotlib import colormaps

ROOT=Path(__file__).resolve().parents[1]
FONT='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
@lru_cache(maxsize=32)
def font(size):return ImageFont.truetype(FONT,size)
def load(path):return json.loads(path.read_text())


def map2d(data):
    size=760;canvas=Image.new('RGB',(size,size),'#162432');d=ImageDraw.Draw(canvas)
    n=data['occupied_2d'].shape[0];colors=np.full((n,n,3),[28,42,57],np.uint8)
    partial=data['observed_height_fraction']>0
    colors[partial]=[65,91,112]
    colors[data['full_height_free']]=[66,181,140]
    colors[data['occupied_2d']]=[240,106,89]
    # Crop to +/- 3.25 m in the estimated start frame, not the classroom GT frame.
    lo=np.floor((np.array([-3.25,-3.25])-data['origin'])/float(data['resolution'])).astype(int)
    hi=np.ceil((np.array([3.25,3.25])-data['origin'])/float(data['resolution'])).astype(int)
    image=Image.fromarray(colors[lo[0]:hi[0],lo[1]:hi[1]].transpose(1,0,2)[::-1]).resize((size,size),Image.Resampling.NEAREST)
    canvas.paste(image);d=ImageDraw.Draw(canvas)
    def point(xy):return ((float(xy[0])+3.25)/6.5*size,(3.25-float(xy[1]))/6.5*size)
    for a in range(-3,4):
        d.line([point([a,-3.25]),point([a,3.25])],fill='#536474',width=1)
        d.line([point([-3.25,a]),point([3.25,a])],fill='#536474',width=1)
    q=data['pose'];cs,sn=np.cos(q[2]),np.sin(q[2]);rotation=np.array([[cs,-sn],[sn,cs]])
    corners=np.array([[-.2985,-.2375],[.2775,-.2375],[.2775,.2375],[-.2985,.2375]])@rotation.T+q[:2]
    d.polygon([point(p) for p in corners],fill='#369fee',outline='white',width=3)
    d.line([point(q[:2]),point(q[:2]+.6*np.array([cs,sn]))],fill='#e6f4ff',width=4)
    # Prior outline, never a free-space fill.
    r=.5/6.5*size;cx,cy=point([0,0])
    for angle in range(0,360,20):d.arc((cx-r,cy-r,cx+r,cy+r),angle,angle+10,fill='#efb752',width=2)
    if data['goal'].size:
        x,y=point(data['goal'][:2]);d.ellipse((x-8,y-8,x+8,y+8),outline='#ffda79',width=4)
    d.text((10,10),'SLAM局部坐标｜网格1 m',font=font(23),fill='white')
    panel=Image.new('RGB',(760,410),'#162432');panel.paste(canvas.resize((410,410)),(0,0));label=ImageDraw.Draw(panel)
    for i,text in enumerate(['5 cm网格，等比例显示','红：至少一层实测障碍','绿：全高度新鲜自由','灰蓝：部分高度已观测','深色：未知／证据过期','蓝白：估计车体与朝向','黄虚线：仅原地转动先验',f"自由列 {int(data['full_height_free'].sum())}",f"障碍列 {int(data['occupied_2d'].sum())}"]):label.text((430,20+i*39),text,font=font(20),fill='#c9d9e9')
    return panel


def points3d(data):
    ijk=data['occupied_ijk'];xy=data['origin']+(ijk[:,:2]+.5)*data['resolution']
    return np.column_stack((xy,data['z'][ijk[:,2]]))


def map3d(data):
    w,h=760,410;image=Image.new('RGB',(w,h),'#142331');d=ImageDraw.Draw(image)
    az=math.radians(35);el=math.radians(48);ca,sa=math.cos(az),math.sin(az)
    def project(p):
        p=np.asarray(p);x=p[...,0]*ca-p[...,1]*sa;y=p[...,0]*sa+p[...,1]*ca
        return np.stack([w/2+x*65,h*.64-y*math.sin(el)*65-p[...,2]*math.cos(el)*125],axis=-1)
    for x in range(-3,4):
        for line in [np.array([[x,-3,0],[x,3,0]]),np.array([[-3,x,0],[3,x,0]])]:d.line([tuple(v) for v in project(line)],fill='#34495d')
    cloud=points3d(data);valid=(np.abs(cloud[:,:2])<3.3).all(axis=1);cloud=cloud[valid]
    if len(cloud):
        idx=np.argsort(cloud[:,0]*sa+cloud[:,1]*ca)[::-1];cloud=cloud[idx]
        px=project(cloud).astype(int);color=(colormaps['turbo'](np.clip(cloud[:,2]/1.15,0,1))[...,:3]*255).astype(np.uint8)
        array=np.asarray(image).copy()
        inside=(px[:,0]>=1)&(px[:,0]<w-1)&(px[:,1]>=1)&(px[:,1]<h-1);px=px[inside];color=color[inside]
        for dx,dy in [(0,0),(1,0),(0,1),(1,1)]:array[px[:,1]+dy,px[:,0]+dx]=color
        image=Image.fromarray(array);d=ImageDraw.Draw(image)
    q=data['pose'];p=project([[*q[:2],0],[*q[:2],1.1]])
    d.line([tuple(v) for v in p],fill='#f5f8ff',width=7)
    d.text((15,12),'3D实测占据体素｜颜色表示高度',font=font(23),fill='white')
    d.text((15,h-38),'蓝≈低处　绿≈桌腿　黄红≈台面／上部障碍',font=font(20),fill='#c3d7ea')
    return image


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--round',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--comparison',type=Path,action='append',default=[]);parser.add_argument('--reuse-media',type=Path);a=parser.parse_args()
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False);rows=[];cards=[];clouds={}
    reusable={x['case']:x for x in load(a.reuse_media/'summary.json')['cases']} if a.reuse_media else {}
    folders=list(a.round.iterdir())+a.comparison
    for folder in sorted(folders):
        if not (folder/'result.json').exists():continue
        r=load(folder/'result.json');decisions=[json.loads(x) for x in (folder/'decisions.jsonl').read_text().splitlines()]
        maps={int(p.stem):p for p in (folder/'maps').glob('*.npz')};map_ids=sorted(maps);cache={}
        video=out/(folder.name+'.mp4')
        if folder.name in reusable:
            row=reusable[folder.name]
            assert row['source']==str(folder.resolve().relative_to(ROOT.parent)) and row['frames']==len(decisions)
            for source in a.reuse_media.glob(folder.name+'*'):
                if source.suffix in ['.png','.mp4']:shutil.copy2(source,out/source.name)
            with np.load(maps[map_ids[-1]]) as data:
                cloud=points3d(data);clouds[folder.name]=cloud[::max(1,len(cloud)//16000)].round(3).tolist()
            rows.append(row);clip=base64.b64encode(video.read_bytes()).decode()
            cards.append(f'<section><h2>{html.escape(folder.name)}</h2><p>{row["speed"]} rad/s · 环视交接 {row["handover_s"]} s · 实际模型调用 {row["model_calls"]} 次 · {html.escape(row["outcome"])}</p><video controls playsinline preload="metadata" src="data:video/mp4;base64,{clip}"></video></section>')
            continue
        proc=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-y','-f','rawvideo','-pixel_format','rgb24','-video_size','1600x1080','-framerate','10','-i','-','-an','-c:v','libx264','-threads','2','-preset','fast','-crf','24','-pix_fmt','yuv420p','-movflags','+faststart',str(video)],stdin=subprocess.PIPE)
        peak_targets=0;best_frame=None;last_inference=None;rgb_last=None
        for i,decision in enumerate(decisions):
            image=Image.new('RGB',(1600,1080),'#0c1928');d=ImageDraw.Draw(image)
            d.text((20,12),folder.name+f"｜{r['speed_rad_s']:.1f} rad/s｜真实RGB-D策略推理",font=font(30),fill='#f2f7fd')
            rgb=np.asarray(Image.open(folder/'rgb'/f'{i:06d}.png').convert('RGB')).copy()
            detection=folder/'inference'/f'{i:06d}.response.npz'
            if detection.exists():
                with np.load(detection) as data:
                    masks=data['masks'];count=len(masks)
                    if count:
                        mask=masks.any(axis=0);rgb[mask]=(rgb[mask]*.45+np.array([85,235,150])*.55).astype(np.uint8)
                    if count>peak_targets:peak_targets=count;best_frame=i
                last_inference=i
            image.paste(Image.fromarray(rgb).resize((760,428)),(20,75))
            z=np.asarray(Image.open(folder/'depth_mm'/f'{i:06d}.png'),float)/1000
            yy,xx=np.mgrid[:512,:512];valid=(z>=.25)&(z<=2.88)&((xx+.5-256)**2+(yy+.5-256)**2<=256**2)
            color=(colormaps['turbo'](np.clip(1-(z-.25)/2.63,0,1))[...,:3]*255).astype(np.uint8);color[~valid]=[8,17,29]
            image.paste(Image.fromarray(color).resize((428,428)),(800,75))
            for j,text in enumerate([f"时间 {decision['observation_time_s']:.1f} s",f"阶段 {decision['stage']}",f"观测覆盖 {decision['panorama_fraction']:.0%}",f"停稳视点 {decision['stationary_views']}",f"模型调用 {decision.get('actual_semantic_calls',0)}",f"目标确认 {'是' if decision['target_confirmed'] else '否'}",f"指令 {decision['command_vw']}",f"最近识别帧 {last_inference}"]):d.text((1248,95+j*43),text,font=font(21),fill='#c8d9eb')
            mi=max(k for k in map_ids if k<=i)
            if mi not in cache:
                with np.load(maps[mi]) as data:cache[mi]=(map2d(data),map3d(data))
            image.paste(cache[mi][0],(20,550));image.paste(cache[mi][1],(800,550))
            d.text((20,512),'2D：红=障碍　绿=全高度新鲜自由　灰蓝=部分观测　深色=未知',font=font(22),fill='#c3d8ee')
            d.text((20,970),decision['status']+' / '+decision['tracking']['reason'],font=font(23),fill='#ffca77')
            d.text((20,1012),'RGB绿罩仅显示该帧模型输出；地图只用相机证据。黄虚线为转动先验，不代表自由空间。',font=font(22),fill='#bed0e4')
            d.text((20,1047),'名义Femto仿真代理；推理暂停物理。3D保存高度与遮挡，2D用于平面SE(2)规划。',font=font(21),fill='#8fa8c2')
            if i==len(decisions)-1:image.save(out/(folder.name+'_final.png'))
            if detection.exists() and len(masks) and best_frame==i:image.save(out/(folder.name+'_recognition.png'))
            proc.stdin.write(np.asarray(image).tobytes())
        proc.stdin.close();assert proc.wait()==0
        receipts=[load(p) for p in (folder/'inference').glob('*.receipt.json')]
        with np.load(maps[map_ids[-1]]) as data:
            cloud=points3d(data);clouds[folder.name]=cloud[::max(1,len(cloud)//16000)].round(3).tolist()
            map2d(data).save(out/(folder.name+'_2d.png'));map3d(data).save(out/(folder.name+'_3d.png'))
            voxels=len(cloud);free=int(data['full_height_free'].sum())
        travel=[x for x in decisions if x['stage']>=2]
        row=dict(case=folder.name,id=r['case'],speed=r['speed_rad_s'],handover_s=r['panorama_handover_s'],
            outcome=r['outcome'],sim_s=r['sim_seconds'],contacts=len(r['contacts']),model_calls=r['semantic_calls'],
            model_frames_with_targets=sum(x['targets']>0 for x in receipts),model_wall_s=sum(x['model_wall_s'] for x in receipts),
            target_confirmed_frames=sum(x['target_confirmed'] for x in decisions),stage2_nonzero_commands=sum(any(x['command_vw']) for x in travel),
            occupied_voxels=voxels,full_height_free_columns=free,complete_navigation_executions=r['complete_navigation_executions'],
            source=str(folder.resolve().relative_to(ROOT.parent)),frames=len(decisions))
        rows.append(row);clip=base64.b64encode(video.read_bytes()).decode()
        cards.append(f'<section><h2>{html.escape(folder.name)}</h2><p>{row["speed"]} rad/s · 环视交接 {row["handover_s"]} s · 实际模型调用 {row["model_calls"]} 次 · {html.escape(row["outcome"])}</p><video controls playsinline preload="metadata" src="data:video/mp4;base64,{clip}"></video></section>')
    history=[]
    for round_path in sorted(a.round.parent.glob('femto_fast_map_native_20261029_v*')):
        for folder in sorted(round_path.iterdir()):
            if (folder/'failure.json').exists():history.append(dict(round=round_path.name,case=folder.name,outcome='infrastructure_failure_before_first_policy_frame',navigation_runs=0))
            elif (folder/'result.json').exists():
                item=load(folder/'result.json');history.append(dict(round=round_path.name,case=folder.name,outcome=item['outcome'],navigation_runs=item['complete_navigation_executions']))
    summary=dict(scope='development_regression_not_heldout',cases=rows,history=history,
        old_same_door_startup_baseline=dict(speed_rad_s=.35,handover_s=25.1,source='depth_method/outputs/femto_startup_native_20261029_v5/door',new_execution=False),
        complete_navigation_executions=sum(x['complete_navigation_executions'] for x in rows),
        successes=sum(x['outcome']=='arrived_rgbd_confirmed' for x in rows),
        lidar_used=False,policy_receives_GT=False,depth_source='native_measured_optical_axis_depth_not_monocular_prediction')
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    table=''.join('<tr>'+''.join('<td>'+html.escape(str(x[k]))+'</td>' for k in ['case','speed','handover_s','model_calls','model_frames_with_targets','stage2_nonzero_commands','outcome'])+'</tr>' for x in rows)
    document='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Femto：加速环视、2D/3D地图与真实推理</title><style>body{overflow-wrap:anywhere;margin:0;background:#0c1928;color:#e4effa;font:16px/1.7 system-ui}main{max-width:1280px;margin:auto;padding:22px}section{background:#172b3e;border:1px solid #304d67;border-radius:12px;margin:22px 0;padding:20px}video{width:100%;background:#020810}p{color:#bfd0e2}canvas{width:100%;height:520px;background:#102131;touch-action:none}table{border-collapse:collapse;min-width:1000px}td,th{padding:8px;border-bottom:1px solid #35506a;text-align:left}.scroll{overflow:auto}select,input{font-size:16px;margin:8px;color:#153049}label{display:flex;flex-wrap:wrap;align-items:center;gap:6px;max-width:100%}select{max-width:100%}canvas{display:block;max-width:100%}section{min-width:0}h1{line-height:1.3}</style><main><h1>Femto：加速环视与相机避障地图</h1><p>真实执行原生轮式仿真闭环，并调用冻结SAM 3.1当前帧模型。RGB-D定位和地图只读取相机数据；仿真位姿、碰撞查询仅用于设置和独立评估。启动XY仍受原地模型约束，起点可完整转动是额外协议先验。</p><section><h2>为什么同时保留2D和3D</h2><p>深度为相机的米制测量，未调用单目深度网络。3D体素保存桌腿、台面、机器人双臂所在高度与遮挡；只有对应高度实际可见，才产生自由证据。2D将机器人高度范围投影为障碍／全高度自由／部分观测／未知，用于SE(2)底盘路径与制动扫掠。地面机器人继续进行平面规划，无需改成三维位置路径搜索。</p><p>当前配置保守要求0.05–1.15 m全部高度被新鲜证明自由，3秒后自由证据失效，障碍保留；固定相机近地与自身遮挡仍可能阻止平移。这些图没有将未知区涂绿，完整环视也不等于近场全高度可通行。</p></section><section><h2>执行记录</h2><div class="scroll"><table><tr><th>案例</th><th>rad/s</th><th>环视秒</th><th>模型调用</th><th>检测到目标帧</th><th>后续非零指令</th><th>结果</th></tr>'''+table+'''</table></div><p>速度对照复用既有开发起点。模型检测到目标、几何确认目标、完成导航分别统计；失败和安全停车保留。同步推理暂停物理，仿真秒数不能代表实机墙钟速度。</p></section>'''+''.join(cards)+'''<section><h2>交互查看最终3D占据图</h2><p>拖动旋转，滚轮缩放，用高度滑块分离桌腿与上部障碍。点颜色表示高度；未绘点区域包括自由和未知，不能按空白推断可通行。所有坐标均在各案例的估计起点坐标系中。</p><select id="case"></select><label>最高显示高度 <input id="height" type="range" min="0.1" max="1.15" value="1.15" step="0.05"><span id="heightValue">1.15 m</span></label><canvas id="cloud" width="1200" height="520"></canvas></section><section><h2>边界与证据</h2><p>单台固定相机、保留双臂；名义RGB 1280×720、深度512×512、无真实畸变及双光心平移标定。地图采用5 cm体素，只涵盖配置的机器人碰撞高度。没有开启雷达、GT地图、参考功能点坐标或未知区穿越权限。原v8final与rgbd-v1冻结入口不变。</p><p>视频展示实际保存的RGB、原生深度、策略地图及指令；不是预先生成轨迹。附带summary、逐帧日志、模型严格加载回执、源码快照和占据数据。交接后的停车仍属于失败尝试，不能称完整导航通过。</p></section></main><script>const clouds='''+json.dumps(clouds,separators=(',',':'))+''';const select=document.querySelector('#case'),canvas=document.querySelector('#cloud'),ctx=canvas.getContext('2d'),height=document.querySelector('#height');for(const name of Object.keys(clouds)){const o=document.createElement('option');o.textContent=name;o.value=name;select.appendChild(o)}let az=.7,el=.7,scale=58,drag=null;function draw(){const ratio=devicePixelRatio||1;canvas.width=canvas.clientWidth*ratio;canvas.height=520*ratio;ctx.setTransform(ratio,0,0,ratio,0,0);const w=canvas.clientWidth,h=520;ctx.clearRect(0,0,w,h);const ca=Math.cos(az),sa=Math.sin(az),ce=Math.cos(el),se=Math.sin(el);const project=p=>{const x=p[0]*ca-p[1]*sa,y=p[0]*sa+p[1]*ca;return[w/2+x*scale,h*.65-y*se*scale-p[2]*ce*scale*2]};ctx.strokeStyle='#38536d';for(let k=-4;k<=4;k++){for(const line of [[[k,-4,0],[k,4,0]],[[-4,k,0],[4,k,0]]]){const a=project(line[0]),b=project(line[1]);ctx.beginPath();ctx.moveTo(...a);ctx.lineTo(...b);ctx.stroke()}}const pts=(clouds[select.value]||[]).filter(p=>p[2]<=+height.value).sort((a,b)=>(b[0]-a[0])*sa+(b[1]-a[1])*ca);for(const p of pts){const xy=project(p);ctx.fillStyle=`hsl(${230-p[2]/1.15*230} 90% 62%)`;ctx.fillRect(xy[0],xy[1],2.5,2.5)}ctx.fillStyle='#e0edfa';ctx.font='16px system-ui';ctx.fillText('仅实测占据体素 · 非GT模型',14,28)}select.onchange=draw;height.oninput=()=>{document.querySelector('#heightValue').textContent=height.value+' m';draw()};canvas.onpointerdown=e=>{drag=[e.clientX,e.clientY];canvas.setPointerCapture(e.pointerId)};canvas.onpointerup=()=>drag=null;canvas.onpointermove=e=>{if(!drag)return;az+=(e.clientX-drag[0])*.01;el=Math.max(.1,Math.min(1.5,el+(e.clientY-drag[1])*.006));drag=[e.clientX,e.clientY];draw()};canvas.onwheel=e=>{e.preventDefault();scale=Math.max(20,Math.min(180,scale*Math.exp(-e.deltaY*.001)));draw()};window.onresize=draw;draw();</script>'''
    history_table=''.join('<tr>'+''.join('<td>'+html.escape(str(x[k]))+'</td>' for k in ['round','case','outcome','navigation_runs'])+'</tr>' for x in history)
    history_section='<section><h2>历史尝试与速度对照</h2><p>继承的同门口0.35 rad/s启动为25.1秒，不是本轮重跑。新0.6 rad/s对照为18.1秒，0.8为16.1秒。额外操作区同起点：0.8在5.8秒丢失定位，0.6用18.0秒完成，0.35用25.0秒完成。后两例为无语义模型的独立启动诊断，不算新增导航。默认选择0.6 rad/s，0.8保留实验候选；第二、三阶段规划保持0.4 rad/s。本轮六次冻结导航候选的规划器曾继承0.8上限，但后续均未执行非零动作，后补解耦不冒充新导航复测。</p><p>六次导航共238次SAM调用，24帧有案板掩码，联合几何确认均未通过，完整导航0/6。首轮5个语义进程在首帧因GPU上下文错误中断，没有形成策略轨迹；修正后另建目录重跑，原失败完整保留。</p><div class="scroll"><table><tr><th>轮次</th><th>案例</th><th>结果</th><th>导航尝试数</th></tr>'+history_table+'</table></div></section>'
    document=document.replace('</main><script>',history_section+'</main><script>')
    (out/'index.html').write_text(document)
    print(json.dumps(summary,ensure_ascii=False))


if __name__=='__main__':main()
