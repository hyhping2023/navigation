"""Native three-stage attempt report with camera maps and independent scoring."""
import argparse,base64,html,json,math,subprocess,time,re
from pathlib import Path
from functools import lru_cache
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from matplotlib import colormaps
import imageio_ffmpeg

ROOT=Path(__file__).resolve().parents[1]
LABELS={'workarea_board':'操作区 → 案板','board_then_sink':'先自主到案板 → 连续去洗手槽','door_fridge':'门口 → 冰箱','door_board':'门口 → 案板','workarea_sink':'操作区 → 洗手槽','board_aligned_smoke':'附加短距测试 → 案板','sink_aligned_smoke':'附加短距测试 → 洗手槽','direct_close':'直接接近 · 12厘米目标','peek_left_close':'左侧补看后接近 · 12厘米目标','peek_right_close':'右侧补看后接近 · 12厘米目标','same_start_adaptive':'原起点 · 认证观测位置后接近','nearfield_close':'新近场起点 · 12厘米精调验证','same_start_refined':'原起点 · 补看后重新确认目标','aligned_center':'近场A · 原近场起点','aligned_left':'近场B · 左侧偏移与偏航','aligned_right':'近场C · 右侧偏移与偏航','aligned_skew':'近场D · 17°初始偏航','baseline_center':'同起点对照 · 原朝向容差'}
@lru_cache(maxsize=32)
def font(n):return ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',n)
def load(p):return json.loads(p.read_text())


def top_map(m,path,truth,anchor):
    image=Image.new('RGB',(760,410),'#142333');d=ImageDraw.Draw(image)
    points=[np.array([[0.,0.]]),path[:,:2]]
    if 'target_center' in m and m['target_center'].size:points.append(m['target_center'][None,:2])
    if m['goal'].size:points.append(m['goal'][None,:2])
    points=np.concatenate(points);low=points.min(0);high=points.max(0)
    center=(low+high)/2;extent=max(6.5,float((high-low).max())+1.5)
    half=extent/2;lo=m['origin'];res=float(m['resolution']);n=m['occupied_2d'].shape[0]
    xx,yy=np.meshgrid(np.arange(410),np.arange(410),indexing='xy')
    world=np.stack((center[0]+(xx+.5-205)/410*extent,center[1]-(yy+.5-205)/410*extent),axis=-1)
    cells=np.floor((world-lo)/res).astype(int);valid=((cells>=0)&(cells<n)).all(axis=2);c=np.clip(cells,0,n-1)
    color=np.full((410,410,3),[26,41,56],np.uint8)
    partial=m['observed_height_fraction'][c[:,:,0],c[:,:,1]]>0;color[valid&partial]=[65,91,112]
    known=m['full_height_free'][c[:,:,0],c[:,:,1]];hit=m['occupied_2d'][c[:,:,0],c[:,:,1]]
    color[valid&known]=[65,177,137];color[valid&hit]=[237,106,90];image.paste(Image.fromarray(color),(0,0));d=ImageDraw.Draw(image)
    def p(xy):return ((float(xy[0])-center[0])/extent*410+205,205-(float(xy[1])-center[1])/extent*410)
    for a in range(-6,7):
        d.line([p([a,center[1]-half]),p([a,center[1]+half])],fill='#536477')
        d.line([p([center[0]-half,a]),p([center[0]+half,a])],fill='#536477')
    if len(truth)>1:d.line([p(v) for v in truth],fill='#919daa',width=2)
    if len(path)>1:d.line([p(v) for v in path[:,:2]],fill='#8ee5ff',width=3)
    if len(anchor)>=2:
        cx,cy=p(anchor[:2]);r=.5/extent*410
        for a in range(0,360,20):d.arc((cx-r,cy-r,cx+r,cy+r),a,a+10,fill='#f7bb58',width=2)
    q=m['pose'];cs,sn=math.cos(q[2]),math.sin(q[2]);rot=np.array([[cs,-sn],[sn,cs]])
    corners=np.array([[-.2985,-.2375],[.2775,-.2375],[.2775,.2375],[-.2985,.2375]])@rot.T+q[:2]
    d.polygon([p(v) for v in corners],fill='#379ce4',outline='white',width=2);d.line([p(q[:2]),p(q[:2]+.5*np.array([cs,sn]))],fill='white',width=3)
    if m['goal'].size:
        goal=m['goal'];x,y=p(goal[:2]);d.ellipse((x-5,y-5,x+5,y+5),outline='#ffe098',width=3)
        d.text((x+8,y-20),'P',font=font(19),fill='#ffe098')
        d.line([p(goal[:2]),p(goal[:2]+.45*np.array([math.cos(goal[2]),math.sin(goal[2])]))],fill='#ffe098',width=3)
    if 'target_center' in m and m['target_center'].size:
        x,y=p(m['target_center'][:2]);color='#ff70d9' if bool(m['target_confirmed']) else '#c799c0'
        d.polygon([(x,y-7),(x+7,y),(x,y+7),(x-7,y)],outline=color,fill=color if bool(m['target_confirmed']) else None)
        d.text((x+10,y-18),'T',font=font(20),fill=color)
    lines=['2D相机地图／3D车体检查','T：估计物体位置(菱形)','P：估计停靠点＋朝向','实心T已确认；空心为候选','红障碍／绿全高度有效自由','灰蓝部分观测／深色未知','黄虚线：固定起点先验','浅蓝估计轨迹／灰真值评估','目标标记只取相机估计']
    for i,t in enumerate(lines):d.text((430,15+i*40),t,font=font(20),fill='#c8daec')
    return image


def map3d(m,path):
    w,h=760,410;image=Image.new('RGB',(w,h),'#122333');d=ImageDraw.Draw(image)
    center=(np.minimum(path[:,:2].min(0),0)+np.maximum(path[:,:2].max(0),0))/2
    ca,sa=math.cos(.65),math.sin(.65)
    def proj(points):
        a=np.asarray(points,dtype=float).copy();a[...,:2]-=center;x=a[...,0]*ca-a[...,1]*sa;y=a[...,0]*sa+a[...,1]*ca
        return np.stack([w/2+x*63,h*.65-y*.72*63-a[...,2]*92],axis=-1)
    for k in range(-5,7):
        for a in [np.array([[k,-5,0],[k,6,0]]),np.array([[-5,k,0],[6,k,0]])]:d.line([tuple(v) for v in proj(a)],fill='#344a5f')
    ijk=m['occupied_ijk'];cloud=np.column_stack((m['origin']+(ijk[:,:2]+.5)*m['resolution'],m['z'][ijk[:,2]]))
    if len(cloud):
        order=np.argsort(cloud[:,0]*sa+cloud[:,1]*ca)[::-1];cloud=cloud[order];xy=proj(cloud).astype(int)
        rgb=(colormaps['turbo'](np.clip(cloud[:,2]/1.15,0,1))[...,:3]*255).astype(np.uint8)
        good=(xy[:,0]>=0)&(xy[:,0]<w-1)&(xy[:,1]>=0)&(xy[:,1]<h-1);xy=xy[good];rgb=rgb[good];array=np.asarray(image).copy()
        for dx,dy in [(0,0),(1,0),(0,1),(1,1)]:array[xy[:,1]+dy,xy[:,0]+dx]=rgb
        image=Image.fromarray(array);d=ImageDraw.Draw(image)
    if len(path)>1:d.line([tuple(v) for v in proj(np.column_stack((path[:,:2],np.full(len(path),.06))))],fill='#a2eaff',width=3)
    q=m['pose'];d.line([tuple(v) for v in proj([[*q[:2],0],[*q[:2],1.1]])],fill='white',width=6)
    d.text((15,10),'3D相机占据体素｜按高度着色',font=font(23),fill='white');return image,cloud


def main():
    p=argparse.ArgumentParser();p.add_argument('--round',type=Path,required=True);p.add_argument('--smoke-round',type=Path);p.add_argument('--comparison-round',type=Path,action='append',default=[]);p.add_argument('--wait-for-completion',action='store_true');p.add_argument('--close-comparison',action='store_true');p.add_argument('--aligned-comparison',action='store_true');p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False);cases=[];cards=[];clouds={}
    folders=[(folder,'primary') for folder in sorted(a.round.iterdir())]
    if a.smoke_round:folders += [(folder,'aligned_short_smoke') for folder in sorted(a.smoke_round.iterdir())]
    for comparison in a.comparison_round:folders += [(folder,'earlier_close_candidate') for folder in sorted(comparison.iterdir())]
    for folder,cohort in folders:
        while a.wait_for_completion and (folder/'run_config.json').exists() and not (folder/'result.json').exists():
            if (folder/'failure.json').exists():raise RuntimeError('Native case failed before completion: '+str(folder))
            time.sleep(1.)
        if not (folder/'result.json').exists():continue
        result=load(folder/'result.json');score=load(folder/'scoring_eval_only.json');ds=[json.loads(x) for x in (folder/'decisions.jsonl').read_text().splitlines()]
        poses=np.array([d['estimated_pose_se2'] for d in ds]);states=np.load(folder/'states_eval_only.npy')
        categories={int(f.stem.split('.')[0]):load(f)['category'] for f in (folder/'inference').glob('*.receipt.json')}
        base=states[0,1:3];yaw=states[0,4];cs,sn=math.cos(yaw),math.sin(yaw);gt=(states[:,1:3]-base)@np.array([[cs,-sn],[sn,cs]])
        maps={int(f.stem):f for f in (folder/'maps').glob('*.npz')};cache={};video=out/(folder.name+'.mp4')
        anchors={}
        for d in ds:anchors.setdefault(d['leg'],np.asarray(d['estimated_pose_se2']))
        proc=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-y','-f','rawvideo','-pixel_format','rgb24','-video_size','1600x1080','-framerate','10','-i','-','-an','-c:v','libx264','-threads','2','-preset','fast','-crf','24','-pix_fmt','yuv420p','-movflags','+faststart',str(video)],stdin=subprocess.PIPE)
        for i,d in enumerate(ds):
            image=Image.new('RGB',(1600,1080),'#0c1928');draw=ImageDraw.Draw(image);draw.text((20,12),LABELS.get(folder.name,folder.name)+'｜三阶段RGB-D原生轮式闭环',font=font(30),fill='white')
            rgb=np.asarray(Image.open(folder/'rgb'/f'{i:06d}.png').convert('RGB')).copy();maskfile=folder/'inference'/f'{i:06d}.response.npz'
            if maskfile.exists():
                with np.load(maskfile) as f:
                    if len(f['masks']):
                        mask=f['masks'].any(axis=0);rgb[mask]=(rgb[mask]*.45+np.array([70,240,155])*.55).astype(np.uint8)
            image.paste(Image.fromarray(rgb).resize((760,428)),(20,75));z=np.asarray(Image.open(folder/'depth_mm'/f'{i:06d}.png'),float)/1000
            yy,xx=np.mgrid[:512,:512];valid=(z>=.25)&(z<=2.88)&((xx+.5-256)**2+(yy+.5-256)**2<=256**2);color=(colormaps['turbo'](np.clip(1-(z-.25)/2.63,0,1))[...,:3]*255).astype(np.uint8);color[~valid]=[8,17,29]
            image.paste(Image.fromarray(color).resize((428,428)),(800,75))
            category=categories[max(k for k in categories if k<=i)];category_label={'board':'案板','fridge':'冰箱','sink':'洗手槽'}[category]
            texts=[f"时间 {d['observation_time_s']:.1f} s",f"阶段 {d['stage']}／3",f"段{d['leg']+1} · {category_label}",f"定位 {'有效' if d['tracking']['tracked'] else '拒绝'}",f"目标确认 {'是' if d['target_confirmed'] else '否'}",f"模型调用 {d.get('actual_semantic_calls',0)}",f"v {d['command_vw'][0]:.3f} m/s",f"ω {d['command_vw'][1]:.3f} rad/s",f"启动先验：允许起步"]
            if str(d.get('goal_profile','')).startswith('closer_board'):texts[-1]=f"估计桌边 {d['estimated_nearest_body_gap_m']*100:.1f} cm" if 'estimated_nearest_body_gap_m' in d else '停车目标：12 cm'
            for j,t in enumerate(texts):draw.text((1248,90+j*45),t,font=font(21),fill='#c5d9ed')
            key=max(k for k in maps if k<=i);truth=gt[states[:,0]<=d['observation_time_s']]
            if key not in cache:
                with np.load(maps[key]) as m:cache[key]=(top_map(m,poses[:key+1],truth,anchors[ds[key]['leg']]),map3d(m,poses[:key+1])[0])
            image.paste(cache[key][0],(20,550));image.paste(cache[key][1],(800,550));draw.text((20,512),'RGB绿罩为该帧真实SAM输出；深度、地图、指令均来自实际运行记录',font=font(22),fill='#bbd0e6')
            draw.text((20,972),d['status']+' / '+d['tracking']['reason'],font=font(22),fill='#ffca79')
            draw.text((20,1013),'新条件：起点0.50 m区域可支持起步通行；地图不填先验。单相机，无雷达与GT定位。',font=font(22),fill='#c2d3e5')
            draw.text((20,1047),'同步推理暂停物理，非实机实时性验证。原v8final、rgbd-v1及前轮失败保持。',font=font(21),fill='#8da7c0')
            if i==len(ds)-1:image.save(out/(folder.name+'_final.png'))
            proc.stdin.write(np.asarray(image).tobytes())
        proc.stdin.close();assert proc.wait()==0
        (out/(folder.name+'_video_ready.json')).write_text(json.dumps({'source_case':str(folder.resolve()),'video':video.name,'complete':True}))
        with np.load(maps[max(maps)]) as m:_,cloud=map3d(m,poses);clouds[folder.name]=cloud[::max(1,len(cloud)//15000)].round(3).tolist()
        receipts=[load(f) for f in (folder/'inference').glob('*.receipt.json')]
        row=dict(case=folder.name,cohort=cohort,outcome=result['outcome'],seconds=result['sim_seconds'],handover_s=result['panorama_handover_s'],
            strict=score['strict_success'],practical=score['practical_success'],position_error_m=score['GT_position_error_m'],yaw_error_rad=score['GT_yaw_error_rad'],
            stage3=any(d['stage']==3 for d in ds),translation_commands=sum(d['command_vw'][0]>0 for d in ds),
            physical_path_m=float(np.linalg.norm(np.diff(states[:,1:3],axis=0),axis=1).sum()),model_calls=result['semantic_calls'],mask_frames=sum(f['targets']>0 for f in receipts),
            contacts=len(result['contacts']),collision=bool(result['contacts']) or result['outcome']=='collision',source=str(folder.resolve().relative_to(ROOT.parent)),frames=len(ds),leg_results=result['leg_results'],wall_seconds=result['wall_seconds'],
            final_localization_position_error_m=float(np.linalg.norm(poses[-1,:2]-gt[-1])))
        if 'GT_nearest_body_front_gap_m' in score:row.update(nearest_body_front_gap_m=score['GT_nearest_body_front_gap_m'],lateral_error_m=score['GT_lateral_error_m'],new_close_goal=True)
        run_config=load(folder/'run_config.json');manifest=load(Path(run_config['cases']));setup=next(c for c in manifest['cases'] if c['id']==run_config['case_id'])
        row.update(profile=run_config.get('goal_profile','standard'),initial_xy=setup['start_xy'],initial_yaw_rad=setup['start_yaw'],terminal_external_view=(folder/'terminal_external_eval_only.png').exists())
        cases.append(row);clip=base64.b64encode(video.read_bytes()).decode();legs='；'.join(f"{v['category']}：{v['outcome']}（{v['sim_s']}秒）" for v in result['leg_results'])
        if folder.name=='board_then_sink' and not result['leg_results']:legs='未完成案板源点确认，洗手槽段未启动；误差按最终洗手槽目标独立评分。'
        gap_text=f"独立车体前沿距桌边 {row['nearest_body_front_gap_m']*100:.1f} cm（目标12 cm） · " if 'nearest_body_front_gap_m' in row else ''
        cards.append(f'<section><h2>{html.escape(LABELS.get(folder.name,folder.name))}</h2><p>{gap_text}{html.escape(row["outcome"])} · 真实路径 {row["physical_path_m"]:.2f} m · 位置误差 {row["position_error_m"]*100:.1f} cm · 朝向误差 {math.degrees(row["yaw_error_rad"]):.1f}° · 严格 {row["strict"]}／实用 {row["practical"]}</p><p>{html.escape(legs)}</p><video controls playsinline preload="metadata" src="data:video/mp4;base64,{clip}"></video></section>')
    history=[]
    for round_path in sorted(a.round.parent.glob('femto_three_stage_native_20261029_v*')):
        for folder in sorted(round_path.iterdir()):
            if (folder/'result.json').exists():
                r=load(folder/'result.json');history.append(dict(round=round_path.name,case=folder.name,outcome=r['outcome']))
            elif (folder/'failure.json').exists():history.append(dict(round=round_path.name,case=folder.name,outcome='infrastructure_failure'))
    primary=[c for c in cases if c['cohort']=='primary'];smoke=[c for c in cases if c['cohort']=='aligned_short_smoke']
    summary=dict(scope='new_user_authorized_cleared_start_condition_development',cases=cases,primary_cases=len(primary),strict=sum(c['strict'] for c in primary),practical=sum(c['practical'] for c in primary),smoke_cases=len(smoke),smoke_strict=sum(c['strict'] for c in smoke),smoke_practical=sum(c['practical'] for c in smoke),history=history,
        closer_goal_comparison=a.close_comparison,static_memory_age_s=30,static_memory_min_observations=2,static_memory_pose_budget_m=.025,lidar=False,GT_policy_input=False,start_prior_written_to_map=False)
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    table=''.join('<tr>'+''.join('<td>'+html.escape(str(c[k]))+'</td>' for k in ['cohort','case','handover_s','translation_commands','stage3','strict','practical','outcome'])+'</tr>' for c in cases)
    hist=''.join('<tr><td>'+html.escape(h['round'])+'</td><td>'+html.escape(h['case'])+'</td><td>'+html.escape(h['outcome'])+'</td></tr>' for h in history)
    document='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Femto三阶段实际导航</title><style>body{margin:0;background:#0c1928;color:#e5eff9;font:16px/1.7 system-ui;overflow-wrap:anywhere}main{max-width:1280px;margin:auto;padding:22px}section{background:#182c40;padding:20px;margin:22px 0;border:1px solid #35516b;border-radius:12px;min-width:0}video{width:100%;background:black}table{border-collapse:collapse;min-width:1000px}td,th{padding:8px;border-bottom:1px solid #3b526b;text-align:left}.scroll{overflow:auto}p{color:#bfcee0}canvas{width:100%;height:520px;display:block;touch-action:none}select,input{font-size:16px;margin:8px;max-width:100%}label{display:flex;flex-wrap:wrap;align-items:center;gap:6px}h1{line-height:1.3}</style><main><h1>Femto：三阶段原生轮式导航</h1><p>这是反复使用开发起点的原生仿真执行，完整导航尚未验收。实际执行停稳环视、探索／目标接近、几何精调与停稳确认；真实SAM 3.1当前帧推理，RGB-D定位。是否进入第三阶段、是否到达及独立真值误差逐例列出，不能用阶段交接代替成功。</p><section><h2>新增信息条件</h2><p>用户明确允许将已验证的起点半径0.50米空间，登记为可转动和起步通行的先验。先验锚定起点，不随机器人搬移，不写入相机地图；测得障碍否决。区域外仍须实测深度与完整车体、所有制动分支检查。单台固定Femto名义代理、双臂保留、无雷达，无环境GT输入策略。此条件比前轮仅可旋转更强，成绩分开登记。</p><p>3D检查采用已登记仿真碰撞代理：只豁免当前实际代理体积，不豁免整个包围盒空隙和新扫入未知空间。静态自由证据除3秒近期层外，需至少2帧、30秒内、来源位姿预算差不超过2.5厘米；占据证据保留。绿色仅表示整列高度投影通过；局部3D车体还可使用原始深度的细分证明、当前自身代理豁免和独立的起点先验，不要求整列都变绿。该预算模型与碰撞代理均未做实机认证。</p></section><section><h2>本轮结果</h2><div class="scroll"><table><tr><th>案例</th><th>交接仿真秒</th><th>平移指令</th><th>进入阶段三</th><th>严格</th><th>实用</th><th>结果</th></tr>'''+table+'''</table></div><p>严格判定：策略确认到达，且独立仿真位置误差≤8厘米、朝向误差≤0.12弧度，无碰撞；实用为≤15厘米／0.20弧度。参考功能点仅用于结束后的评分，不进入策略。浅蓝为估计轨迹，灰色真值轨迹只作独立评估。累计路程包括原地转动时的底盘漂移；连续任务会列出自主完成的源点段，只有切换后才算执行第二目标。</p></section>'''+''.join(cards)+'''<section><h2>交互3D占据图</h2><p>拖动旋转，滚轮缩放。颜色表示高度；未绘点区域可能是自由或未知。图中只包含相机实测体素，不含启动圆的自由填充。</p><select id="case"></select><label>显示高度上限<input id="height" type="range" min="0.1" max="1.15" value="1.15" step="0.05"><span id="heightValue">1.15 m</span></label><canvas id="cloud"></canvas></section><section><h2>全部尝试</h2><p>首轮边界保守停车保留；后轮修正整格跨圆边界的拒绝，并用实测局部平面交点改善RGB特征深度，未填补地图。最新轮次增加原生宽视场深度的完整SE(2)配准，联合估计X、Y与偏航，拒绝地板或单面墙退化；不固定平移量。进入位置容差后先制动，再交给朝向精调。各轮逐步加入局部深度精查、原生RGB-D度量定位、前后向光流和目标身份保留；被拒绝的裁切候选不会更新旧目标时间。反复使用开发起点，不是独立留出集。同步推理暂停物理，不代表实机实时性。36任务全量协议尚未执行。</p><div class="scroll"><table><tr><th>轮次</th><th>案例</th><th>结果</th></tr>'''+hist+'''</table></div></section></main>'''
    document=document.replace('<h2>本轮结果</h2>',f'<h2>主开发三例：严格{summary["strict"]}/{len(primary)}，实用{summary["practical"]}/{len(primary)}，碰撞{sum(c["collision"] for c in primary)}/{len(primary)}</h2><p>附加短距测试：严格{summary["smoke_strict"]}/{len(smoke)}，实用{summary["smoke_practical"]}/{len(smoke)}。这两条新增起点朝向功能点，初始参考误差0.20 m，只验证短距接近和停稳链路，单独列出，不用于提高主开发三例成绩。</p>')
    document=document.replace('<tr><th>案例</th><th>交接仿真秒</th>','<tr><th>类型</th><th>案例</th><th>交接仿真秒</th>')
    document=document.replace('半径0.50米空间','半径0.50米、离地0.05–1.15米空间').replace('该预算模型与碰撞代理均未做实机认证。','图中的全高度指0.05–1.15 m实验网格。该预算模型与碰撞代理均未做实机认证。')
    if a.close_comparison:
        baseline=load(ROOT/'outputs/femto_three_stage_preflight_20261029_v1/far_stop_distance_audit.json')
        safe=[c for c in cases if not c['collision'] and 'nearest_body_front_gap_m' in c]
        best=min(safe,key=lambda c:(not c['practical'],c['lateral_error_m']>.15 or c['yaw_error_rad']>.20,c['nearest_body_front_gap_m'])) if safe else None
        summary['far_baseline_gap_m']=baseline['GT_nearest_body_front_gap_m'];summary['closest_case']=None if best is None else best['case'];summary['closest_gap_m']=None if best is None else best['nearest_body_front_gap_m']
        (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
        document=document.replace('主开发三例：','同一起点三种接近策略：')
        start=document.index('<p>附加短距测试：');end=document.index('</p>',start)+4
        document=document[:start]+'<p>本页为用户要求更靠近后的新停车任务。同一起点分别测试直接接近、左侧补看、右侧补看，不是三个独立留出任务。</p>'+document[end:]
        start=document.index('严格判定：');end=document.index('浅蓝为估计轨迹',start)
        document=document[:start]+'新目标按实测桌边规划车体前沿12厘米停距。新严格评分：策略确认到达、独立BBox桌前沿间距7.5–18厘米、切向误差≤8厘米、朝向误差≤0.12弧度、无碰撞；实用为5–25厘米／15厘米／0.20弧度。真值几何仅在设置和事后评分使用，不进入策略。旧目标参考点与旧评分保持。'+document[end:]
        close_rows=''.join('<tr><td>'+html.escape(LABELS.get(c['case'],c['case']))+'</td><td>'+('新近场起点' if c['case']=='nearfield_close' else '原起点')+'</td><td>'+f"{c['nearest_body_front_gap_m']*100:.1f}"+'</td><td>'+str(c['strict'])+' / '+str(c['practical'])+'</td><td>'+html.escape(c['outcome'])+'</td></tr>' for c in cases)
        begin=document.index('<table>');end=document.index('</table>',begin)+len('</table>')
        document=document[:begin]+'<table><tr><th>策略</th><th>起点条件</th><th>独立车体至桌边间距 cm</th><th>新目标严格／实用</th><th>结果</th></tr>'+close_rows+'</table>'+document[end:]
        document=document.replace('Femto：三阶段原生轮式导航','案板：更靠近的真实推理仿真')
        best_text='无有效结果' if best is None else f"{best['nearest_body_front_gap_m']*100:.1f}厘米（{LABELS.get(best['case'],best['case'])}）"
        note=f'<section><h2>停车距离对照</h2><p>用户指出旧案板案例过远。独立审计旧车体前沿距桌边为{baseline["GT_nearest_body_front_gap_m"]*100:.1f}厘米；新名义目标12厘米。本轮无碰撞候选中最接近的实际停距为{best_text}，各例是否完成新目标另列。当前结果不证明已找到所有可能路线中的最近位置。</p><p>相机安装、0.50米固定起点先验、区域外实测深度与全部制动检查保持。侧向补看是实际轮式运动和深度观测，不扩大先验或填补地图。</p></section>'
        same_start=[c for c in safe if c['case']!='nearfield_close']
        if same_start:
            original_best=min(same_start,key=lambda c:c['nearest_body_front_gap_m'])
            note+=f'<section><h2>原起点路线仍未达到12厘米</h2><p>原起点最佳实际停距{original_best["nearest_body_front_gap_m"]*100:.1f}厘米，旧录像为{baseline["GT_nearest_body_front_gap_m"]*100:.1f}厘米。近场12厘米精调若通过，属于另一个更近的新起点，其固定先验覆盖也不同，不能归为原路线成功。</p></section>'
        document=document.replace('</h1>','</h1>'+note,1)
        document=re.sub(r'<h2>同一起点三种接近策略：.*?</h2>','<h2>各例停距与结果（开发对照，条件逐例标注）</h2>',document)
        if any(c['case']=='nearfield_close' for c in cases):
            document=document.replace('同一起点三种接近策略：','原起点接近与新近场精调分别验证：').replace('同一起点分别测试直接接近、左侧补看、右侧补看，不是三个独立留出任务。','本页将原起点的认证补看复测，与新近场起点的最后一段精调分列。近场成功不能作为原起点路线成功；两例不是独立留出集。')
            if a.comparison_round:document=document.replace('两例不是独立留出集。','另保留早期直接接近、左右补看及旧补看衔接的原结果，不合并为独立任务成功率。')
    if a.aligned_comparison:
        from aligned_nearfield_presentation import aligned_document
        document,summary=aligned_document(ROOT,out,cases,cards,summary,LABELS)
        (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    old=(ROOT/'outputs/femto_fast_map_review_20261029_v2/index.html').read_text();script=old[old.index('<script>'):]
    begin=script.index('const clouds=')+len('const clouds=');end=script.index(';const select=',begin)
    script=script[:begin]+json.dumps(clouds,separators=(',',':'))+script[end:]
    if a.aligned_comparison:
        names=json.dumps({c['case']:LABELS[c['case']] for c in cases},ensure_ascii=False)
        script=script.replace('</script>',';const caseNames='+names+';for(const o of document.querySelectorAll(\"#case option\"))o.textContent=caseNames[o.value]||o.value;</script>')
    (out/'index.html').write_text(document+script)
    print(json.dumps({'report':str(out),'cases':len(cases),'strict':summary['strict'],'practical':summary['practical']}))


if __name__=='__main__':main()
