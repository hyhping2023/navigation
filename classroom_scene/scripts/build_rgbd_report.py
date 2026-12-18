"""Make RGB/depth/trajectory review videos and an offline interactive case catalogue."""
import argparse, base64, concurrent.futures, functools, hashlib, html, json, math, shutil, subprocess
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg
ROOT=Path(__file__).resolve().parents[1]
FONT='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
@functools.lru_cache(maxsize=16)
def font(size):return ImageFont.truetype(FONT,size)
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def xy(p):return (int(p[0]*80),int((6-p[1])*80))
def map_background(m):
    im=Image.new('RGB',(640,480),'#eef1ec');d=ImageDraw.Draw(im)
    for r in m['geometry']['rectangles']:
        x0,y0,x1,y1=r['xyxy'];a,b=xy((max(0,x0),min(6,y1))),xy((min(8,x1),max(0,y0)))
        if a[0]<=b[0] and a[1]<=b[1]:
            color='#c38a56' if '/Students/' in r['path'] else '#7f9294' if '/Workstations/' in r['path'] else '#57636d'
            d.rectangle((*a,*b),fill=color)
    for key,s in m['stations'].items():
        p=xy(s['goal_xy']);d.ellipse((p[0]-6,p[1]-6,p[0]+6,p[1]+6),fill='#ffbd45',outline='black');d.text((p[0]-60,p[1]+8),s['label'],font=font(18),fill='#132833')
    d.text((345,18),'黑板 / 北',font=font(18),fill='#153241');d.text((35,450),'入口',font=font(18),fill='#153241');d.text((15,220),'窗',font=font(18),fill='#153241')
    d.text((555,90),'1.45 m',font=font(17),fill='#153241')
    return im

def color_depth(mm):
    z=mm.astype(np.float32)/1000.;t=np.clip(z/8,0,1)
    stops=np.array([[.11,.09,.38],[.12,.4,.74],[.1,.75,.64],[.78,.87,.24],[.98,.49,.14],[.65,.05,.1]])
    k=np.minimum((t*5).astype(int),4);u=(t*5-k)[...,None]
    col=((1-u)*stops[k]+u*stops[k+1])*255;col[mm==0]=0
    return Image.fromarray(col.astype(np.uint8))

def make_video(ep,m,base):
    c=json.loads((ep/'task.json').read_text());r=json.loads((ep/'result.json').read_text());obs=[json.loads(x) for x in (ep/'observations.jsonl').read_text().splitlines()]
    states=np.load(ep/'states.npy');path=[xy(p) for p in c['oracle_path_xy']];actual=[xy(o['position']) for o in obs]
    target=ep/'review.mp4';ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
    if target.exists() and (ep/'review_validation.json').exists():
        r.update(video=str(target),poster=str(ep/'poster.jpg'),episode=str(ep),start_xy=c['start_xy'],start_yaw=c['start_yaw'],source_station=c['source_station'])
        return r
    command=[ffmpeg,'-y','-loglevel','error','-f','rawvideo','-vcodec','rawvideo','-pix_fmt','rgb24','-s','1920x600','-r','10','-i','-','-an','-c:v','libx264','-threads','2','-preset','fast','-crf','24','-pix_fmt','yuv420p','-movflags','+faststart',str(target)]
    pipe=subprocess.Popen(command,stdin=subprocess.PIPE,stderr=subprocess.PIPE)
    rgb_hashes=set();depth_hashes=set()
    for i,o in enumerate(obs):
        canvas=Image.new('RGB',(1920,600),'#10212e');d=ImageDraw.Draw(canvas)
        label=f"{c['id']}  |  {m['stations'][c['target']]['label']}  |  t = {o['time_s']:.1f} s"
        d.text((20,10),label,font=font(25),fill='white');d.text((20,47),'机器人 RGB',font=font(18),fill='#8edce4');d.text((660,47),'光轴深度 0.2–8 m（黑色为无效值）',font=font(18),fill='#8edce4');d.text((1300,47),'实际轨迹 / 参考路线（俯视示意）',font=font(18),fill='#8edce4')
        rgb=Image.open(ep/o['rgb']).convert('RGB');mm=np.asarray(Image.open(ep/o['depth_mm']),dtype=np.uint16)
        assert rgb.size==(640,480) and mm.shape==(480,640)
        assert ((mm==0)|((mm>=200)&(mm<=8000))).all()
        rgb_hashes.add(hashlib.sha256(rgb.tobytes()).hexdigest());depth_hashes.add(hashlib.sha256(mm.tobytes()).hexdigest())
        canvas.paste(rgb,(0,80));canvas.paste(color_depth(mm),(640,80))
        plan=base.copy();pd=ImageDraw.Draw(plan);pd.line(path,fill='#0793c2',width=3)
        if i>0:pd.line(actual[:i+1],fill='#e13d38',width=4)
        p=np.asarray(o['position'][:2]);yaw=o['yaw_rad'];co,si=math.cos(yaw),math.sin(yaw)
        points=[xy(p+np.array([a*co-b*si,a*si+b*co])) for a,b in [(.2775,.2375),(.2775,-.2375),(-.2985,-.2375),(-.2985,.2375)]]
        pd.polygon(points,fill='#ee6b4c',outline='#89281f');pd.line([xy(p),xy(p+.5*np.array([co,si]))],fill='#651e14',width=3)
        start=xy(c['start_xy']);pd.ellipse((start[0]-5,start[1]-5,start[0]+5,start[1]+5),fill='#28a962')
        canvas.paste(plan,(1280,80));d.text((20,568),f"已知地图参考控制器 · 深度有效 {o['valid_depth_fraction']:.1%} · v={o['applied_vw'][0]:.2f} m/s  w={o['applied_vw'][1]:.2f} rad/s",font=font(19),fill='#d3e1e8')
        pipe.stdin.write(canvas.tobytes())
        if i==0:canvas.resize((1280,400)).save(ep/'poster.jpg',quality=88)
    pipe.stdin.close();error=pipe.stderr.read().decode();code=pipe.wait()
    if code:raise RuntimeError(error)
    # Check each exported pair, including native uint16 depth and monotonic timestamps.
    assert len(list((ep/'rgb').glob('*.png')))==len(obs)==len(list((ep/'depth_mm').glob('*.png')))==r['frames']
    assert all(b['physics_step']-a['physics_step']==12 and abs(b['time_s']-a['time_s']-.1)<1e-6 for a,b in zip(obs,obs[1:]))
    assert np.isfinite(states).all() and states.shape[1]==21
    assert len(rgb_hashes)>3 and len(depth_hashes)>3
    finalmap=base.copy();dr=ImageDraw.Draw(finalmap);dr.line(path,fill='#0793c2',width=3);dr.line(actual,fill='#e13d38',width=4);finalmap.save(ep/'trajectory.png')
    r.update(video=str(target),poster=str(ep/'poster.jpg'),episode=str(ep),start_xy=c['start_xy'],start_yaw=c['start_yaw'],source_station=c['source_station'])
    write(ep/'review_validation.json',{'status':'passed','frames':len(obs),'rgb_size':[640,480],'depth_dtype':'uint16','depth_unit':'millimetres','timestamp_spacing_s':.1,'unique_rgb_frames':len(rgb_hashes),'unique_depth_frames':len(depth_hashes),'finite_native_states':True,'state_columns':21})
    return r

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=4);a=p.parse_args();out=a.output.resolve()
    shards=sorted(p for p in out.iterdir() if p.is_dir() and (p/'launch.json').exists())
    m=json.loads((shards[0]/'manifest.json').read_text());base=map_background(m);base.save(out/'layout.png')
    episodes=sorted(p for shard in shards for p in (shard/'episodes').glob('*') if (p/'result.json').exists())
    assert len(episodes)==18, f'Expected 18 recorded results, found {len(episodes)}'
    ids=[json.loads((p/'task.json').read_text())['id'] for p in episodes];assert len(set(ids))==18 and set(ids)=={c['id'] for c in m['cases']}
    assert all((s/'completion_receipt.json').exists() for s in shards)
    results=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
        futures={pool.submit(make_video,ep,m,base):ep for ep in episodes}
        for future in concurrent.futures.as_completed(futures):
            r=future.result();results.append(r);print(r['id'],r['frames'],r['outcome'],flush=True)
    results.sort(key=lambda r:({'door':0,'desks':1,'workarea':2}[r['group']],r['id']))
    for r in results:
        for k in ['video','poster','episode']:r[k]=str(Path(r[k]).relative_to(out))
    summary={'status':'complete','case_count':len(results),'reference_goal_reached':sum(r['outcome']=='reference_goal_reached' for r in results),'collision_cases':sum(bool(r['contacts'] or r['overlaps']) for r in results),'total_rgb_depth_pairs':sum(r['frames'] for r in results),'total_simulation_seconds':sum(r['duration_s'] for r in results),'gpu_shards':len(shards),'scope':m['scope'],'groups':{g:sum(r['group']==g for r in results) for g in ['door','desks','workarea']},'minimum_valid_depth_fraction':min(r['minimum_valid_depth_fraction'] for r in results),'results':results}
    write(out/'summary.json',summary);write(out/'manifest.json',m)
    shutil.copy2(shards[0]/'classroom_v2.png',out/'classroom_v2.png');shutil.copy2(shards[0]/'overview_v2.png',out/'overview_v2.png')
    data=json.dumps({'summary':summary,'stations':m['stations']},ensure_ascii=False).replace('</','<\\/')
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>教室 RGB-D 导航案例</title><style>
body{margin:0;background:#0d1824;color:#e6eef3;font:16px/1.65 system-ui,sans-serif}main{max-width:1500px;margin:auto;padding:24px}h1{font-size:28px;margin:0 0 10px}h2{font-size:21px;margin:24px 0 10px}p{color:#b4c8d5}.stats,.filters{display:flex;gap:12px;flex-wrap:wrap}.stats span,button{background:#1c3545;border:1px solid #3c6273;border-radius:8px;padding:8px 14px;color:#d9eff3}button{cursor:pointer}button.active{background:#176575}.hero{display:grid;grid-template-columns:1fr 1fr;gap:16px}.hero img{width:100%;border-radius:8px}video{width:100%;background:#000;border-radius:8px}.cases{display:grid;grid-template-columns:repeat(auto-fill,minmax(270px,1fr));gap:12px}.case{background:#162c3a;border:1px solid #29495c;border-radius:8px;padding:12px;cursor:pointer}.case:hover{border-color:#51c7cb}.case img{width:100%}.case small{color:#adc3ce}a{color:#74d9e0}.note{padding:14px;border-left:4px solid #deb44f;background:#29302c}#details{white-space:pre-line}table{border-collapse:collapse;width:100%;font-size:14px}td,th{text-align:left;border-bottom:1px solid #324652;padding:7px}@media(max-width:700px){.hero{grid-template-columns:1fr}main{padding:12px}}
</style><main><h1>教室 RGB-D 导航案例 · 首批 18 例</h1><p>8×6 米实训教室；6 套课桌椅、两张 L 型操作台和独立洗手台。空白东墙侧通道约 1.45 米，原为 0.95 米。机器人以原生轮关节驱动实际行驶，轨迹来自 PhysX。</p><div class="stats" id="stats"></div>
<p class="note">本页是使用完整场景地图与机器人真实位姿的参考路线录制，用于检查任务和场景可行性。RGB-D 已同步录下；这些成绩不能作为深度导航策略的成功率。理想针孔 RGB-D 无真实双目噪声，质量与旧厨房录制协议不同。渲染期间物理暂停。</p>
<div class="hero"><figure><img src="classroom_v2.png"><figcaption>调整后的教室与机器人</figcaption></figure><figure><img src="overview_v2.png"><figcaption>实际场景俯视；六套课桌椅保留</figcaption></figure></div>
<h2 id="title">案例回放</h2><video id="player" controls preload="metadata"></video><p id="details"></p><p><a id="raw" href="#">查看本例任务 JSON</a> · <a id="result" href="#">查看本例结果 JSON</a> · <a href="manifest.json">全部冻结任务与协议</a> · <a href="summary.json">汇总原始结果</a> · <a href="recording_validation.json">原生物理检查</a> · <a href="depth_metric_probe.json">深度尺度核对</a></p>
<h2>三类出发点</h2><p>门口组：入口内侧小幅变化，朝向教室内部（约 ±4.6°）；课桌组：东侧、列间和操作区旁通道随机位置、全圆随机朝向；操作区组：从三个功能点附近随机刷新，覆盖六种有向功能点切换。仅在保留安全净空且目标连通的位置采样，不在课桌或桌面上刷新。</p><div class="filters" id="filters"></div><div class="cases" id="cases"></div>
<h2>录制与边界</h2><p>物理 120 Hz、控制 30 Hz、RGB-D 10 Hz，640×480；深度为沿相机光轴的距离，以 16 位毫米 PNG 保存，有效范围 0.2–8 米，0 为无效值。每例包含 task.json、initialization.json、states.npy、commands.jsonl、observations.jsonl、RGB、深度、轨迹与回放。states 含时间、位置、四元数、速度、轮状态和控制指令。到达判定为距操作位 ≤7.5 厘米、朝向误差 ≤8°并停稳，制动后再次检查。</p><p>碰撞检查同时使用原生接触报告和底盘／上身几何重叠；每条路线另做 4 厘米间距的原生几何认证，起点检查 25 个朝向。物理参数尚未实机标定，手臂固定。冰箱保留可开关结构，本批只做导航，冰箱门保持关闭。课桌之间过窄的横向间隙不作为起点。本批各例仅执行一次。早期录制因 CAD 手臂自动启用嵌套物理而作废，后续修订又因 SDK 自动恢复关节而在首帧检查时失败；先前三版原始数据与异常保留。本批将完整手臂外观烘焙为固定姿态网格，原 SDK 子树停用，底盘原生物理独立保留。</p><p>独立场景：<code>classroom_scene/scenes/classroom_v5_rgbd.usda</code>。雷达版默认配置与历史证据未参与本批。<a href="../rgbd_testcases_20261029_v1/recording_audit.json">首版作废记录</a> · <a href="../rgbd_testcases_20261029_v2/recording_audit.json">SDK 修订失败记录</a> · <a href="../rgbd_testcases_20261029_v3/recording_audit.json">单位检查失败记录</a>。</p></main><script>const DATA=__DATA__;
const S=DATA.summary;const groupNames={door:'门口朝内',desks:'课桌随机',workarea:'操作区切换'};const results=S.results;
document.getElementById('stats').innerHTML=[`${S.case_count} 例已录制`,`${S.reference_goal_reached}/${S.case_count} 参考路线到达`,`${S.collision_cases} 例报告碰撞`,`${S.total_rgb_depth_pairs.toLocaleString()} 对 RGB-D`,`${S.gpu_shards} GPU 并行`].map(s=>`<span>${s}</span>`).join('');
function select(r){const v=document.getElementById('player');v.src=r.video;v.poster=r.poster;document.getElementById('title').textContent=r.id+' · '+groupNames[r.group]+' → '+DATA.stations[r.target].label;document.getElementById('details').textContent=`起点 (${r.start_xy.map(x=>x.toFixed(2)).join(', ')}) m；朝向 ${(r.start_yaw*180/Math.PI).toFixed(1)}°。${r.source_station?'出发功能点：'+DATA.stations[r.source_station].label+'。':''}\n结果：${r.outcome}；${r.duration_s.toFixed(1)} s；实际行程 ${r.actual_length_m.toFixed(2)} m；制动后位置误差 ${(r.position_error_m*100).toFixed(1)} cm，朝向误差 ${r.yaw_error_deg.toFixed(1)}°。`;document.getElementById('raw').href=r.episode+'/task.json';document.getElementById('result').href=r.episode+'/result.json';}
function filter(g){document.getElementById('cases').innerHTML='';results.filter(r=>!g||r.group===g).forEach(r=>{const card=document.createElement('div');card.className='case';card.innerHTML=`<img loading="lazy" src="${r.poster}"><b>${r.id} → ${DATA.stations[r.target].label}</b><br><small>${groupNames[r.group]} · ${r.duration_s.toFixed(1)} s · ${r.frames} 帧<br>位置误差 ${(r.position_error_m*100).toFixed(1)} cm · ${r.outcome}</small>`;card.onclick=()=>{select(r);document.getElementById('title').scrollIntoView({behavior:'smooth'});};document.getElementById('cases').append(card);});Array.from(document.querySelectorAll('#filters button')).forEach(b=>b.classList.toggle('active',b.dataset.group===g));}
[['','全部 18 例'],...Object.entries(groupNames)].forEach(([g,label])=>{const b=document.createElement('button');b.textContent=label;b.dataset.group=g;b.onclick=()=>filter(g);document.getElementById('filters').append(b);});filter('');select(results[0]);document.body.dataset.ready='true';
if(new URLSearchParams(location.search).get('validate')==='1'){
 const counts={};for(const g of ['door','desks','workarea']){document.querySelector(`#filters button[data-group="${g}"]`).click();counts[g]=document.querySelectorAll('.case').length;}
 document.querySelector('#filters button[data-group=""]').click();document.querySelectorAll('.case')[17].click();const lastSelected=document.getElementById('title').textContent;select(results[0]);window.scrollTo(0,0);
 Promise.all(results.map(r=>new Promise(resolve=>{const v=document.createElement('video');v.preload='metadata';const timer=setTimeout(()=>resolve({id:r.id,status:'timeout'}),10000);v.onloadedmetadata=()=>{clearTimeout(timer);resolve({id:r.id,status:'loaded',width:v.videoWidth,height:v.videoHeight,duration:v.duration,expectedDuration:r.frames/10});};v.onerror=()=>{clearTimeout(timer);resolve({id:r.id,status:'error',code:v.error?.code});};v.src=r.video;v.load();}))).then(videos=>{const qa={caseCards:document.querySelectorAll('.case').length,filters:counts,lastSelected,videos};document.body.dataset.videoValidation=JSON.stringify(qa);document.title='QA complete · classroom RGB-D';});
}
</script></html>'''.replace('__DATA__',data)
    (out/'index.html').write_text(page)
    write(out/'completion_receipt.json',{k:v for k,v in summary.items() if k!='results'})
    inventory=[]
    for path in sorted(out.rglob('*')):
        if path.is_file() and path.name not in ['isaac.log','final_artifact_inventory.json']:
            inventory.append({'path':str(path.relative_to(out)),'bytes':path.stat().st_size,'sha256':hashlib.file_digest(path.open('rb'),'sha256').hexdigest()})
    write(out/'final_artifact_inventory.json',inventory)
    print(json.dumps({k:v for k,v in summary.items() if k!='results'},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
