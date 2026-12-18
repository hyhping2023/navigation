"""Compose review artifacts from new native RTX frames, never synthesize scene content."""
import argparse
import base64
import io
import json
import math
from pathlib import Path

import cv2
import numpy as np
from matplotlib import colormaps
from PIL import Image, ImageDraw, ImageFont

FONT='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'


def font(size): return ImageFont.truetype(FONT,size)


def data_url(path, jpeg=False):
    im=Image.open(path).convert('RGB'); b=io.BytesIO()
    im.save(b,format='JPEG' if jpeg else 'PNG',quality=91)
    return 'data:image/'+('jpeg' if jpeg else 'png')+';base64,'+base64.b64encode(b.getvalue()).decode()


def arrow(draw,a,b,color='#f4a340',width=4):
    draw.line([a,b],fill=color,width=width)
    angle=math.atan2(b[1]-a[1],b[0]-a[0])
    points=[b]+[(b[0]-15*math.cos(angle+d),b[1]-15*math.sin(angle+d)) for d in [-.45,.45]]
    draw.polygon(points,fill=color)


def project(point,eye,target,size,orthographic=False):
    eye=np.array(eye,float); f=np.array(target,float)-eye; f/=np.linalg.norm(f)
    r=np.cross(f,[0,0,1]);r/=np.linalg.norm(r);up=np.cross(r,f)
    q=np.array(point)-eye
    width=1.55 if orthographic else q.dot(f)*36/35
    height=width*3/4
    return ((.5+q.dot(r)/width)*size[0],(.5-q.dot(up)/height)*size[1])


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);a=parser.parse_args();out=a.output.resolve()
    receipt=json.loads((out/'completion_receipt.json').read_text());assert receipt['status']=='complete'
    cfg=json.loads((out/'manifest.json').read_text()); records=json.loads((out/'render_records.json').read_text())
    assert len(records)==18
    yy,xx=np.mgrid[:512,:512];f=256/math.tan(math.radians(60));x=(xx+.5-256)/f;y=(yy+.5-256)/f
    angle=math.radians(6);yr=np.cos(angle)*y+np.sin(angle);zr=-np.sin(angle)*y+np.cos(angle)
    overlap=(np.abs(x/zr)<=math.tan(math.radians(40))) & (np.abs(yr/zr)<=math.tan(math.radians(25.5)))
    contours,_=cv2.findContours(overlap.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    embedded={}
    for rec in records:
        z=np.asarray(Image.open(out/rec['depth_mm']),dtype=float)/1000; valid=z>0
        colors=(colormaps['turbo'](np.clip(1-(z-.25)/2.63,0,1))[...,:3]*255).astype(np.uint8)
        colors[~valid]=[8,14,22]
        cv2.drawContours(colors,contours,-1,(255,175,64),2)
        depth_path=out/'frames'/(rec['id']+'_depth_view.png');Image.fromarray(colors).save(depth_path)
        embedded[rec['id']]={'rgb':data_url(out/rec['rgb'],True),'depth':data_url(depth_path),'valid':round(rec['valid_depth_fraction']*100,1)}
    # Native model views: front, side and close-up. Labels are measured design coordinates.
    board=Image.new('RGB',(1800,940),'#101c2c');d=ImageDraw.Draw(board)
    d.text((42,28),'L1 Air × Femto Bolt｜单台固定 RGB-D 安装',font=font(43),fill='#f2f6fb')
    d.text((44,91),'胸部前方中线 · 双臂保留 · 导航时锁定升降高度 · 不安装雷达',font=font(25),fill='#bdcce0')
    views=[('front.png','正面：左右居中',(2,0,.64),(0,0,.55),True),('side.png','侧面：固定下俯',(0,-2,.64),(0,0,.55),True),('mountdetail.png','近看：橙色为支架示意',(.65,-.6,1.20),(.075,0,.96),False)]
    for i,(file,label,eye,target,ortho) in enumerate(views):
        px=42+i*580;py=185;im=Image.open(out/file).convert('RGB').resize((556,417),Image.Resampling.LANCZOS)
        board.paste(im,(px,py));d.text((px,143),label,font=font(25),fill='#eef5ff')
        uv=project([.13,0,.98],eye,target,(556,417),ortho)
        p=(px+uv[0],py+uv[1]);d.ellipse((p[0]-9,p[1]-9,p[0]+9,p[1]+9),outline='#ffb24c',width=3)
        arrow(d,(px+455,py+70),p)
    specs=[('位置','X=+0.130 m，Y=0，Z=0.980 m'),('角度','深度光轴下俯20°；RGB光轴约下俯14°'),('双流','RGB 1280×720；深度 WFOV 512×512，目标30 fps'),('用途','RGB：语义与视觉定位；深度：尺度、障碍与近场几何')]
    for i,(label,value) in enumerate(specs):
        y0=631+i*55;d.text((48,y0),label,font=font(26),fill='#ffb24c');d.text((145,y0),value,font=font(26),fill='#e5edf8')
    d.text((48,879),'坐标以底盘为基准。原生 RTX 几何预览；相机壳体、镜头与支架为尺寸代理，非实机标定／可直接打印的孔位图。',font=font(21),fill='#9fafc4')
    board.save(out/'installation_overview.png')
    # Representative chosen-angle views, preserving original aspect ratios.
    poster=Image.new('RGB',(1440,90+6*430+72),'#101c2c');d=ImageDraw.Draw(poster)
    d.text((32,22),'同一台 Femto Bolt｜RGB 与深度模拟视角',font=font(34),fill='#f1f5fc')
    for row,pose in enumerate(cfg['poses']):
        y0=90+row*430;key=pose['id']+'_d20'
        d.text((32,y0),pose['label']+'｜深度20° / RGB14°',font=font(24),fill='#d5e3f5')
        rgb=Image.open(out/'frames'/(key+'_rgb.png')).resize((960,540),Image.Resampling.LANCZOS)
        rgb=rgb.resize((640,360),Image.Resampling.LANCZOS)
        dep=Image.open(out/'frames'/(key+'_depth_view.png')).resize((360,360),Image.Resampling.NEAREST)
        poster.paste(rgb,(32,y0+44));poster.paste(dep,(700,y0+44))
        d.text((1092,y0+86),'RGB',font=font(27),fill='#ecf4ff')
        d.text((1092,y0+135),'识别 / 定位',font=font(23),fill='#b8c9df')
        d.text((1092,y0+211),'深度',font=font(27),fill='#ecf4ff')
        d.text((1092,y0+257),'红近 / 蓝远',font=font(23),fill='#b8c9df')
        d.text((1092,y0+300),'橙线：RGB范围',font=font(21),fill='#ffb24c')
    d.text((32,poster.height-58),'静态视野预览；黑色为无有效深度。近距冰箱上部会被裁切。未执行识别模型、导航或实机采集。',font=font(22),fill='#b4c4da')
    poster.save(out/'simulated_views.png')
    # Show the fixed-angle tradeoff directly at the two most useful workstation poses.
    compare=Image.new('RGB',(1950,970),'#101c2c');d=ImageDraw.Draw(compare)
    d.text((28,20),'固定俯角对照｜相同安装位置与观察位',font=font(35),fill='#f4f7fc')
    for col,pitch in enumerate([15,20,25]):
        x0=25+col*645;d.text((x0,85),f'深度 {pitch}° / RGB {pitch-6}°'+('  ← 选定' if pitch==20 else ''),font=font(26),fill='#ffb24c' if pitch==20 else '#d5e3f5')
        for row,key in enumerate(['fridge_approach','board']):
            im=Image.open(out/'frames'/f'{key}_d{pitch}_rgb.png').resize((620,349),Image.Resampling.LANCZOS);compare.paste(im,(x0,132+row*390))
    d.text((28,919),'上：冰箱识别位；下：案板近距。15°留更多上方RGB，25°更偏向地面；20°作为当前安装折中。',font=font(23),fill='#bccce1')
    compare.save(out/'angle_comparison.png')
    positions=''.join(f'<option value="{p["id"]}">{p["label"]}</option>' for p in cfg['poses'])
    html='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>L1 Air 固定 Femto Bolt 安装与视角</title>
<style>*{box-sizing:border-box}body{margin:0;background:#101b2a;color:#e6eef8;font:16px/1.65 system-ui,sans-serif}main{max-width:1360px;margin:auto;padding:30px}h1{font-size:32px;margin:0 0 8px}p{color:#bfcee1}img{max-width:100%;display:block;border-radius:10px}section{background:#18283b;border:1px solid #30465e;border-radius:16px;padding:22px;margin:22px 0}.controls{display:flex;gap:12px;align-items:center;flex-wrap:wrap}select,button{font:inherit;border-radius:8px;padding:9px 14px;background:#23394f;color:#e8f1fb;border:1px solid #4c6480}button.active{background:#f2a441;color:#162337;border-color:#f2a441}.grid{display:grid;grid-template-columns:1.65fr 1fr;gap:20px;align-items:start}.frame{background:#0a1018;padding:12px;border-radius:12px}.frame p{margin:0 0 9px}.tag{color:#ffb34d}.note{border-left:3px solid #f2a441;padding-left:16px}a{color:#8cd7ff}.small{font-size:14px}table{border-collapse:collapse;width:100%}td,th{padding:9px 12px;text-align:left;border-bottom:1px solid #34495e}@media(max-width:760px){main{padding:15px}h1{font-size:26px}.grid{grid-template-columns:1fr}section{padding:14px}}</style>
<main><h1>L1 Air：固定 Femto Bolt 安装方案</h1><p>机器人当前无相机（用户确认）。先安装一台 Femto Bolt，RGB 与深度同时使用，不使用雷达。</p>
<img src="__MOUNT__" alt="机器人正面、侧面及相机安装近照">
<section><div class="controls"><strong>模拟观察位置</strong><select id="pose">__OPTIONS__</select><span>深度俯角</span><button data-angle="15">15°</button><button data-angle="20" class="active">20° · 选定</button><button data-angle="25">25°</button></div><p id="description"></p><div class="grid"><div class="frame"><p>RGB｜1280×720，标称80°×51°</p><img id="rgb" alt="相机RGB模拟视角"></div><div class="frame"><p>WFOV深度｜512×512，120°圆形覆盖代理</p><img id="depth" alt="深度模拟视角"><p class="small">红近、蓝远；黑色为无有效深度。<span class="tag">橙线：RGB名义重叠边界</span>。</p></div></div><p id="poseNote" class="note"></p></section>
<section><h2>选定的安装参数</h2><table><tr><th>安装点</th><td>胸部前方中线、双臂之间；图中橙色件是固定支架示意</td></tr><tr><th>名义坐标</th><td>底盘坐标：X前 +0.130 m，Y左 0，Z上 0.980 m</td></tr><tr><th>固定角度</th><td>深度光轴下俯20°；RGB光轴约下俯14°；偏航、滚转为0</td></tr><tr><th>数据用途</th><td>RGB用于功能点识别和有深度支持的视觉定位；原生深度用于尺度、障碍及近场几何</td></tr><tr><th>升降与机械臂</th><td>当前导航姿态固定；升降改变时需要真实状态更新外参</td></tr><tr><th>支架制造</th><td>以真实安装面、孔位和SDK标定换算打印件角度；本图不替代装配图</td></tr></table></section>
<section><h2>为什么选20°</h2><p>15°保留更多上方RGB，但近地深度缺口更大；25°更偏向地面，上方RGB裁切更明显。20°在当前模型中可看到案板与洗手槽，并保留较多前方近地视野。它是这三组几何预览的安装折中，没有证明全起点可导航。</p><img src="__COMPARE__" alt="15、20、25度的固定相机视角对照"><p class="note">冰箱应在接近前获得识别观测。靠近停靠时，固定相机的RGB会裁掉冰箱上部；保留这一限制，不把较远观察位的画面当成近距画面。</p></section>
<section><h2>车体自身遮挡</h2><div class="grid"><img src="__SELF__" alt="仅机器人与平地条件下的深度车体遮挡"><p>紫色为机器人与平地隔离画面中高于地面3 cm的返回点；属于车体遮挡的几何检查。不能将车体后方或遮挡区域清为空闲，也不能用中心地面交点证明全宽可通行。</p></div></section>
<section><h2>本次模拟的边界</h2><p>18组新的静态RGB／深度画面，由Isaac Sim原生RTX渲染，包含六个观察位置和三个俯角。没有运行导航、识别模型或真实设备采集。</p><p>深度采用120°针孔与圆形有效区的名义代理，RGB采用80°×51°理想投影；尚未模拟Femto真实畸变、失测、噪声、曝光、双流光心平移及材质相关误差。无实际标定时不把这些帧称为Femto实测数据。相机壳体、镜头与支架为几何示意。</p><p>原生深度独立建图，RGB只在真实重叠范围内关联深度；不把建图视野裁到RGB大小。当前rgbd-v1仍未接入Femto原生双流，本次没有修改其发布配置或导航成绩。</p><p><a href="https://doc.orbbec.com/documentation/Orbbec%20Femto%20Bolt%20Documentation/Femto%20Bolt%20Hardware%20Specifications">Orbbec硬件规格</a> · <a href="https://doc.orbbec.com/documentation/Orbbec%20Femto%20Bolt%20Documentation/Coordinate%20Systems%20%28iToF%20Camera%29">深度与RGB光轴说明</a></p></section></main>
<script>const frames=__FRAMES__;const labels=__LABELS__;let angle=20;const pose=document.querySelector('#pose');function update(){const k=pose.value+'_d'+angle;document.querySelector('#rgb').src=frames[k].rgb;document.querySelector('#depth').src=frames[k].depth;document.querySelector('#description').textContent=labels[pose.value]+' · 深度下俯'+angle+'° / RGB名义下俯'+(angle-6)+'°';document.querySelector('#poseNote').textContent=pose.value==='fridge'?'这是近距停靠位：RGB裁掉冰箱上部。识别应在较远位置完成，近距仍要确认目标关联和真实几何。':pose.value==='fridge_approach'?'这是停靠前的静态识别观察位，距冰箱前表面约1.92 m；不代表已认证可达路线。':'画面包含真实场景遮挡；未使用识别结果或导航成功率为该安装背书。';document.querySelectorAll('button').forEach(b=>b.classList.toggle('active',Number(b.dataset.angle)===angle));}pose.addEventListener('change',update);document.querySelectorAll('button').forEach(b=>b.addEventListener('click',()=>{angle=Number(b.dataset.angle);update()}));pose.value='board';update();</script></html>'''
    html=html.replace('__MOUNT__',data_url(out/'installation_overview.png')).replace('__COMPARE__',data_url(out/'angle_comparison.png')).replace('__SELF__',data_url(out/'self_occlusion_d20_preview.png'))
    html=html.replace('__OPTIONS__',positions).replace('__FRAMES__',json.dumps(embedded)).replace('__LABELS__',json.dumps({p['id']:p['label'] for p in cfg['poses']},ensure_ascii=False))
    (out/'index.html').write_text(html)
    print(json.dumps({'html':str(out/'index.html'),'frames':len(records),'html_bytes':len(html.encode())},ensure_ascii=False))


if __name__=='__main__':main()
