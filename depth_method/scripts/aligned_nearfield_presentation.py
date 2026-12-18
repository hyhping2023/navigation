"""Present nearfield heading experiments without mixing the old goal scores."""
import base64
import html
import json
import math
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont


def aligned_document(root,out,cases,cards,summary,labels):
    aligned=[c for c in cases if c['profile']=='close_aligned_v2']
    controls=[c for c in cases if c['profile']=='close_v1']
    for case in aligned:case['cohort']='aligned_new_heading_protocol'
    for case in controls:case['cohort']='paired_old_heading_protocol'
    summary.update(scope='nearfield_12cm_heading_refinement_development',
        aligned_cases=len(aligned),aligned_strict=sum(c['strict'] for c in aligned),
        aligned_arrivals=sum(c['outcome']=='arrived_rgbd_confirmed' for c in aligned),
        control_cases=len(controls),full_original_start_route_claim=False,
        strict_heading_limit_deg=3.,online_heading_tolerance_rad=.012,
        primary_cases=len(aligned),strict=sum(c['strict'] for c in aligned),
        practical=sum(c['practical'] for c in aligned),
        control_strict=sum(c['strict'] for c in controls),
        control_practical=sum(c['practical'] for c in controls))
    rows=[];external=[]
    font=lambda n:ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',n)
    sheet=Image.new('RGB',(1600,1100),'#0c1928');draw=ImageDraw.Draw(sheet)
    draw.text((25,12),'12厘米近场停车｜实际末端姿态',font=font(31),fill='white')
    for i,c in enumerate(cases):
        gap=c['nearest_body_front_gap_m']*100;yaw=math.degrees(c['yaw_error_rad'])
        is_new=c['profile']=='close_aligned_v2'
        rows.append('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in [labels[c['case']],
            '收紧朝向' if is_new else '原控制器对照',f"{math.degrees(c['initial_yaw_rad']):+.1f}°",
            f'{gap:.1f} cm',f'{yaw:.2f}°',f"{c['lateral_error_m']*100:.1f} cm",
            '已确认' if c['outcome']=='arrived_rgbd_confirmed' else '未确认',
            str(c['strict']) if is_new else '单列旧协议'])+'</tr>')
        folder=root.parent/c['source'];image_path=folder/'terminal_external_eval_only.png'
        if image_path.exists():
            encoded=base64.b64encode(image_path.read_bytes()).decode()
            external.append(f'<article><h3>{html.escape(labels[c["case"]])}</h3><p>间距{gap:.1f} cm · 朝向误差{yaw:.2f}° · {html.escape(c["outcome"])}</p><img alt="停车后的原生仿真外部视角" src="data:image/png;base64,{encoded}"></article>')
            if is_new:
                j=aligned.index(c);x=15+(j%2)*795;y=65+(j//2)*510
                sheet.paste(Image.open(image_path).convert('RGB').resize((770,433)),(x,y))
                draw.text((x,y+437),f"{labels[c['case']]}｜{gap:.1f} cm｜偏角{yaw:.2f}°",font=font(22),fill='white')
                draw.text((x,y+470),'已确认到达' if c['outcome']=='arrived_rgbd_confirmed' else '停车／未确认到达',font=font(21),fill='#adccdf')
    sheet.save(out/'terminal_overview.png')
    style='body{margin:0;background:#0c1928;color:#e5eff9;font:16px/1.7 system-ui;overflow-wrap:anywhere}main{max-width:1280px;margin:auto;padding:22px}section,article{background:#182c40;padding:20px;margin:20px 0;border:1px solid #35516b;border-radius:12px;min-width:0}video,img{width:100%;height:auto;background:#0c1928}table{border-collapse:collapse;min-width:1000px}td,th{padding:8px;border-bottom:1px solid #3b526b;text-align:left}.scroll{overflow:auto}p{color:#bfcee0}canvas{width:100%;height:520px;display:block;touch-action:none}select,input{font-size:16px;margin:8px;max-width:100%}label{display:flex;flex-wrap:wrap;align-items:center;gap:6px}h1{line-height:1.3}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}@media(max-width:700px){.grid{grid-template-columns:1fr}}'
    headline=f'四组近场：确认到达{summary["aligned_arrivals"]}/{len(aligned)}，新严格通过{summary["aligned_strict"]}/{len(aligned)}'
    explanation='停车目标仍为车体前沿距实测桌边12 cm。距离满足后停止平移，单独按相机实测支承面法线调整偏航；策略容差从0.10 rad收紧至0.012 rad（约0.69°）。这只是相对估计法线的控制要求，独立评估还要检查真实桌边朝向，不能保证估计误差为零。'
    conditions='单台固定Femto名义RGB-D、双臂保留；0.50 m起点先验固定、不写自由地图，区域外仍须实测深度与完整车体及全部制动检查。无雷达、无GT定位／目标输入策略。四种近场起点是开发案例，另有一例同起点原控制器对照；不是原起点完整路线或独立留出集。外部展示相机只在导航和评分结束后创建，未增加导航传感器。同步推理暂停物理，非实机实时性验证。'
    criteria='新严格判定：策略停稳确认到达，独立仿真桌前沿间距7.5–18 cm、切向误差≤8 cm、朝向误差≤3°、无碰撞。原控制器对照保留原6.9°评分阈值，表中实际角度可直接比较，不修改原历史评分。距离按车体代理最前沿到桌前沿BBox平面计算，姿态按底盘前向与桌前沿法线计算。'
    document=f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>12厘米近场停车：姿态摆正</title><style>{style}</style><main><h1>12厘米停距：把末端姿态摆正</h1><section><h2>{headline}</h2><p>{explanation}</p><p>{criteria}</p><div class="scroll"><table><tr><th>案例</th><th>控制器</th><th>初始偏航</th><th>实际桌边间距</th><th>实际朝向误差</th><th>切向误差</th><th>策略到达</th><th>新严格</th></tr>{"".join(rows)}</table></div></section><section><h2>实际停车姿态</h2><p>以下为每次执行结束后独立渲染的外部视角，没有移动或重摆机器人。</p><div class="grid">{"".join(external)}</div></section><section><h2>实验条件</h2><p>{conditions}</p></section>{"".join(cards)}<section><h2>交互3D实测占据图</h2><p>拖动旋转，滚轮缩放；按高度过滤。没有点的位置可能自由，也可能未知。启动先验未填入地图。</p><select id="case"></select><label>显示高度上限<input id="height" type="range" min="0.1" max="1.15" value="1.15" step="0.05"><span id="heightValue">1.15 m</span></label><canvas id="cloud"></canvas></section></main>'
    return document,summary
