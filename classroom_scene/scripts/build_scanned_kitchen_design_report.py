"""Offline interactive floor plan and actual Isaac views of the kitchen-corner proposal."""
import argparse
import base64
import hashlib
import html
import json
from pathlib import Path
import shutil


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    out = a.output.resolve()
    layout = json.loads((out / 'layout.json').read_text())
    capture = json.loads((out / 'capture_result.json').read_text())
    assert capture['passed'] and len(capture['views']) == 6
    images = {v['id']: {mode: 'data:image/png;base64,' + base64.b64encode(
        (out / (v['id'] + ('_depth' if mode == 'depth' else '') + '.png')).read_bytes()).decode()
        for mode in ['rgb', 'depth']} for v in capture['views']}
    colors = dict(TableA='#a7bed0', TableB='#93aec1', MiniFridge='#d3e7f5', CuttingBoard='#c5904d',
                  Sink='#8dd1d7', SinkFrame='#769fa6')
    names = {v['id']: v['label'] for v in layout['objects']}
    sx = lambda x: 80 + x * 80
    sy = lambda y: 600 - y * 80
    width, height = layout['room']['size_xy_m']
    svg = f'<svg id="plan" viewBox="0 0 1040 690" role="img" aria-label="教室厨房角落平面图"><defs><pattern id="grid" width="40" height="40" patternUnits="userSpaceOnUse"><path d="M40 0H0V40" fill="none" stroke="#40536b" stroke-width=".4"/></pattern><marker id="arrow" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto"><path d="M0 0L6 3L0 6" fill="none" stroke="#71b9ee" stroke-width="1.5"/></marker></defs>'
    svg += f'<rect x="{sx(0):.3f}" y="{sy(height):.3f}" width="{width*80:.3f}" height="{height*80:.3f}" fill="#1c2938" stroke="#b9c7d6" stroke-width="4"/><rect x="{sx(0):.3f}" y="{sy(height):.3f}" width="{width*80:.3f}" height="{height*80:.3f}" fill="url(#grid)"/>'
    svg += f'<text x="{sx(width/2):.1f}" y="{sy(height)-24:.1f}" text-anchor="middle" fill="#dbe9f5" font-size="18">导出地面 {width:.2f} × {height:.2f} m</text>'
    board = layout['anchors']['blackboard']
    svg += f'<rect x="{sx(board["minimum_m"][0]):.2f}" y="{sy(.13):.2f}" width="{(board["maximum_m"][0]-board["minimum_m"][0])*80:.2f}" height="9" fill="#44856c"/><text x="{sx(4.9):.2f}" y="{sy(0)+33:.2f}" text-anchor="middle" fill="#91d0b5" font-size="17">原黑板保留（本体宽约 5.95 m）</text>'
    # Door material is batched across multiple leaves. Do not invent a measured opening width.
    svg += f'<path d="M{sx(width)+12:.2f} {sy(.5):.2f}V{sy(6.02):.2f}" stroke="#bd955c" stroke-width="8" stroke-dasharray="12 7"/><text x="{sx(width)+33:.2f}" y="{sy(3.5):.2f}" fill="#edc68d" font-size="17" transform="rotate(-90 {sx(width)+33:.2f} {sy(3.5):.2f})">原门所在一侧（门洞宽度未新增测量）</text>'
    for pillar in layout.get('structural_obstacles', []):
        lo, hi = pillar['minimum_m'], pillar['maximum_m']
        svg += f'<rect x="{sx(lo[0]):.2f}" y="{sy(hi[1]):.2f}" width="{(hi[0]-lo[0])*80:.2f}" height="{(hi[1]-lo[1])*80:.2f}" fill="#738096" stroke="#d0d9e5"/><text x="{sx(.215):.2f}" y="{sy((lo[1]+hi[1])/2):.2f}" text-anchor="middle" fill="#fff" font-size="12" transform="rotate(-90 {sx(.215):.2f} {sy((lo[1]+hi[1])/2):.2f})">原凸柱</text>'
    svg += '<g id="reservations">'
    aisle = layout['main_aisle']
    first, last = aisle['room_xy_centerline_m']
    svg += f'<rect x="{sx(last[0]):.2f}" y="{sy(last[1]+aisle["width_m"]/2):.2f}" width="{(first[0]-last[0])*80:.2f}" height="{aisle["width_m"]*80:.2f}" fill="#3775aa" fill-opacity=".13" stroke="#5ba7dd" stroke-dasharray="7 5"/><path d="M{sx(first[0]):.2f} {sy(first[1]):.2f}H{sx(last[0]):.2f}" fill="none" stroke="#71b9ee" stroke-width="2" marker-end="url(#arrow)"/><text x="{sx(6.2):.2f}" y="{sy(3.2)-17:.2f}" text-anchor="middle" fill="#9ac9ed" font-size="16">主通道设计预留 1.50 m</text>'
    turn = layout['reserve_turn_area']
    tx, ty = turn['center_xy_m']
    svg += f'<circle cx="{sx(tx):.2f}" cy="{sy(ty):.2f}" r="60" fill="#467db4" fill-opacity=".09" stroke="#8cbaec" stroke-width="2" stroke-dasharray="7 5"/><text x="{sx(tx):.2f}" y="{sy(ty)-7:.2f}" text-anchor="middle" fill="#bfd6f2" font-size="13">预留调整区</text><text x="{sx(tx):.2f}" y="{sy(ty)+13:.2f}" text-anchor="middle" fill="#bfd6f2" font-size="13">Ø1.50 m</text>'
    door = layout['fridge_door_reservation']
    x, y = door['hinge_xy_m']
    import math
    points = [(x, y)] + [(x + .5 * math.cos(math.radians(deg)), y + .5 * math.sin(math.radians(deg))) for deg in range(101)] + [(x, y)]
    svg += '<path d="' + ' '.join(('M' if i == 0 else 'L') + f'{sx(px):.2f},{sy(py):.2f}' for i, (px, py) in enumerate(points)) + 'Z" fill="#e2ab57" fill-opacity=".15" stroke="#e7b66c" stroke-dasharray="5 4"/><text x="236" y="482" fill="#e7b66c" font-size="13">冰箱开门预留</text></g>'
    # Draw support furniture before supported objects.
    order = ['TableA', 'TableB', 'SinkFrame', 'Sink', 'MiniFridge', 'CuttingBoard']
    by_id = {v['id']: v for v in layout['objects']}
    labels = dict(TableA='台 A', TableB='台 B', SinkFrame='', Sink='洗手架', MiniFridge='冰箱', CuttingBoard='案板')
    for oid in order:
        obj = by_id[oid]
        lo, hi = obj['minimum_m'], obj['maximum_m']
        cx, cy = sx(obj['center_m'][0]), sy(obj['center_m'][1])
        svg += f'<g class="object" data-object="{oid}" tabindex="0" role="button" aria-label="{html.escape(obj["label"])}"><title>{html.escape(obj["label"])}</title><rect x="{sx(lo[0]):.2f}" y="{sy(hi[1]):.2f}" width="{(hi[0]-lo[0])*80:.2f}" height="{(hi[1]-lo[1])*80:.2f}" rx="2" fill="{colors[oid]}" fill-opacity=".82" stroke="#e5edf5" stroke-width="1.1"/>'
        if oid == 'TableA':
            cx, cy = sx(lo[0] + .3), sy(obj['center_m'][1])
        if oid == 'TableB':
            cx, cy = sx(obj['center_m'][0]), sy(lo[1] + .25)
        if labels[oid]:
            svg += f'<text x="{cx:.2f}" y="{cy+5:.2f}" text-anchor="middle" fill="#101c2a" font-weight="600" font-size="13">{labels[oid]}</text>'
        svg += '</g>'
    gap_y = (by_id['TableB']['maximum_m'][1] + by_id['SinkFrame']['minimum_m'][1]) / 2
    svg += f'<path d="M{sx(1.2):.2f} {sy(gap_y):.2f}H{sx(1.55):.2f}" stroke="#e7b66c"/><text x="{sx(1.58):.2f}" y="{sy(gap_y)+4:.2f}" fill="#e7b66c" font-size="13">间隔 0.20 m</text>'
    svg += '<g id="approaches">'
    for point in layout['approach_points']:
        x, y = point['room_xy_m']
        angle = math.radians(point['heading_deg'])
        svg += f'<circle cx="{sx(x):.2f}" cy="{sy(y):.2f}" r="6" fill="#efae64"/><path d="M{sx(x):.2f} {sy(y):.2f}L{sx(x+.25*math.cos(angle)):.2f} {sy(y+.25*math.sin(angle)):.2f}" stroke="#efae64" stroke-width="2"/><title>{names[point["target"]]}接近示意</title>'
    svg += '</g><text x="80" y="666" fill="#9cb2ca" font-size="14">蓝色虚线为设计预留区；橙点为接近示意，均不代表导航已认证。</text></svg>'
    rows = ''
    for obj in layout['objects']:
        x, y, z = obj['size_m']
        cx, cy, _ = obj['center_m']
        rows += f'<tr data-object="{obj["id"]}"><td>{html.escape(obj["label"])}</td><td>{x:.3f} × {y:.3f}</td><td>{cx:.2f}, {cy:.2f}</td><td>{obj["minimum_m"][2]:.3f}～{obj["maximum_m"][2]:.3f}</td></tr>'
    options = ''.join(f'<option value="{v["id"]}">{html.escape(v["label"])}</option>' for v in capture['views'])
    document = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>真实教室：黑板远门角落厨房工作区</title>
<style>*{box-sizing:border-box}body{font:16px/1.7 system-ui,sans-serif;background:#111a25;color:#e6edf7;padding:24px;margin:0;overflow-wrap:anywhere}main{max-width:1240px;margin:auto}h1{font-size:27px}h2{font-size:21px;margin-top:30px}p{color:#becde0}a{color:#8ecaff}.card{background:#1a293b;border:1px solid #3d5471;padding:16px;border-radius:10px;margin:18px 0}.two{display:grid;grid-template-columns:minmax(0,1.5fr) minmax(0,1fr);gap:18px}svg{width:100%;height:auto;display:block;background:#142131}.object{cursor:pointer}.object:focus rect,.object.selected rect{stroke:#ffda91;stroke-width:3}select,button{font:inherit;background:#22374f;color:#e6f0ff;border:1px solid #607a98;padding:7px;max-width:100%}.controls{display:flex;gap:14px;align-items:center;flex-wrap:wrap;margin:14px 0}.controls label{max-width:100%}img{width:100%;display:block;background:#000}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}th,td{border-bottom:1px solid #3d5471;padding:10px;text-align:left}tr.selected{background:#354a64}.note{font-size:14px;color:#9fb3cb}#details{min-height:140px}figure{margin:0;min-width:0}figcaption{font-size:14px;margin-top:8px}@media(max-width:760px){body{padding:12px}.two{grid-template-columns:minmax(0,1fr)}h1{font-size:23px}}</style>
<main><h1>黑板远门角落 · L 形厨房工作区</h1>
<p>基于刚导入的真实教室模型，放在黑板靠远离门的一端。复用之前的两张不锈钢工作台、桌面小冰箱、案板及独立水槽钢架，原尺寸不缩放。灯光采用刚确认的 17 盏原灯 +6EV、ISO 200、f/5、1/50 秒，自动曝光关闭。</p>
<div class="card"><b>布局思路</b><p>短边放冰箱，长边放案板，洗手架接在长边末端；三个操作面朝向教室中央。家具占地约 1.80×3.60 米，工作台高约 0.85 米；整组向室内留出位置避开原凸柱，开放侧另留调整区和连接门侧的通道。冰箱位于短桌偏左位置，避免挡住黑板本体。</p></div>
<h2>实际 Isaac 渲染</h2><div class="controls"><label>视角 <select id="view">__OPTIONS__</select></label><label>显示 <select id="mode"><option value="rgb">真实灯光 RGB</option><option value="depth">同视角深度</option></select></label></div><figure><img id="render" alt="真实场景渲染"><figcaption id="render_caption"></figcaption></figure>
<h2>可交互平面图</h2><p>点击家具查看尺寸和位置；坐标以黑板旁、远离门的地面角为原点。该模型地面约 9.84×6.69 米，整体相对世界 XY 旋转约 5.74°；家具已按房间自身轴线对齐。门侧按原玻璃门组件所在侧示意，没有虚构门洞净宽。</p>
<div class="controls"><label><input type="checkbox" id="show_reservations" checked> 显示预留空间</label><label><input type="checkbox" id="show_approaches" checked> 显示接近示意</label></div>
<div class="two"><div>__SVG__</div><div class="card"><b id="object_title">工作台 A／冰箱台</b><div id="details"></div><p class="note">此处坐标属于场景设置与设计说明，不会输入冻结导航策略。</p></div></div>
<h2>复用尺寸</h2><div class="scroll"><table><thead><tr><th>原家具</th><th>实际占地 m</th><th>中心 XY m</th><th>高度范围 m</th></tr></thead><tbody>__ROWS__</tbody></table></div>
<h2>空间安排</h2><p>两张桌子端接为 L 形。案板台与洗手架之间保留 20 厘米间隔；冰箱门前画出原方案的 0～100°保守开门预留。开放侧预留直径 1.50 米调整区，门侧至工作区另画 1.50 米宽通道。原凸柱约向室内突出 0.43 米，整组已避让，包含踢脚线的原教室网格与六件家具包围体内部没有表面相交。台面低于黑板本体下沿；高于该下沿的冰箱等家具，横向与黑板仍有约 11 厘米间隔。</p>
<p class="note">预留区为设计尺寸，不是完整机器人扫掠或开门碰撞认证。当前冰箱为闭门静态摆放，开门机构原资产保留但本预览禁用动力学；工作台腿、下层板、水槽和冰箱原碰撞体保留。给排水接口位置尚未调查；真实教室的尺寸和照度也没有新增尺测或 lux 标定。新导航／SAM 执行均为 0。</p>
<h2>交付文件</h2><p><a href="scene_isaac_sim.usda" download>精简教室＋工作区 USD 入口</a> · <a href="scene_high_detail.usda" download>高精度教室＋相同工作区 USD 入口</a> · <a href="layout.json">精确布局与来源</a> · <a href="build_receipt.json">静态构建检查</a> · <a href="capture_result.json">六视角原生渲染记录</a> · <a href="../../../reports/classroom_lighting_diagnosis_20261108_v1/index.html">亮度基准对照</a></p>
<p class="note">两个 USD 入口均引用现有资产，需要在当前工作区内打开；不是自包含 USDZ。仅新增独立设计目录，原 exports、旧教室场景、雷达／深度导航发布配置与旧成绩不变。本页六张 RGB 和六张深度预览内嵌，可单文件离线审阅。高精度入口完成组合检查，当前六视角渲染来自精简入口。</p></main>
<script>const data=__IMAGES__,layout=__LAYOUT__,views=__VIEWS__;const notes={TableA:'沿黑板旁的短边摆放，左侧保留整理台面，另一端承托原小冰箱。台腿与下层板完整保留。',TableB:'沿侧墙方向延伸，原案板位于中段，从教室中央一侧接近。',MiniFridge:'复用 Palatial D00201 小冰箱，尺寸约 0.48×0.503×0.50 米，底部约 0.851 米，门面朝操作区。当前闭门静态展示。',CuttingBoard:'复用原 Lightwheel 案板，尺寸约 0.26×0.603 米，放在原 0.85 米工作台上。',Sink:'复用原 Sink054 水槽与龙头，盆沿与台面约齐高，独立于两张工作桌。',SinkFrame:'复用原四腿不锈钢架，约 0.65×0.90 米，与案板台间隔 0.20 米；给排水待现场确认。'};
function draw(){const v=document.querySelector('#view').value,m=document.querySelector('#mode').value;document.querySelector('#render').src=data[v][m];document.querySelector('#render_caption').textContent=views.find(x=>x.id===v).label+(m==='depth'?' · 深度 512×512，0～10 米灰度':' · 原生 RGB 1280×720，17 盏灯 +6EV');}
function select(id){const o=layout.objects.find(x=>x.id===id);document.querySelector('#object_title').textContent=o.label;document.querySelector('#details').textContent=notes[id]+' 中心（房间坐标）：'+o.center_m.slice(0,2).map(x=>x.toFixed(2)).join(', ')+' m；占地：'+o.size_m.slice(0,2).map(x=>x.toFixed(3)).join(' × ')+' m。';document.querySelectorAll('[data-object]').forEach(x=>x.classList.toggle('selected',x.dataset.object===id));}
document.querySelector('#view').value='corner';for(const id of ['view','mode'])document.querySelector('#'+id).addEventListener('change',draw);document.querySelectorAll('[data-object]').forEach(x=>{x.addEventListener('click',()=>select(x.dataset.object));x.addEventListener('keydown',e=>{if(e.key==='Enter')select(x.dataset.object);});});for(const pair of [['show_reservations','reservations'],['show_approaches','approaches']])document.querySelector('#'+pair[0]).addEventListener('change',e=>document.querySelector('#'+pair[1]).style.display=e.target.checked?'':'none');draw();select('TableA');</script></html>'''
    for key, value in {'__OPTIONS__': options, '__SVG__': svg, '__ROWS__': rows, '__IMAGES__': json.dumps(images),
                       '__LAYOUT__': json.dumps(layout, ensure_ascii=False), '__VIEWS__': json.dumps(capture['views'], ensure_ascii=False)}.items():
        document = document.replace(key, value)
    (out / 'index.html').write_text(document)
    shutil.copy2(Path(__file__), out / 'source' / Path(__file__).name)
    print(json.dumps(dict(report=str(out / 'index.html'), html_sha256=hashlib.sha256((out / 'index.html').read_bytes()).hexdigest(),
                         views=len(capture['views']), embedded_images=len(images) * 2)))


if __name__ == '__main__':
    main()
