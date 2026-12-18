"""Build the offline concept plan from layout.json; no simulator is launched."""
import base64
import html
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
layout = json.loads((HERE / "layout.json").read_text())
SCALE, LEFT, TOP = 100, 80, 65


def xy(x, y):
    return LEFT + SCALE * x, TOP + SCALE * (6 - y)


def box(obj, fill, stroke, extra=""):
    x, y = obj["center_xy_m"]
    w, h = obj["size_xy_m"]
    sx, sy = xy(x - w / 2, y + h / 2)
    title = html.escape(f'{obj["name"]}：{w:.3f} × {h:.3f} m。{obj["description"]}')
    return f'<rect class="object" data-id="{obj["id"]}" x="{sx:g}" y="{sy:g}" width="{w*SCALE:g}" height="{h*SCALE:g}" rx="3" fill="{fill}" stroke="{stroke}" stroke-width="2" tabindex="0" {extra}><title>{title}</title></rect>'


objects = {o["id"]: o for o in layout["objects"]}
shapes = [
    box(objects["table_a"], "#e9cba2", "#9b7246"),
    box(objects["table_b"], "#e9cba2", "#9b7246"),
    box(objects["mini_fridge"], "#d5e6f4", "#49799b"),
    box(objects["cutting_board"], "#c48c56", "#80512e"),
    box(objects["sink_stand"], "#d6e2e1", "#537b77"),
    box(objects["blackboard"], "#255b52", "#17483f"),
]
desks = []
for x, y in layout["optional_student_desks"]["centers_xy_m"]:
    sx, sy = xy(x - .45, y + .25)
    cx, cy = xy(x, y - .65)
    desks.append(f'<rect x="{sx:g}" y="{sy:g}" width="90" height="50" rx="4" fill="#e6e7ed" stroke="#a3a9bb"/><rect x="{cx-22.5:g}" y="{cy-22.5:g}" width="45" height="45" rx="7" fill="#c9d5e9" stroke="#8e9ab4"/>')

markers = []
for marker in layout["approach_markers"]:
    x, y = xy(*marker["center_xy_m"])
    points = "0,-13 -6,0 6,0" if marker["facing"] == "north" else "13,0 0,-6 0,6"
    markers.append(f'<g transform="translate({x:g} {y:g})"><circle r="6" fill="#467e69" stroke="white" stroke-width="2"/><polygon points="{points}" fill="#467e69"/></g>')

door = objects["mini_fridge"]["door"]
hx, hy = xy(*door["hinge_xy_m"])
door_radius = door["panel_width_m"] * SCALE
angle = math.radians(door["opening_deg"][1])
door_tip_x, door_tip_y = hx - door_radius * math.cos(angle), hy + door_radius * math.sin(angle)


def preview(name, alt):
    data = base64.b64encode((HERE / "evidence/previews" / name).read_bytes()).decode()
    return f'<img src="data:image/png;base64,{data}" alt="{alt}" style="display:block;width:100%;height:180px;object-fit:contain;background:#252525;border-radius:8px;margin:12px 0">'

svg = f'''<svg id="floorplan" viewBox="0 0 960 750" xmlns="http://www.w3.org/2000/svg" font-family="Noto Sans CJK SC, Microsoft YaHei, sans-serif" role="img" aria-labelledby="plan-title plan-desc">
<title id="plan-title">8×6 米实训教室，L 型双长桌布局</title>
<desc id="plan-desc">西北侧长桌 A 放小冰箱；南北向长桌 B 放案板。洗手台独立放在桌 B 南端旁，操作区向西侧开放。图中尺寸为概念设计。</desc>
<defs>
 <pattern id="grid" width="100" height="100" patternUnits="userSpaceOnUse" x="80" y="65"><path d="M100 0H0V100" fill="none" stroke="#e7ebef" stroke-width="1"/></pattern>
 <marker id="arrow" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto"><path d="M0 0L6 3L0 6" fill="none" stroke="#78a294" stroke-width="1.4"/></marker>
</defs>
<rect width="960" height="750" fill="#fff"/>
<rect x="80" y="65" width="800" height="600" fill="#fafbfc"/>
<rect x="80" y="65" width="800" height="600" fill="url(#grid)"/>
<path d="M80 665V65H880V665H240 M120 665H80" fill="none" stroke="#47515e" stroke-width="7"/>
<path d="M80 185V405" stroke="#8bc2d6" stroke-width="9"/>
<path d="M80 255H90 M80 330H90" stroke="#fff" stroke-width="3"/>
<text x="99" y="218" fill="#5e8393" font-size="14">侧窗</text>
<g fill="none" stroke="#929ca8" stroke-width="1.2"><path d="M80 40V26 M80 33H880 M880 26V40 M48 65H34 M41 65V665 M34 665H48"/></g>
<g fill="#637081" font-size="15" text-anchor="middle"><text x="480" y="24">8.0 m（示例教室）</text><text transform="translate(24 365) rotate(-90)">6.0 m</text></g>
<g id="student-desks" style="display:none">{''.join(desks)}
 <path d="M345 554H500 M345 548V560 M500 548V560" stroke="#9aa5b4" fill="none"/>
 <text x="422.5" y="579" font-size="14" fill="#637081" text-anchor="middle">净距 1.55 m</text>
</g>
<g id="empty-classroom"><text x="620" y="349" fill="#a4adba" font-size="23" text-anchor="middle">教学区 / 开阔区</text><text x="620" y="380" fill="#a4adba" font-size="15" text-anchor="middle">可切换显示课桌椅</text></g>
<path d="M175 598V285" fill="none" stroke="#8bae9e" stroke-width="3" stroke-dasharray="8 7" marker-end="url(#arrow)"/>
<circle cx="175" cy="285" r="75" fill="#e4f0e9" fill-opacity=".8" stroke="#8bae9e" stroke-dasharray="6 5"/>
<rect x="108" y="307" width="134" height="25" rx="3" fill="#e4f0e9"/>
<text x="175" y="325" text-anchor="middle" fill="#648373" font-size="14">转身预留 Ø1.5 m</text>
{''.join(shapes)}
<rect x="289" y="362" width="43" height="55" rx="11" fill="#f5faf9" stroke="#6d9691" stroke-width="2"/>
<path d="M330 378H315V392" fill="none" stroke="#73938f" stroke-width="4"/>
<g fill="#634c37" font-size="17"><text x="265" y="108">桌 A</text><text x="246" y="133" font-size="13">1.8 × 0.70 m</text><text x="310" y="183" text-anchor="middle">桌 B</text><text x="335" y="313" transform="rotate(-90 335 313)" font-size="13">1.8 × 0.70 m</text></g>
<text x="205" y="115" text-anchor="middle" fill="#426580" font-size="13">小冰箱</text>
<path d="M325 255H363" stroke="#a37951"/>
<text x="370" y="260" fill="#88613d" font-size="15">案板（桌面）</text>
<path d="M345 395H365" stroke="#6a8c87"/>
<text x="372" y="391" fill="#527a74" font-size="15">独立洗手台架</text>
<text x="372" y="415" fill="#74847f" font-size="13">与桌 B 相隔 0.20 m</text>
<text x="650" y="94" text-anchor="middle" fill="#386356" font-size="15">黑板 / 白板</text>
<path id="door-sweep" d="M{hx:g} {hy:g}L{hx-door_radius:g} {hy:g}A{door_radius:g} {door_radius:g} 0 0 0 {door_tip_x:g} {door_tip_y:g}Z" fill="#edb65b" fill-opacity=".23" stroke="#d0a24f" stroke-dasharray="4 3"/>
<line id="door-panel" x1="{hx:g}" y1="{hy:g}" x2="{door_tip_x:g}" y2="{door_tip_y:g}" stroke="#cd7b3f" stroke-width="6" stroke-linecap="round"/>
<circle cx="{hx:g}" cy="{hy:g}" r="3.5" fill="#754422"/>
<text x="97" y="177" fill="#ab7c3c" font-size="12">门扫掠示意 →</text>
{''.join(markers)}
<text x="180" y="700" text-anchor="middle" fill="#637081" font-size="15">入口 1.2 m</text>
<text x="880" y="700" text-anchor="end" fill="#87919d" font-size="13">原点：西南角 · 1 格 = 1 米 · 北向上</text>
<text x="80" y="735" fill="#87919d" font-size="12">绿色箭头为接近位示意；门扫掠与转身区用于布置讨论，尚未完成三维碰撞验证。</text>
</svg>'''

script = '''const layout = __LAYOUT__;
const input = document.getElementById('door-angle');
const output = document.getElementById('angle-value');
const fridgeDoor = layout.objects.find(item => item.id === 'mini_fridge').door;
const hx = 80 + 100 * fridgeDoor.hinge_xy_m[0], hy = 65 + 100 * (6 - fridgeDoor.hinge_xy_m[1]);
const radius = 100 * fridgeDoor.panel_width_m;
function updateDoor() {
  const angle = Number(input.value), a = angle * Math.PI / 180;
  const x = hx - radius * Math.cos(a), y = hy + radius * Math.sin(a);
  document.getElementById('door-panel').setAttribute('x2', x);
  document.getElementById('door-panel').setAttribute('y2', y);
  document.getElementById('door-sweep').setAttribute('d', angle === 0 ? `M${hx} ${hy}H${hx-radius}` : `M${hx} ${hy}L${hx-radius} ${hy}A${radius} ${radius} 0 0 0 ${x} ${y}Z`);
  output.textContent = angle + '°';
}
input.addEventListener('input', updateDoor);
document.getElementById('reset-door').addEventListener('click', () => { input.value = input.value === '0' ? '100' : '0'; updateDoor(); });
document.getElementById('show-desks').addEventListener('change', event => {
  document.getElementById('student-desks').style.display = event.target.checked ? '' : 'none';
  document.getElementById('empty-classroom').style.display = event.target.checked ? 'none' : '';
});
function selectObject(id) {
  const obj = layout.objects.find(item => item.id === id);
  if (!obj) return;
  document.getElementById('object-name').textContent = obj.name;
  document.getElementById('object-detail').textContent = obj.description;
  document.getElementById('object-coordinates').textContent = `中心 (${obj.center_xy_m.join(', ')}) m · 占地 ${obj.size_xy_m.map(v => v.toFixed(3)).join(' × ')} m`;
  document.querySelectorAll('.object').forEach(node => node.style.strokeWidth = node.dataset.id === id ? '4' : '2');
}
document.querySelectorAll('.object').forEach(node => {
  node.addEventListener('click', () => selectObject(node.dataset.id));
  node.addEventListener('keydown', event => { if (event.key === 'Enter') selectObject(node.dataset.id); });
});
updateDoor(); selectObject('mini_fridge');
'''.replace("__LAYOUT__", json.dumps(layout, ensure_ascii=False))

page = '''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>教室场景 · L 型双长桌布置与素材核查</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f1f4f7;color:#263342;font:15px/1.75 system-ui,-apple-system,"Noto Sans CJK SC","Microsoft YaHei",sans-serif}a{color:#346b94;text-underline-offset:3px}header{background:#1d2d3b;color:#f1f6fb;padding:38px max(24px,calc((100vw - 1380px)/2)) 32px}header small{color:#abc0d2;letter-spacing:2px}h1{font-size:29px;line-height:1.4;margin:12px 0}header p{color:#c2ced9;max-width:930px;margin:0}main{max-width:1430px;margin:24px auto;padding:0 24px 40px}.workspace{display:grid;grid-template-columns:minmax(0,1fr) 320px;gap:20px}.panel{background:white;border:1px solid #e0e6ec;border-radius:14px;overflow:hidden}.plan{padding:12px}svg{display:block;width:100%;height:auto;font-family:inherit}.object{cursor:pointer}.object:focus{outline:none;filter:drop-shadow(0 0 4px #60949f)}aside{padding:22px}h2{font-size:19px;margin:0 0 12px}h3{font-size:16px;margin:22px 0 8px}p{margin:8px 0 14px}.caption{font-size:13px;color:#778493}.badge{display:inline-block;font-size:12px;padding:2px 9px;background:#edf4ef;color:#52745d;border-radius:12px}.warm{background:#fff3e2;color:#986a2d}.control{margin:16px 0}input[type=range]{width:100%;accent-color:#b67c3e}button{border:1px solid #d4dde6;background:#f6f8fa;color:#3f5364;border-radius:7px;padding:6px 14px;cursor:pointer;font:inherit}label{cursor:pointer}#object-coordinates{font-size:13px;color:#738294}hr{border:0;border-top:1px solid #e5eaf0;margin:22px 0}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin-top:20px}.card{padding:22px}.card h2{font-size:17px}.card p{font-size:14px}.links{display:flex;gap:22px;flex-wrap:wrap;margin-top:22px}.note{margin-top:20px;padding:18px 22px;background:#e9eff4;border-radius:12px;color:#5a6d7e;font-size:14px}.specs{padding:24px;margin-top:20px;overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:10px 13px;text-align:left;border-bottom:1px solid #e6ebef}th{color:#647383;font-weight:600}footer{font-size:13px;color:#87929d;margin-top:22px}@media(max-width:1000px){.workspace{grid-template-columns:1fr}.cards{grid-template-columns:1fr 1fr}aside{display:grid;grid-template-columns:1fr 1fr;gap:16px}aside hr{display:none}}@media(max-width:620px){header{padding:26px 20px}h1{font-size:23px}main{padding:0 10px}.cards,aside{grid-template-columns:1fr}.plan{padding:0}.links{gap:12px}}
</style></head><body>
<header><small>SCENE STUDY · 2026-10-28</small><h1>实训教室：L 型双长桌、小冰箱与独立洗手台</h1><p>建议在教室前侧设置操作区：一张长桌放冰箱，另一张放案板，洗手台独立接在案板桌末端旁。以下按 8 × 6 米教室给出尺寸草案，门窗位置待真实场地确认。</p></header>
<main><div class="workspace"><section class="panel plan">__SVG__</section><aside class="panel">
<div><span class="badge warm">概念平面 · 尚未物理仿真</span><h2 style="margin-top:16px">检查门与操作空间</h2><p class="caption">调整滑块查看小冰箱门的二维展开范围。图中门宽及箱体占地略放大，开角沿用源模型 0～100°。</p><div class="control"><label for="door-angle">冰箱门开角 <strong id="angle-value">100°</strong></label><input id="door-angle" type="range" min="0" max="100" value="100"><button id="reset-door" type="button">开 / 关门</button></div><div class="control"><label><input id="show-desks" type="checkbox"> 显示可选学生课桌椅</label><p class="caption">默认保留两张长桌；通过黑板、窗和顶灯形成教室环境。</p></div></div><hr>
<div><h2 id="object-name">小冰箱</h2><p id="object-detail"></p><p id="object-coordinates"></p><p class="caption">点击图中的物体查看位置和布置理由。</p><h3>布局原则</h3><p>冰箱门避开 L 内角；三个操作目标朝向同一片开阔区。洗手台与案板相邻，支架独立落地。</p><p class="caption">转身区直径 1.5 m；若增设图示学生桌，东侧最窄净距约 1.55 m。最终按完整机器人和开门路径复核。</p></div>
</aside></div>
<section class="cards">
<article class="panel card"><span class="badge">NVIDIA · 入口层已检查</span><h2>同款不锈钢长桌 × 2</h2>__TABLE_PREVIEW__<p>table_metal_stainless_a03：源元数据约 1.80 × 0.70 × 0.85 m，带下层板，CC-BY-4.0。两份端接组成 L。完整导入时需保留 payload 与纹理依赖。</p><a href="https://huggingface.co/datasets/nvidia/simready-assets/tree/653d91e182011f357cf1644013cc94ddf194d349/table_metal_stainless_a03">具体长桌素材 →</a><p class="caption">预览：NVIDIA 原库，CC-BY-4.0。</p></article>
<article class="panel card"><span class="badge">免费 · 门关节已检查</span><h2>桌面小冰箱 D00201</h2>__FRIDGE_PREVIEW__<p>Palatial Mini Fridge：实际几何约 48 × 50 × 50 cm；4 个刚体，独立门铰链 0～100°。米制 USD，CC-BY-4.0；自动开门需配置驱动并做运行检查。</p><a href="https://huggingface.co/datasets/PalatialSim/palatial-nv-asset-library/tree/69a87329036cec0440403351c12230970c4e67d8/D00201">具体小冰箱素材 →</a><p class="caption">预览：Palatial Platforms 原库背面视角，CC-BY-4.0；作者通过 NVIDIA 目录发布。</p></article>
<article class="panel card"><span class="badge">本地 USD 已检查</span><h2>案板与水槽可复用</h2><p>案板约 60.3 × 26.0 × 2.4 cm。水槽约 87.4 × 53.8 × 58.7 cm，包含龙头等部件，需加独立钢架。现有大型冰箱高约 2.05 m，可参考其门铰链结构。</p><a href="evidence/local_asset_inspection.json">尺寸和关节检查记录 →</a><br><a href="https://github.com/LightwheelAI/Lightwheel_Kitchen">Lightwheel 素材来源 →</a></article>
</section>
<section class="panel specs"><h2>建议尺寸</h2><table><thead><tr><th>部件</th><th>尺寸 / 位置</th><th>用途</th></tr></thead><tbody>
<tr><td>长桌 × 2</td><td>各 1.80 × 0.70 m，台面高约 0.85 m</td><td>同款不锈钢工作桌端接为 L</td></tr>
<tr><td>小冰箱</td><td>实际约 0.48 × 0.503 × 0.50 m</td><td>放桌 A 西段，门朝南，保留东侧铰链</td></tr>
<tr><td>案板</td><td>约 0.603 × 0.260 × 0.024 m</td><td>放桌 B，长边沿桌的长边</td></tr>
<tr><td>独立洗手台架</td><td>约 0.90 × 0.65 m，盆沿高 0.85 m</td><td>桌 B 南端旁，间距 0.20 m</td></tr>
</tbody></table></section>
<div class="note">冰箱交互需要独立门网格、刚体、铰链与分件碰撞。当前厨房构建脚本会统一冻结关节，新教室需保留门的交互分支。案板顶面视角、桌沿悬挑和支架也需纳入新场景检查。</div>
<nav class="links"><a href="REPORT.md">完整素材与实施分析</a><a href="layout.json">布局坐标 JSON</a><a href="layout.svg">导出 SVG 平面图</a><a href="evidence/local_asset_inspection.json">本地核查证据</a></nav>
<footer>图示没有执行导航评测或 PhysX 开合验证。各资产使用原始许可；Lightwheel 上游为 CC BY-NC 4.0。既有厨房场景、导航配置与冻结实验归档保持原有版本。</footer>
</main><script>__SCRIPT__</script></body></html>'''
page = page.replace("__SVG__", svg).replace("__SCRIPT__", script)
page = page.replace("__TABLE_PREVIEW__", preview("nvidia_table.png", "NVIDIA 不锈钢长桌原库预览"))
page = page.replace("__FRIDGE_PREVIEW__", preview("mini_fridge.png", "Palatial 小冰箱原库背面视角"))
(HERE / "index.html").write_text(page, encoding="utf-8")
(HERE / "layout.svg").write_text(svg, encoding="utf-8")
print("Wrote index.html and layout.svg")
