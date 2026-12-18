"""Standalone offline diagnostics: actual RGB-D, height coverage, and VO failures."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]; WORKSPACE = ROOT.parent


def data_image(image, fmt='PNG'):
    data = io.BytesIO(); image.save(data, format=fmt)
    return 'data:image/' + ('jpeg' if fmt == 'JPEG' else 'png') + ';base64,' + base64.b64encode(data.getvalue()).decode()


def map_image(path):
    with np.load(path) as data:
        known, occupied, counts = data['known'], data['occupied'], data['free_height_count']
        origin, resolution = data['origin'], float(data['resolution'])
        color = np.full((*known.shape, 3), [49, 59, 75], np.uint8)
        color[counts > 0] = [201, 164, 76]; color[known] = [47, 169, 130]; color[occupied] = [223, 92, 101]
        lo = np.floor(([-.8, -2.2]-origin)/resolution).astype(int)
        hi = np.ceil(([3.5, 2.2]-origin)/resolution).astype(int)
        array = np.flipud(color[lo[0]:hi[0], lo[1]:hi[1]].transpose(1, 0, 2))
        image = Image.fromarray(array).resize((516, 528), Image.Resampling.NEAREST)
        draw = ImageDraw.Draw(image)
        def pixel(x, y): return ((x+.8)/4.3*516, (2.2-y)/4.4*528)
        corners = [pixel(x, y) for x, y in [(-.2985, -.2375), (-.2985, .2375), (.2775, .2375), (.2775, -.2375)]]
        draw.line(corners+[corners[0]], fill='#8fbaff', width=3)
        draw.line([pixel(0, 0), pixel(.5, 0)], fill='#8fbaff', width=3)
        draw.text((10, 10), 'Local odometry frame: +X forward, +Y left', fill='white')
        draw.text((10, 505), 'X: -0.8 .. 3.5 m   Y: -2.2 .. 2.2 m', fill='white')
        return data_image(image)


def vo_plot(folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.2))
    for axis, name in zip(axes, ['door_01', 'desks_01', 'workarea_01']):
        rows = [json.loads(line) for line in (folder/f'{name}_vo.jsonl').open()]
        gt = np.array([r['evaluator_relative_pose'] for r in rows]); estimated = np.array([r['estimated_pose'] for r in rows])
        axis.plot(gt[:, 0], gt[:, 1], color='#69798d', lw=2, label='GT: evaluation only')
        axis.plot(estimated[:, 0], estimated[:, 1], color='#148e7a', lw=1.5, label='Camera estimate')
        rejected = np.array([not r['tracked'] for r in rows])
        if rejected.any(): axis.scatter(estimated[rejected, 0], estimated[rejected, 1], color='#dd5266', s=8, label='Rejected / frozen')
        axis.set_title(name); axis.set_xlabel('local X (m)'); axis.set_ylabel('local Y (m)'); axis.grid(alpha=.2)
        axis.set_aspect('equal', adjustable='datalim'); axis.legend(fontsize=7)
    fig.tight_layout(); buffer = io.BytesIO(); fig.savefig(buffer, format='png', dpi=130); plt.close(fig)
    return 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode()


def main():
    p = argparse.ArgumentParser(); p.add_argument('--folder', type=Path, required=True); a = p.parse_args()
    summary = json.loads((a.folder/'summary.json').read_text())
    evidence = WORKSPACE/'classroom_scene/outputs/rgbd_testcases_20261029_v4'
    episodes = {p.parent.name: p.parent for p in evidence.glob('*/episodes/*/observations.jsonl')}
    cards = []
    for item in summary['voxel_visibility_audit']:
        name = item['case']; episode = episodes[name]
        obs = json.loads((episode/'observations.jsonl').open().readline())
        rgb = Image.open(episode/obs['rgb']).convert('RGB'); rgb.thumbnail((640, 480))
        depth = np.asarray(Image.open(episode/obs['depth_mm'])) * .001
        normalized = np.uint8(np.clip((depth-.2)/7.8, 0, 1)*255)
        depth_rgb = cv2.cvtColor(cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
        depth_rgb[depth == 0] = 0
        cards.append(dict(case=name, group=item['group'], category=item['category'], decision=item['decision'],
            rgb=data_image(rgb, 'JPEG'), depth=data_image(Image.fromarray(depth_rgb)),
            map=map_image(a.folder/f'{name}_initial_map.npz')))
    table = ''.join(f"<tr><td>{r['case']}</td><td>{r['accepted']}/{r['frames']}</td><td>{r['final_position_error_m']*100:.2f} cm</td><td>{np.degrees(r['final_yaw_error_rad']):.2f}°</td></tr>" for r in summary['causal_rgbd_odometry_replays'])
    html = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>RGB-D V1 · 无雷达工程检查</title><style>
:root{font:16px/1.65 system-ui,sans-serif;color:#263449;background:#f3f6fa}body{max-width:1280px;margin:auto;padding:30px}h1{font-size:30px;margin:0}h2{font-size:22px;margin-top:30px}.muted{color:#586a81}.box{background:white;border-radius:14px;padding:22px;margin:20px 0;box-shadow:0 2px 15px #20304008}.stats{display:flex;gap:14px;flex-wrap:wrap}.stat{background:#e7eef5;padding:12px 22px;border-radius:10px}.stat b{display:block;font-size:26px}.warning{border-left:5px solid #d08d39;padding:12px 18px;background:#fff5e6}.controls{display:flex;flex-wrap:wrap;gap:8px}button,select{font:inherit;border:1px solid #cad5e0;border-radius:7px;padding:6px 12px;background:white;cursor:pointer}button.active{background:#225880;color:white}.views{display:grid;grid-template-columns:1fr 1fr 1.05fr;gap:14px}.views img{width:100%;border-radius:8px}.views p{margin:4px 0;color:#52637b;font-size:14px}.legend span{padding:2px 8px;border-radius:5px;margin-right:8px}pre{overflow:auto;background:#edf2f7;padding:12px;font-size:13px}table{border-collapse:collapse;width:100%}td,th{text-align:left;padding:10px;border-bottom:1px solid #e1e8f0}img.plot{width:100%}@media(max-width:850px){.views{grid-template-columns:1fr}body{padding:16px}}
</style><h1>深度相机 V1 · 工程原型</h1><p class="muted">rgbd-v1 · 基线 v8final · RGB + 实测深度 · 三阶段 · 固定导航姿态双臂</p>
<div class="warning"><b>尚未完成自主导航验收。</b> 这是旧参考录制的离线开发检查。参考控制器后续怎么走，不受本策略的停车指令影响；没有新增原生闭环执行或导航成绩。</div>
<div class="stats"><div class="stat"><b>0</b>雷达输入</div><div class="stat"><b>16 / 18</b>首帧定位初始化</div><div class="stat"><b>18 / 18</b>首帧输出停车</div><div class="stat"><b>未定义</b>V1导航成功率</div></div>
<div class="box"><h2>地图保留高度，底盘规划平面位置与朝向</h2><p>3D可见性体素 → 全高度二维通行图 → SE(2)曲线路径。桌腿、桌面和上部碰撞均参与检查；未知高度、无效深度与侧后方不补成自由空间。</p><p>① 起步观测／补盲 → ② 探索／目标接近 → ③ 位置／朝向对齐。冰箱、案板、洗手槽由当前RGB识别，实测深度提供距离；本轮未运行SAM模型推理。</p><p>现有相机水平87°、垂直70.88°，安装高0.98 m、俯角15°。理想最近可见地面距相机约0.810 m，距底盘原点约0.940 m。当前保守全高度模型及自身遮挡进一步限制起步；单纯旋转整圈不能保证消除近地盲区。</p></div>
<div class="box"><h2>18个首帧：实际视图与高度覆盖</h2><div class="controls"><select id="group"><option value="all">全部</option><option value="door">教室门</option><option value="desks">课桌</option><option value="workarea">操作区</option></select><div id="cases" class="controls"></div></div><h3 id="name"></h3><p id="status"></p><div class="views"><div><img id="rgb"><p>对齐RGB · 首帧</p></div><div><img id="depth"><p>光轴Z深度：近→远为蓝→红，0.2–8 m；黑色无效</p></div><div><img id="map"><p>初始局部坐标，蓝色为机器人包络参考</p></div></div><p class="legend"><span style="background:#313b4b;color:white">未知</span><span style="background:#c9a44c">部分高度可见</span><span style="background:#2fa982;color:white">全高度新鲜自由</span><span style="background:#df5c65;color:white">障碍</span></p><pre id="details"></pre></div>
<div class="box"><h2>三个旧例的因果RGB-D里程计重放</h2><p>各前90帧、0–8.9秒。图中GT仅作估计返回后的评估，未输入定位或规划。课桌段定位失效后估计冻结；末误差97.79 cm不能当作成功停车误差。</p><table><thead><tr><th>片段</th><th>接受帧／全部帧</th><th>末位置误差</th><th>末朝向误差</th></tr></thead><tbody>TABLE</tbody></table><img class="plot" src="VOPLOT"></div>
<div class="box"><h2>当前结论</h2><p>16个起点可初始化定位，但无法以现有观测证明整车近场扫掠可通行；2个首帧纹理不足。V1保留停车结果。后续优先完善近场观测、实际车体自遮挡与低纹理定位，再在新目录执行完整三阶段闭环。</p><p>38项工程测试通过；v8final的126份源码保持原SHA256。CPU体素原型、语义模型、真实RGB-D标定和独立执行端尚无实机实时性或完整导航验证。</p></div>
<script id="evidence" type="application/json">DATA</script><script>
const data=JSON.parse(document.querySelector('#evidence').textContent); const $=s=>document.querySelector(s); let current=data.find(x=>x.case==='door_01')||data[0];
function show(c){current=c;$('#name').textContent=c.case+' · '+c.category;$('#status').textContent=c.decision.tracking.tracked?'已初始化定位；近场通行证据不足，停车':'RGB-D定位未初始化，停车';for(const k of ['rgb','depth','map'])$('#'+k).src=c[k];$('#details').textContent=JSON.stringify({status:c.decision.status,tracking:c.decision.tracking,panorama_fraction:c.decision.panorama_fraction,map:c.decision.map,command_vw:c.decision.command_vw},null,2);for(const b of $('#cases').children)b.classList.toggle('active',b.textContent===c.case)}
function buttons(){const group=$('#group').value;$('#cases').replaceChildren();const selected=data.filter(c=>group==='all'||c.group===group);for(const c of selected){const b=document.createElement('button');b.textContent=c.case;b.onclick=()=>show(c);$('#cases').append(b)}show(selected.find(c=>c.case===current.case)||selected[0]);}$('#group').onchange=buttons;buttons();document.documentElement.dataset.caseCount=data.length;
</script></html>'''
    html = html.replace('TABLE', table).replace('VOPLOT', vo_plot(a.folder)).replace('DATA', json.dumps(cards, ensure_ascii=False).replace('</', '<\\/'))
    path = a.folder/'index.html'
    if path.exists(): raise FileExistsError(path)
    path.write_text(html)
    (a.folder/'report_receipt.json').write_text(json.dumps(dict(standalone=True, cases=len(cards),
        html_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), bytes=path.stat().st_size,
        generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        closed_loop_execution=False), indent=2)+'\n')
    print(json.dumps(dict(report=str(path), cases=len(cards), bytes=path.stat().st_size)))


if __name__ == '__main__': main()
