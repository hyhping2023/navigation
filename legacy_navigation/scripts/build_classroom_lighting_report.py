"""Offline review of session-only classroom brightness ablations."""
import argparse
import base64
import hashlib
import html
import json
from pathlib import Path
import shutil

import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
out = a.output.resolve()
r = json.loads((out / 'result.json').read_text())
assert r['passed']
names = dict(baseline='当前：灯 +4EV，ISO 200', emitters_down_30mm='灯下移 30mm，其余不变',
             hide_diffuser='临时隐藏发光灯罩（仅诊断）', light_EV6='灯 +6EV，ISO 200',
             camera_ISO800='灯 +4EV，ISO 800', baseline_repeat='恢复当前条件，复测')
images = {key: {str(view): 'data:image/png;base64,' + base64.b64encode(
    (out / f'{key}_view_{view}.png').read_bytes()).decode() for view in range(4)} for key in names}
baseline = r['results'][0]
table = ''
summary = []
for row in r['results']:
    key = row['condition']
    mean = float(np.mean([v['lower_wall_floor_mean_255'] for v in row['views']]))
    clip = max(v['full_saturated_pixel_fraction'] for v in row['views'])
    depth_max = 0.
    mismatch = 0.
    for view in range(4):
        reference = np.load(out / f'baseline_view_{view}_depth.npy')
        value = np.load(out / f'{key}_view_{view}_depth.npy')
        valid = np.isfinite(value) & np.isfinite(reference)
        depth_max = max(depth_max, float(np.abs(value[valid] - reference[valid]).max()))
        mismatch = max(mismatch, float((np.isfinite(value) != np.isfinite(reference)).mean()))
    summary.append(dict(condition=key, lower_wall_floor_luma_255=mean, max_saturated_fraction=clip,
        max_depth_difference_m=depth_max, max_validity_mismatch=mismatch))
    table += f'<tr><td>{html.escape(names[key])}</td><td>{mean:.2f}</td><td>{clip*100:.3f}%</td><td>{depth_max*1000:.3f}</td></tr>'
options = ''.join(f'<option value="{key}">{html.escape(name)}</option>' for key, name in names.items())
document = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>教室为什么偏暗：灯光与曝光对照</title>
<style>*{box-sizing:border-box}body{background:#111a25;color:#e7eef8;font:16px/1.7 system-ui;margin:0;padding:24px;overflow-wrap:anywhere}main{max-width:1200px;margin:auto}h1{font-size:26px}h2{font-size:20px}a{color:#98ceff}.controls{display:flex;gap:15px;flex-wrap:wrap}select{font:inherit;padding:8px;max-width:100%;background:#25364b;color:white}label{max-width:100%}.pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}figure{margin:15px 0;min-width:0}img{width:100%;display:block}figcaption{font-size:14px}.scroll{overflow:auto}table{width:100%;border-collapse:collapse}th,td{padding:9px;text-align:left;border-bottom:1px solid #41536b}.note{color:#b6c5d9;font-size:14px}@media(max-width:650px){body{padding:12px}.pair{grid-template-columns:minmax(0,1fr)}}</style>
<main><h1>画面偏暗的原因：灯光与相机曝光未配平</h1>
<p>17 盏灯均已开启；当前灯具为 +4EV，但相机固定 ISO 200、f/5、1/50 秒、关闭自动曝光，使用 HejlHableAlu 色调映射。这组参数没有按教室亮度进行校准。此前只校验了开灯及比较条件一致，没有完成亮度校准。</p>
<p>本次在相同场景与四视点，分别调整灯具位置、灯罩可见性、灯具发光量和相机 ISO。17 条灯具中央出光射线均直接命中地面；下移 30mm 改善小，隐藏灯罩反而更暗。提高灯具至 +6EV 或把 ISO 提至 800 才显著变亮，支持主要是光照与曝光组合偏暗。</p>
<div class="controls"><label>右侧对照 <select id="condition">__OPTIONS__</select></label><label>视点 <select id="view"><option value="0">1</option><option value="1">2</option><option value="2">3</option><option value="3">4</option></select></label></div>
<div class="pair"><figure><figcaption>当前：灯 +4EV／ISO 200</figcaption><img id="baseline" alt="原亮度"></figure><figure><figcaption id="caption"></figcaption><img id="comparison" alt="对照亮度"></figure></div>
<h2>亮度与几何变化</h2><p>亮度统计选取图像下半部中央区域，避开上方灯条；为 0～255 显示亮度的四视点均值，不能解释为真实照度 lux。高亮占比定义为 RGB 三通道均 ≥250，占比列取四视点最大值。</p>
<div class="scroll"><table><thead><tr><th>条件</th><th>墙／地面平均亮度</th><th>高亮占比</th><th>最大深度差 mm</th></tr></thead><tbody>__TABLE__</tbody></table></div>
<p>可先以灯具 +6EV、ISO 200 作为更亮的预览候选。它保留了场景几何，且本次高亮占比较低；若要匹配真实教室，还需真实照片与照度参考，不能把更亮直接当作物理标定准确。</p>
<p class="note">一个新进程的静态诊断，不是新的速度评测、SAM 验证或导航成绩。仅改运行中的匿名 session layer，原始 exports、已交付带灯场景、既有报告与导航默认均未修改。隐藏灯罩仅用于排查遮挡，不能作为正式几何修复。原始数据：<a href="result.json">有效相机设置与逐视点亮度</a> · <a href="geometry_audit.json">射线与灯罩材质</a> · <a href="summary.json">深度对照汇总</a> · <a href="../classroom_render_optimization_20261108_v4/index.html">原速度报告</a></p></main>
<script>const images=__IMAGES__;const names=__NAMES__;document.querySelector('#condition').value='light_EV6';document.querySelector('#view').value='1';function draw(){const v=document.querySelector('#view').value,c=document.querySelector('#condition').value;document.querySelector('#baseline').src=images.baseline[v];document.querySelector('#comparison').src=images[c][v];document.querySelector('#caption').textContent=names[c];}for(const id of ['condition','view'])document.querySelector('#'+id).addEventListener('change',draw);draw();</script></html>'''
for key, value in dict(__OPTIONS__=options, __TABLE__=table, __IMAGES__=json.dumps(images),
                       __NAMES__=json.dumps(names, ensure_ascii=False)).items():
    document = document.replace(key, value)
(out / 'index.html').write_text(document)
(out / 'summary.json').write_text(json.dumps(dict(results=summary), ensure_ascii=False, indent=2) + '\n')
shutil.copy2(Path(__file__), out / 'source' / Path(__file__).name)
print(json.dumps(summary, indent=2))
