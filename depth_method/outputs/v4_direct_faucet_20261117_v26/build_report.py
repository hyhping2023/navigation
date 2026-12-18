"""Self-contained implementation evidence; explicitly retains the old video."""
import base64
import hashlib
import html
import json
import re
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
RUN = ROOT / 'classroom_scene/evaluations/kitchen20_sim62_transfer12_v25_20261117_v1'
CASE = RUN / 'runs/kitchen20_12'
read = lambda p: json.loads(p.read_text())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
for name in ('implementation_validation.json', 'integration_validation.json', 'observation_replay.json'):
    assert read(OUT / name)['passed']
replay = read(OUT / 'observation_replay.json')
sink = {r['sequence']: r for r in replay['all_observations'] if r['category'] == 'sink'}
evidence = []
for sequence in (1074, 1344):
    with np.load(CASE / 'inference' / f'{sequence:06d}.response.npz') as data:
        mask = np.asarray(data['identity_landmark_masks'][0], bool)
    y, x = np.nonzero(mask)
    x0, x1, y0, y1 = int(x.min()), int(x.max()), int(y.min()), int(y.max())
    lo, hi = np.quantile(x, [.02, .98])
    center = (lo + hi) / 2
    h, w = mask.shape
    row = sink[sequence]
    color = '#12cbb2' if row['current_metric_ready'] else '#ffb04c'
    caption = ('107.4 秒：完整水龙头、原 296 个有效深度点；旧高度门拒绝。新定位可用，仍需实际停稳确认。'
               if sequence == 1074 else '134.4 秒：水龙头触碰右边界，原裁切规则继续拒绝几何提交，只保留方向线索。')
    raw = CASE / 'rgb' / f'{sequence:06d}.png'
    evidence.append(f'''<figure><div class="image"><img alt="{html.escape(caption)}" src="data:image/png;base64,{base64.b64encode(raw.read_bytes()).decode()}">
<svg viewBox="0 0 {w} {h}" aria-label="同帧水龙头检测范围与当前图像横向中心"><rect x="{x0}" y="{y0}" width="{x1-x0+1}" height="{y1-y0+1}" fill="none" stroke="{color}" stroke-width="5"/><line x1="{center}" x2="{center}" y1="{y0}" y2="{y1}" stroke="{color}" stroke-width="3"/></svg></div><figcaption>{caption}</figcaption></figure>''')
old_tag = re.search(r'<video\b[\s\S]*?</video>', (RUN / 'index.html').read_text()).group()
video = re.sub(r'\s+id="[^"]*"', '', old_tag, count=1).replace('<video ', '<video id="oldVideo" ', 1)
commits = [r for r in sink.values() if r['committed']]
commit_rows = ''.join(f'<tr><td>{r["time_s"]:.1f} 秒</td><td>{html.escape(str(r["association"].get("confirmation_sequences")))}</td><td>{r["source_sequence"]}</td></tr>' for r in commits)
doc = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>v26 水龙头直接定位</title><style>
body{margin:0;background:#eef3f7;color:#19364a;font:16px/1.8 system-ui,sans-serif}main{max-width:1080px;margin:auto;padding:24px}section{background:white;border:1px solid #d1dde5;border-radius:14px;padding:22px;margin:20px 0}h1{font-size:30px;line-height:1.4}h2{font-size:22px}.note{padding:14px;background:#fff0d6;border-radius:8px}.lead{color:#087467;font-weight:700}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}.cards div{background:#edf5fa;padding:15px;border-radius:8px}.cards b{display:block;font-size:25px}img,video{width:100%;display:block}.image{position:relative}.image svg{position:absolute;inset:0;width:100%;height:100%}figure{margin:18px 0}figcaption{color:#486272;font-size:14px}table{width:100%;border-collapse:collapse;table-layout:fixed}td,th{text-align:left;border-bottom:1px solid #d6e0e8;padding:10px;vertical-align:top;overflow-wrap:anywhere}a{color:#176b9a;overflow-wrap:anywhere}summary{cursor:pointer}code{overflow-wrap:anywhere}@media(max-width:650px){main{padding:12px}section{padding:14px}.cards{grid-template-columns:1fr}h1{font-size:25px}td,th{font-size:13px;padding:6px}}
</style><main><p class="lead">独立候选 v26 · 水龙头直接作为视觉目标</p><h1>复用案板定位，取消盆体与架子依赖</h1><p>洗手架任务保留逻辑类别 sink，检测目标改为 faucet。直接使用与案板相同的 WorkareaViewTrack，不再通过盆体偏移量推算瞄准点。</p>
<section><div class="cards"><div><b>2541 / 2541</b>全部工程检查通过<br>原 2523＋新增 18</div><div><b>14 / 17</b>旧高度拒绝恢复为有效测量<br>另外 3 次正确保留裁切拒绝</div><div><b>0 次新导航</b>0 次模型调用<br>旧视频与旧结果保持</div></div><p class="note">本页是实现与离线验证报告。v26 尚未运行新闭环；回放采用原 v25 图像、位姿与停稳窗口，后续旧画面不能作为新动作的结果。</p></section>
<section><h2>定位流程与取消项</h2><p><strong>水龙头 RGB 检测 → 同帧标定深度 → 图像中心射线与深度定位 → 裁切补看／两次停稳确认 → 同实例目标更新 → 原地图规划与整机认证。</strong></p><table id="changes"><thead><tr><th>环节</th><th>v25</th><th>v26</th></tr></thead><tbody>
<tr><td>首次建立目标</td><td>完整盆体与水龙头同帧配对</td><td>完整水龙头及其当前深度，按案板流程确认</td></tr>
<tr><td>瞄准点</td><td>水龙头中位点＋初始盆体偏移量</td><td>水龙头实际图像横向中心＋同帧深度</td></tr>
<tr><td>关联</td><td>另有水龙头中位高度 4 cm 限制</td><td>取消该高度门，保留原 40 cm 同实例关联与停稳一致性</td></tr>
<tr><td>进场前缘</td><td>当前盆体掩码深度关联完整盆体点云</td><td>水龙头附近的当前实测深度，不要求盆体或架子语义掩码</td></tr>
</tbody></table><p>继续保留图像四边裁切检查、有效深度要求、独立停稳确认、原前缘时效、恢复预算、运动速度、地图证据、整机 4 cm 余量与全部提前制动。旧 V2 近场模块未在 V4 实例化，其配置仍强制依赖盆体配对，已从新候选移除；V4 观察位规划不变。</p><p>盆体和架子仍按真实深度作为障碍。到位距离按机身与实测前缘计算，水龙头坐标用于定位与居中。</p></section>
<section><h2>原始同帧证据</h2><p>框和竖线为 HTML 叠加：原水龙头检测范围与掩码横向中心；原 RGB 像素不改。它们不表示新动作或固定结构关键点。</p>@@IMAGES@@</section>
<section><h2>通过实际语义入口回放</h2><p>共回放 282 次原同帧观测，其中洗手架 140 次。只把原存档独立水龙头掩码放入普通目标检测字段，不向新跟踪器提供盆体掩码或独立 landmark。首次目标由 77.9／78.4 秒两份停稳源建立，洗手架段共提交 4 个停稳窗口。</p><table><thead><tr><th>提交时刻</th><th>两份独立来源序号</th><th>保留的源序号</th></tr></thead><tbody>@@COMMITS@@</tbody></table><p>原先因高度拒绝的 17 次中，14 次通过原深度与同实例检查，其余 3 次因真实裁切拒绝；通过测量不等于移动或完成导航。新检测提示本轮未重新调用模型，真实检测入口的提示与输出接线已由回归检查覆盖。</p></section>
<section><h2>原 v25 完整失败录像</h2><p>以下是原 v25 的 140.5 秒失败运行，不是 v26。960×360／5 fps，左 RGB、右深度／SAM／近期与长期二维地图，直接内嵌供离线复核。</p>@@VIDEO@@</section>
<section><h2>验证与边界</h2><p>521 份登记来源；原案板定位模块、地图、定位融合、路径与执行认证核心保持。14 项 Sim 6.2 兼容准入检查通过，原 case12 已准备；26 个 USD 图层、923 prim、缺失 0，原场景与材质保持。</p><p>水龙头中心仍是随视角变化的代表点。附近深度前缘没有盆体身份保证，可能混入邻近台面；新闭环须检查最终横向位置、正对程度与目标可见性。原实用／严格评分和旧失败记录保留，不把离线回放算成功。累计仍 87 次导航／20190 次 SAM，默认仍 v17。</p><details><summary>来源与凭证</summary><p><a href="../../candidates/rgbd-v4-target-centered-v26/README.md">候选说明</a> · <a href="engineering_01/engineering_gate.json">完整工程门</a> · <a href="observation_replay.json">逐帧观测回放</a> · <a href="implementation_validation.json">实现核验</a> · <a href="integration_validation.json">Sim 6.2 准入</a> · <a href="audit_tooling_attempts.json">保留的工具与夹具失败</a> · <a href="browser_validation.json">页面检查</a> · <a href="delivery_receipt.json">交付凭证</a></p></details></section></main></html>'''
values = dict(IMAGES=''.join(evidence), COMMITS=commit_rows, VIDEO=video)
doc = re.sub(r'@@([A-Z]+)@@', lambda m: values[m.group(1)], doc)
(OUT / 'index.html').write_text(doc)
(OUT / 'report_media.json').write_text(json.dumps(dict(passed=True,
    old_video_only=True, source_run=str(RUN.relative_to(ROOT)),
    original_video_tag_sha256=hashlib.sha256(old_tag.encode()).hexdigest(),
    original_html_sha256=sha(RUN / 'index.html'), raw_rgb_preserved=True,
    svg_overlays_not_new_inference=True, images=[1074, 1344],
    new_navigation_runs=0, model_calls=0), indent=2) + '\n')
print(json.dumps(dict(report=str(OUT / 'index.html'), bytes=len(doc.encode()))))
