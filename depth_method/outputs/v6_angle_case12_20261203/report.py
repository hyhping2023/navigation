"""Summarize the actual case12 fixed-height angle comparison."""
from pathlib import Path
import base64
import hashlib
from html import escape
import importlib.util
import json
import math

import numpy as np


out = Path(__file__).resolve().parent
base = out.with_name('v5_service_staging_20261119')
previous = json.loads((base / 'results.json').read_bytes())['run']
spec = importlib.util.spec_from_file_location('nav_metrics', out.with_name('v5_memory_return_20261119') / 'analyze.py')
metrics = importlib.util.module_from_spec(spec)
spec.loader.exec_module(metrics)
run, _, case = metrics.summarize(out)
assert run['goals'] == previous['goals']
for filename in ('setup_manifest.json', 'cases20_original.json', 'frozen_source_sha256.json', 'v5_binding.json'):
    assert (out/'trial'/filename).read_bytes() == (out.parent/'v5_finalization_20261119/prepared'/filename).read_bytes()
read = lambda path: json.loads(path.read_bytes())
isolated = read(out / 'trial/v6_isolation_audit.json')
assert isolated['passed']
source = read(out / 'trial/v6_asset_binding.json')
assets = out.parents[1] / 'assets/v6_pitch35'
assert all(hashlib.sha256((assets / name).read_bytes()).hexdigest() == digest for name,digest in source['files'].items())
assert hashlib.sha256((out / 'trial/scene_v5_preserved.usda').read_bytes()).hexdigest() == source['original_scene_sha256']
lease = read(case / 'native_lease_validation.json')
sensor = read(out / 'actual.validation.json')
video = (out / 'actual.webm').read_bytes()
tracked = sum(json.loads(line)['tracking']['tracked'] for line in (case / 'decisions.jsonl').open())
assert lease['passed'] and sensor['passed'] and run['frames'] == sensor['original_frames']
assert tracked == lease['source_frames']
assert sensor['video_sha256'] == hashlib.sha256(video).hexdigest()
max_error = 0.
for sequence, line in enumerate((case / 'camera_states_eval_only.jsonl').open()):
    row = json.loads(line)
    assert row['sequence'] == sequence and not row['policy_input']
    body = np.asarray(row['bodies']['/World/L1Air/DemoPhysics/Base'])
    for name, expected in [('RGB',29.),('Depth',35.)]:
        camera = np.asarray(row['cameras'][name]['matrix'])
        relative = camera @ np.linalg.inv(body)
        actual = math.degrees(math.atan2(relative[2, 2], -relative[2, 0]))
        max_error = max(max_error, abs(actual - expected))
assert sequence + 1 == run['frames'] and max_error < .03, max_error
document = dict(run=run, old_run=previous, scope='single native fixed 0.98 m camera angle comparison',
                max_capture_pitch_error_deg=max_error, assets=source, isolation=isolated, motion=lease)
(out / 'results.json').write_text(json.dumps(document, indent=2, ensure_ascii=False) + '\n')
names = {'board':'案板','sink':'洗手台'}
passes = sum(row['practical_success'] for row in run['legs'])
body = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>35° 深度相机 case12 闭环</title>',
        '<style>body{max-width:960px;margin:2rem auto;padding:0 1rem;font:16px/1.65 system-ui;color:#202c33}table{border-collapse:collapse}td,th{padding:.45rem;border-bottom:1px solid #dce4e7;text-align:left}video{width:100%}</style>',
        '<h1>35° 深度相机 case12 闭环</h1>',
        f'<p>Isaac Sim 6.2 RTX，0.98 米固定高度，深度下俯 35°，RGB 下俯 29°。使用验收 {passes}/3 段，耗时 {run["seconds"]:.1f} 仿真秒，接触 {run["contacts"]} 次。终态 <code>{escape(run["outcome"])}</code>。</p>',
        '<table><tr><th>相机</th><th>目标</th><th>该段耗时</th><th>使用验收</th></tr>']
for label, item in [('v5 深度 20°', previous), ('v6 深度 35°', run)]:
    for i, goal in enumerate(item['goals']):
        leg = next((r for r in item['legs'] if r['leg'] == i), None)
        duration = '—' if leg is None else f'{leg["duration_s"]:.1f} 秒'
        status = '未启动' if leg is None else '通过' if leg['practical_success'] else '未通过'
        body.append(f'<tr><td>{label}</td><td>{names[goal]}</td><td>{duration}</td><td>{status}</td></tr>')
body += ['</table>',
         '<p>两次使用同一起点和 v5final 导航栈。35° 使用单独的 USD 装配层、相机外参和对应角度的自遮挡深度模板。</p>',
         f'<p>逐帧相机相对底盘角度的最大偏差为 {max_error:.5f}°。{isolated["authored_material_bindings_unchanged"]} 项材质绑定逐项一致。<a href="results.json">逐段结果与审计</a> · <a href="../{base.name}/index.html">20° 基线完整闭环</a></p>',
         '<h2>闭环视频</h2><p>左侧 RGB，右侧为深度、已消费的 SAM 和近期、长期地图。960×360，5 fps。</p>',
         '<video controls playsinline preload="metadata" src="data:video/webm;base64,'+base64.b64encode(video).decode()+'"></video>',
         '</html>']
(out / 'index.html').write_text('\n'.join(body))
print(run['outcome'], passes, max_error)
