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
with (case / 'decisions.jsonl').open() as stream:
    decisions = [json.loads(line) for line in stream]
first_lost = next((d for d in decisions if not d['tracking']['tracked']), None)
receipts = [read(p) for p in (case / 'inference').glob('*.receipt.json')]
target_hits = sum(r['category'] == 'board' and r.get('targets', 0) > 0 for r in receipts)
first_fix = run['legs'][0]['current_fix_s']
diagnostics = dict(
    board_rgb_requests=sum(r['category'] == 'board' for r in receipts),
    board_requests_with_detection=target_hits,
    first_board_metric_fix_s=first_fix,
    first_tracking_rejection_s=None if first_lost is None else first_lost['observation_time_s'],
    first_tracking_rejection_reason=None if first_lost is None else first_lost['tracking']['reason'],
    tracking_rejections=sum(not d['tracking']['tracked'] for d in decisions),
)
isolated = read(out / 'trial/v6_isolation_audit.json')
assert isolated['passed']
source = read(out / 'trial/v6_asset_binding.json')
assets = out.parents[1] / 'assets/v6_shoulder35'
assert all(hashlib.sha256((assets / name).read_bytes()).hexdigest() == digest for name,digest in source['files'].items())
assert hashlib.sha256((out / 'trial/scene_v5_preserved.usda').read_bytes()).hexdigest() == source['original_scene_sha256']
lease = read(case / 'native_lease_validation.json')
sensor = read(out / 'actual.validation.json')
video = (out / 'actual.webm').read_bytes()
tracked = sum(d['tracking']['tracked'] for d in decisions)
assert lease['passed'] and sensor['passed'] and run['frames'] == sensor['original_frames']
assert tracked == lease['source_frames']
assert sensor['video_sha256'] == hashlib.sha256(video).hexdigest()
max_error = 0.
max_height_error = 0.
profile = read(assets / 'camera.json')
height = profile['mount_position_base_m'][2]
for sequence, line in enumerate((case / 'camera_states_eval_only.jsonl').open()):
    row = json.loads(line)
    assert row['sequence'] == sequence and not row['policy_input']
    body = np.asarray(row['bodies']['/World/L1Air/DemoPhysics/Base'])
    for name, expected in [('RGB',29.),('Depth',35.)]:
        camera = np.asarray(row['cameras'][name]['matrix'])
        relative = camera @ np.linalg.inv(body)
        actual = math.degrees(math.atan2(relative[2, 2], -relative[2, 0]))
        max_error = max(max_error, abs(actual - expected))
        max_height_error = max(max_height_error, abs(relative[3, 2] - height))
assert sequence + 1 == run['frames'] and max_error < .03 and max_height_error < .002, (max_error, max_height_error)
document = dict(run=run, old_run=previous, scope='native fixed-height case12 with V6 shoulder-aligned camera',
                max_capture_pitch_error_deg=max_error, max_capture_height_error_m=max_height_error,
                assets=source, isolation=isolated, motion=lease, diagnostics=diagnostics)
(out / 'results.json').write_text(json.dumps(document, indent=2, ensure_ascii=False) + '\n')
names = {'board':'案板','sink':'洗手台'}
passes = sum(row['practical_success'] for row in run['legs'])
body = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>35° 深度相机 case12 闭环</title>',
        '<style>body{max-width:960px;margin:2rem auto;padding:0 1rem;font:16px/1.65 system-ui;color:#202c33}table{border-collapse:collapse}td,th{padding:.45rem;border-bottom:1px solid #dce4e7;text-align:left}video{width:100%}</style>',
        '<h1>35° 深度相机 case12 闭环</h1>',
        f'<p>Isaac Sim 6.2 RTX，肩高 {height:.4f} 米固定高度，深度下俯 35°，RGB 下俯 29°。使用验收 {passes}/3 段，耗时 {run["seconds"]:.1f} 仿真秒，接触 {run["contacts"]} 次。终态 <code>{escape(run["outcome"])}</code>。</p>',
        '<table><tr><th>相机</th><th>目标</th><th>该段耗时</th><th>使用验收</th></tr>']
old_mount = out.with_name('v6_angle_case12_20261203')
comparisons = [('v5 深度 20°', previous)]
if (old_mount / 'results.json').is_file():
    comparisons.append(('v6 深度 35°，0.98 米', read(old_mount / 'results.json')['run']))
comparisons.append(('v6 深度 35°，肩高', run))
for label, item in comparisons:
    for i, goal in enumerate(item['goals']):
        leg = next((r for r in item['legs'] if r['leg'] == i), None)
        duration = '—' if leg is None else f'{leg["duration_s"]:.1f} 秒'
        status = '未启动' if leg is None else '通过' if leg['practical_success'] else '未通过'
        body.append(f'<tr><td>{label}</td><td>{names[goal]}</td><td>{duration}</td><td>{status}</td></tr>')
body += ['</table>',
         '<p>两次使用同一起点和 v5final 导航栈。35° 肩高版使用单独的 USD 装配层、相机外参和对应高度的自遮挡深度模板。</p>',
         f'<p>逐帧相机相对底盘角度的最大偏差为 {max_error:.5f}°，光心高度最大偏差为 {max_height_error*1000:.3f} 毫米。{isolated["authored_material_bindings_unchanged"]} 项材质绑定逐项一致。<a href="results.json">逐段结果与审计</a> · <a href="../{base.name}/index.html">20° 基线完整闭环</a> · <a href="../{old_mount.name}/index.html">0.98 米的 35° 对照</a> · <a href="lift_range/lift_validation.json">独立升降记录</a></p>',
         '<h2>闭环视频</h2><p>左侧 RGB，右侧为深度、已消费的 SAM 和近期、长期地图。960×360，5 fps。</p>',
         '<video controls playsinline preload="metadata" src="data:video/webm;base64,'+base64.b64encode(video).decode()+'"></video>',
         '</html>']
summary = [f'案板 RGB 请求 {diagnostics["board_rgb_requests"]} 次，检出 {target_hits} 次。']
if first_fix is not None:
    summary.append(f'首次案板三维确认发生在 {first_fix:.1f} 仿真秒。')
if first_lost is not None:
    summary.append(f'首次定位拒绝发生在 {diagnostics["first_tracking_rejection_s"]:.1f} 秒。')
body.insert(-3, '<p>' + ''.join(summary) + '</p>')
(out / 'index.html').write_text('\n'.join(body))
print(run['outcome'], passes, max_error)
