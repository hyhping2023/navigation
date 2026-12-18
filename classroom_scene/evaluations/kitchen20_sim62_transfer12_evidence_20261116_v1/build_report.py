"""Build a self-contained evidence report from a finished run; no policy execution."""
from __future__ import annotations

import base64
import collections
import hashlib
import html
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
EVAL = OUT.parent / 'kitchen20_sim62_transfer12_20261116_v2'
CASE = EVAL / 'runs/kitchen20_12'
SNAP = CASE / 'source_snapshot'
ANALYSIS = EVAL / 'stop_reason_analysis_20261116'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative(path):
    return str(path.relative_to(ROOT))


def data_uri(path):
    mime = 'video/webm' if path.suffix == '.webm' else 'image/png'
    return f'data:{mime};base64,' + base64.b64encode(path.read_bytes()).decode()


def png_uri(array):
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode()


rows = [json.loads(line) for line in (CASE / 'decisions.jsonl').open()]
evidence = read(ANALYSIS / 'evidence.json')
manifest_path = ROOT / 'depth_method/candidates/rgbd-v4-target-centered-v17/source_sha256.json'
manifest = read(manifest_path)
assert len(manifest) == 485
assert all(sha(SNAP / name) == digest for name, digest in manifest.items())

# Snapshot the original run, previous reports, task/map registration and all admitted policy files.
protected = [EVAL / n for n in [
    'index.html', 'delivery_receipt.json', 'v4_task_scores.json', 'verification.json',
    'v4_execution_validation.json', 'robot_visual_validation.json', 'continuous_transfer_validation.json',
    'alignment_validation.json', 'media_validation.json', 'browser_validation.json',
    'publication_validation.json', 'run_metrics.json', 'policy_diagnosis.json',
]] + [CASE / n for n in ['result.json', 'decisions.jsonl', 'derived_config.json', 'run_config.json',
                          'admission_receipt.json', 'source_archive_receipt.json']]
protected += [ANALYSIS / 'evidence.json', ANALYSIS / 'probe.py', manifest_path]
protected += [ROOT / n for n in ['classroom_scene/current_evaluation.json',
                                'classroom_scene/scene_manifest.json', 'depth_method/v4_final_selection.json']]
protected += [ROOT / name for name in read(EVAL / 'previous_results_sha256.json')]
protected += [ROOT / name for name in read(EVAL / 'protected_before.json')]
protected = sorted(set(protected))
assert all(p.is_file() for p in protected)
before = {relative(p): sha(p) for p in protected}
for path, digest in evidence['original_artifacts_sha256'].items():
    # Earlier analysis used absolute paths in the same local filesystem.
    assert sha(Path(path)) == digest

probes = evidence['complete_view_probes']
by_sequence = {p['sequence']: p for p in probes}
assert len(probes) == 16
reject_counts = collections.Counter(p['actual_runtime_association']['reason'] for p in probes)
assert reject_counts == {'no_same_instance_metric_measurement': 14, 'target_measurement_jump': 2}
assert all(p['association'] == p['actual_runtime_association'] for p in probes)
assert all(not p['original_tracker_accepted'] for p in probes)

selected_sequences = [804] + [p['sequence'] for p in probes] + [1574]
frames = {}
frame_checks = []
for seq in selected_sequences:
    rgb = CASE / f'rgb/{seq:06d}.png'
    depth = CASE / f'depth_f32/{seq:06d}.npy'
    response = CASE / f'inference/{seq:06d}.response.npz'
    receipt = read(CASE / f'inference/{seq:06d}.receipt.json')
    with np.load(response) as pack:
        assert len(pack['masks']) == 1, 'Explicitly review multi-instance masks before display'
        mask = pack['masks'][0].astype(bool)
        score = float(pack['scores'][0])
    y, x = np.nonzero(mask)
    bounds = [int(x.min()), int(y.min()), int(x.max()), int(y.max())]
    horizontal_complete = bool(x.min() > 0 and x.max() < mask.shape[1] - 1)
    assert Image.open(rgb).size == (1280, 720) and mask.shape == (720, 1280)
    assert receipt['sequence'] == seq and abs(receipt['time_s'] - rows[seq]['observation_time_s']) < 1e-8
    if seq in by_sequence:
        p = by_sequence[seq]
        assert bounds == p['bounds'] and len(x) == p['pixels'] and horizontal_complete
        assert abs(score - p['score']) < 1e-8
    else:
        p = None
    overlay = np.zeros((*mask.shape, 4), dtype=np.uint8)
    overlay[mask] = [34, 211, 181, 94]
    overlay_img = Image.fromarray(overlay)
    draw = ImageDraw.Draw(overlay_img)
    draw.rectangle(bounds, outline=(254, 199, 87, 255), width=3)
    if not horizontal_complete:
        draw.line((0, bounds[1], 0, bounds[3]), fill=(255, 88, 102, 255), width=12)
    buffer = io.BytesIO()
    overlay_img.save(buffer, format='PNG')
    d = np.load(depth)
    valid = np.isfinite(d) & (d > 0)
    u = np.clip((d - .2) / 3.8, 0, 1)
    u[~valid] = 0
    stops = np.array([[23, 42, 89], [21, 116, 162], [24, 185, 161], [240, 222, 112], [245, 116, 82]])
    rgb_depth = np.stack([np.interp(u, np.linspace(0, 1, 5), stops[:, k]) for k in range(3)], -1).astype(np.uint8)
    rgb_depth[~valid] = [11, 16, 24]
    # Inner rejections are stored in subsequent decisions after asynchronous semantic completion.
    assoc = next((r['v4']['target_track']['association'] for r in rows[seq:seq + 12]
                  if r['v4']['target_track']['association'].get('sequence') == seq), None)
    inner = next((q for r in rows[seq:seq + 12] for q in r['v4']['target_track']['rejections']
                  if q['sequence'] == seq and q['reason'] == 'different_instance'), None)
    if p and p['distance_from_first_reference_m'] > .4:
        assert inner and abs(inner['distance_m'] - p['distance_from_first_reference_m']) < 1e-10
    frames[str(seq)] = dict(
        sequence=seq, time=receipt['time_s'], score=score, bounds=bounds, pixels=len(x),
        horizontal_complete=horizontal_complete,
        rgb=data_uri(rgb), mask='data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode(),
        depth=png_uri(rgb_depth), rgb_path=relative(rgb), rgb_sha256=sha(rgb),
        depth_path=relative(depth), depth_sha256=sha(depth), mask_path=relative(response),
        mask_sha256=sha(response), association=assoc, inner_rejection=inner,
        probe=p, applied_vw=rows[seq]['receiver_applied_vw'],
        status=rows[seq]['status'], observation_state=rows[seq]['v4']['stage2_orientation'])
    frame_checks.append(dict(sequence=seq, time_s=receipt['time_s'], rgb_original_bytes_embedded=True,
        mask_from_same_frame_response=True, depth_from_same_frame=True, bounds=bounds,
        horizontal_complete=horizontal_complete, actual_association=assoc,
        inner_rejection=inner, rgb_sha256=sha(rgb), response_sha256=sha(response), depth_sha256=sha(depth)))

sink_rows = [r for r in rows if r['goal_category'] == 'sink']
after_stop = [r for r in rows if r['observation_time_s'] >= 122.8]
assert not any(r['receiver_applied_vw'][0] > 1e-9 for r in after_stop)
assert all(r['v4']['target_track']['source_time_s'] == 80.4 for r in sink_rows if r['v4']['target_track'].get('source_time_s') is not None)
assert all(r['v4']['target_track']['region_updates'] == 0 for r in sink_rows)
edge_rows = [r for r in sink_rows if r['observation_time_s'] >= 80.8]
assert all(r['v4']['workarea_edge']['time_s'] == 80.8 for r in edge_rows)
plan_rows = [r for r in sink_rows if r['v4']['formal_staging_region'] is not None]
assert all(r['v4']['formal_staging_region']['plan_id'] == 1 for r in plan_rows)
assert all(r['v4']['formal_staging_region']['committed_s'] == 80.5 for r in plan_rows)
assert {r['v4']['recovery'].get('attempt') for r in sink_rows} >= {1, 2, 3}
timeline = []
for r in sink_rows:
    v = r['v4']; track = v['target_track']; edge = v['workarea_edge']
    timeline.append(dict(t=r['observation_time_s'], seq=r['observation_sequence'], status=r['status'],
        stage=r['stage'], applied=r['receiver_applied_vw'], pose=r['estimated_pose_se2'],
        reference=track.get('source_time_s'), region_updates=track['region_updates'],
        edge_reference=edge.get('time_s'), recovery=v['recovery'].get('attempt', 0),
        observe_since=(v['stage2_orientation'] or {}).get('observe_since_s')))

events = [
    (59.0, '案板到达', '源案板确认完成；整例尚未完成。'),
    (59.1, '开始转移', '连续交接原定位、地图与深度历史，没有传送。'),
    (80.4, '裁切参考被接受', '横向不完整的洗手架掩码成为唯一接受的目标几何源。'),
    (80.5, '正式观察位提交', 'plan_id=1；完整视图预测 unavailable / no_complete_extent。'),
    (80.8, '前缘锁定', '2 次确认，之后保留首个地图前缘。'),
    (97.2, '到达首观察位', '转向前缘参考；105.7 秒开始停稳观察。'),
    (108.7, '恢复 1：侧移补看', '切向 −0.24 m、外扩 +0.10 m，确实执行了换位。'),
    (122.8, '到达新观察位', '此后没有正向线速度指令，仍有旋转与停稳。'),
    (140.4, '停稳完整观测被拒', 'v=0、ω=0；新测量与旧参考相差 47.15 cm。'),
    (143.8, '恢复 2：有界重观测', '目标转角 0.22 rad；未改变旧目标源与前缘参考。'),
    (150.3, '恢复 3：有界重观测', '再次调整朝向，目标几何仍来自 80.4 秒。'),
    (157.6, '恢复预算耗尽', 'v4_recovery_budget_exhausted；整例未完成。'),
]

source_spans = [
    ('first_accept', 'target.py', 94, 119, '首次接受：裁切拦截只在已有 previous 时执行'),
    ('region', 'task_region.py', 76, 104, '持久区域：首次接受就建立 region；失败不更新区域'),
    ('entry', 'operable.py', 108, 117, '进场条件：需要停稳观察后采到的完整横向中心'),
    ('association', 'target.py', 94, 103, '40 cm 实例关联先执行；拒绝后没有候选进入后续逻辑'),
    ('consensus', 'task_region.py', 36, 58, '停稳一致性更新：仍要求 separation ≤ 40 cm'),
    ('edge', 'edge_reference.py', 74, 81, '前缘参考：达到两次确认后保留首次参考'),
    ('orientation', 'operable.py', 91, 107, '到观察位后，优先对正已有前缘的 yaw'),
    ('timeout', 'operable.py', 140, 155, '观察超时：补看、外扩或进入恢复'),
    ('budget', 'recovery.py', 18, 26, '恢复次数达到 maximum_recoveries 后结束'),
    ('view_extent', 'staging_plan.py', 12, 40, '缺少完整横向范围时，返回 no_complete_extent'),
]
code = {}
for key, name, lo, hi, title in source_spans:
    path = SNAP / 'depth_method/rgbd_v4' / name
    lines = path.read_text().splitlines()
    code[key] = dict(title=title, file=name, start=lo, end=hi, path=relative(path),
        sha256=sha(path), text='\n'.join(f'{n:3}  {lines[n-1]}' for n in range(lo, min(hi, len(lines)) + 1)))

video_path = EVAL / 'videos/kitchen20_12_isaacsim_rtx/right_panel_960x360_5fps.webm'
alignment = read(video_path.parent / 'frame_alignment.json')['frames']
assert len(alignment) == 789 and all(a['all_diagnostics_not_from_future'] for a in alignment)
configuration = read(CASE / 'derived_config.json')
op = configuration['development']['stage2_navigation']['operable']
assert op['maximum_recoveries'] == 3

payload = dict(frames=frames, complete=[p['sequence'] for p in probes], timeline=timeline,
    events=[dict(t=t, title=title, text=text) for t, title, text in events], code=code,
    logs={str(i): dict(time=rows[i]['observation_time_s'], status=rows[i]['status'],
        applied_vw=rows[i]['receiver_applied_vw'], target_track=rows[i]['v4']['target_track'],
        live_target=rows[i]['v4']['live_target'], workarea_edge=rows[i]['v4']['workarea_edge'],
        formal_staging_region=rows[i]['v4']['formal_staging_region'],
        observation_waypoint=rows[i]['v4']['observation_waypoint'],
        stage2_orientation=rows[i]['v4']['stage2_orientation'], recovery=rows[i]['v4']['recovery'])
        for i in [805, 808, 1087, 1228, 1404, 1438, 1503, 1576]},
    video_alignment=[dict(video=a['video_time_s'], source=a['source_time_s'], seq=a['sequence']) for a in alignment],
    provenance=dict(case='kitchen20_12', scene_revision='sink-facing-arrival-20261116',
        frozen_policy='rgbd-v4final / dev-v17', original_navigation_frames=1577,
        original_SAM_calls=316, new_navigation_runs=0, new_model_calls=0,
        cumulative_navigation_runs=80, cumulative_SAM_calls=18701,
        video_sha256=sha(video_path), code_is_original_archived_policy=True,
        original_artifacts_sha256=before, frozen_source_files_verified=485,
        analysis_path=relative(ANALYSIS / 'evidence.json'),
        source_snapshot_created_after_navigation=True,
        source_snapshot_all_bytes_match_pre_execution_admission=True))


def escape_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')


template = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>洗手架为何近在眼前却不前进｜三项判断的原始证据</title>
<style>
:root{--bg:#f4f6f8;--paper:#fff;--ink:#162a3b;--muted:#586b7b;--line:#dce4eb;--teal:#087f79;--red:#bc3c4c;--amber:#a36a0a;--blue:#3168ab;--radius:16px}
*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:80px}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.75 system-ui,-apple-system,"Noto Sans CJK SC","Microsoft YaHei",sans-serif}a{color:var(--teal);text-underline-offset:3px}button,input,select{font:inherit}button,select{cursor:pointer}button{border:1px solid var(--line);border-radius:8px;background:white;color:var(--ink);padding:7px 12px;transition:background .15s}button:hover,button.active{background:#e4f4f0;border-color:#5ab4a7;color:#065e5a}button:focus-visible,a:focus-visible,input:focus-visible,select:focus-visible{outline:3px solid #e5ad35;outline-offset:3px}button.primary{background:var(--teal);color:white;border-color:var(--teal)}main{max-width:1260px;margin:auto;padding:36px 30px 72px}header{background:#132b3b;color:#eef5fa;padding:48px 0 35px}header .wrap{max-width:1260px;padding:0 30px;margin:auto}.eyebrow{font-size:12px;font-weight:700;letter-spacing:.12em;color:#8fd7cd}h1{font-size:clamp(27px,4vw,42px);line-height:1.3;letter-spacing:-.025em;margin:12px 0 16px;max-width:950px}header p{color:#cbd9e2;max-width:950px;margin:8px 0}.tags{display:flex;gap:8px;flex-wrap:wrap;margin-top:22px}.tag{font-size:12px;border:1px solid #466172;border-radius:20px;padding:3px 11px;color:#d6e7ee}.tag.green{color:#9de5cc;border-color:#477a70}.nav{position:sticky;top:0;z-index:10;background:rgba(255,255,255,.97);border-bottom:1px solid var(--line)}.nav>div{max-width:1260px;padding:12px 30px;margin:auto;display:flex;gap:24px;flex-wrap:wrap}.nav a{color:#365165;text-decoration:none;font-size:14px;font-weight:650}.nav a:hover{color:var(--teal)}section{margin-bottom:36px;scroll-margin-top:94px}h2{font-size:25px;line-height:1.4;margin:0 0 12px;letter-spacing:-.02em}h3{font-size:17px;margin:0 0 8px}.lead{font-size:17px;max-width:1000px;margin-top:0}.muted,.note{color:var(--muted)}.note{font-size:13px}.card{background:var(--paper);border:1px solid var(--line);border-radius:var(--radius);padding:24px;min-width:0}.grid2{display:grid;grid-template-columns:1fr 1fr;gap:20px}.grid3{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}.summary{border-top:4px solid var(--teal)}.summary:nth-child(2){border-top-color:var(--red)}.summary:nth-child(3){border-top-color:var(--amber)}.summary a{font-weight:700;text-decoration:none}.summary p{margin:8px 0 0;font-size:14px}.num{font-size:12px;font-weight:750;letter-spacing:.12em;color:var(--muted);margin-bottom:9px}.metric-row{display:flex;gap:24px;flex-wrap:wrap;margin:20px 0 0}.metric strong{font-size:27px;line-height:1.3;display:block}.metric span{font-size:12px;color:var(--muted)}.result{color:var(--red)}.ok{color:var(--teal)}.callout{border-left:4px solid var(--teal);background:#eaf5f2;padding:14px 18px;border-radius:0 10px 10px 0;margin:18px 0}.callout.warn{border-color:#b47e19;background:#fff6e5}.callout.bad{border-color:var(--red);background:#fbeff0}.callout p{margin:0}.section-label{display:block;color:var(--teal);font-weight:750;font-size:12px;letter-spacing:.14em;margin-bottom:8px}.toolbar{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin:12px 0}.toolbar label{font-size:13px;color:var(--muted)}figure{margin:0;min-width:0}.figure-title{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:10px;font-weight:700}.badge{display:inline-block;font-size:11px;line-height:1.5;white-space:nowrap;padding:3px 8px;border-radius:5px;background:#edf3f7;color:#456174;font-weight:650}.badge.bad{color:var(--red);background:#fbe9ec}.badge.good{color:var(--teal);background:#e0f2ed}.image-wrap{position:relative;border-radius:9px;overflow:hidden;background:#152638;aspect-ratio:16/9}.image-wrap img{display:block;width:100%;height:auto}.image-wrap .mask{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}.image-wrap .mask[hidden]{display:none}.image-wrap .stamp{position:absolute;left:9px;top:9px;background:rgba(9,22,32,.84);color:white;border-radius:5px;font-size:12px;padding:2px 8px;pointer-events:none}figcaption{font-size:13px;color:var(--muted);margin-top:9px}.kv{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.3fr);font-size:13px;gap:4px 12px;margin:14px 0 0}.kv dt{color:var(--muted)}.kv dd{margin:0;font-family:ui-monospace,monospace;overflow-wrap:anywhere}.kv dd.text{font-family:inherit}details{border-top:1px solid var(--line);margin-top:16px;padding-top:12px}summary{cursor:pointer;font-weight:650;font-size:14px}pre{font:12px/1.7 ui-monospace,SFMono-Regular,Consolas,monospace;white-space:pre-wrap;overflow-wrap:anywhere;background:#eff3f6;padding:16px;border-radius:9px;margin:12px 0 0;max-height:430px;overflow:auto}code{font: .9em ui-monospace,SFMono-Regular,Consolas,monospace;overflow-wrap:anywhere}p{margin:9px 0 14px}.chain{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin:18px 0}.chain>div{background:#edf3f6;border:1px solid #dae5eb;border-radius:10px;padding:15px;font-size:13px}.chain b{display:block;margin-bottom:5px}.viewer-grid{display:grid;grid-template-columns:minmax(0,2.2fr) minmax(240px,1fr);gap:20px}.viewer-grid .depth{width:140px;height:140px;border-radius:7px;display:block;object-fit:contain;background:#14202f}.viewer-grid aside p{font-size:13px}.view-controls{display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:12px}select{border:1px solid var(--line);background:#fff;border-radius:8px;padding:7px 10px;max-width:100%;color:var(--ink)}.trace-steps{display:grid;gap:6px;margin-top:12px}.trace-steps div{padding:9px 12px;background:#f1f5f7;border-radius:7px;font-size:13px}.trace-steps div.reject{border-left:3px solid var(--red);background:#fbeff0}.chart{display:block;width:100%;height:auto;overflow:visible}.chart-box{background:#fff;border:1px solid var(--line);border-radius:12px;padding:14px;margin-top:16px;min-width:0}.chart text{font:12px system-ui,sans-serif;fill:#526779}.chart .axis{stroke:#dce4eb;stroke-width:1}.chart [data-point]{cursor:pointer}.chart [data-point]:hover{stroke:#102d41;stroke-width:3}.chart .selected{stroke:#102d41;stroke-width:3}.legend{display:flex;gap:15px;flex-wrap:wrap;font-size:12px;color:var(--muted);margin-bottom:6px}.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:5px}.table-wrap{overflow:auto;border:1px solid var(--line);border-radius:10px;max-height:520px;margin-top:15px}table{border-collapse:collapse;width:100%;font-size:13px;min-width:650px}th,td{padding:9px 12px;border-bottom:1px solid var(--line);text-align:left}th{position:sticky;top:0;background:#eaf0f4;font-weight:650;white-space:nowrap}td small{display:block;color:var(--muted)}tr[data-seq]{cursor:pointer}tr[data-seq]:hover,tr.selected-row{background:#eaf5f2}td button{padding:2px 7px;font-size:12px}video{width:100%;height:auto;border-radius:10px;background:#101e2b;display:block}.video-status{padding:12px 14px;background:#eff4f6;border-radius:9px;font-size:13px;overflow-wrap:anywhere;margin-top:10px}.event-buttons{display:flex;flex-wrap:wrap;gap:7px;margin-top:14px}.event-buttons button{font-size:12px}.scrub{width:100%;accent-color:var(--teal)}.snapshot{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin:12px 0}.snapshot>div{padding:12px;background:#edf3f6;border-radius:8px;font-size:12px;color:var(--muted)}.snapshot b{display:block;font-size:17px;color:var(--ink);font-weight:700}.event-list{display:grid;gap:0;margin-top:15px}.event-list button{display:grid;grid-template-columns:75px 1fr;gap:12px;border:0;border-bottom:1px solid var(--line);border-radius:0;text-align:left;padding:12px 4px;background:none}.event-list button:last-child{border-bottom:0}.event-list button.active{background:#eaf5f2}.event-list time{color:var(--teal);font-weight:750}.event-list strong{display:block;font-size:14px}.event-list small{color:var(--muted)}.source-list{font-size:13px}.source-list p{margin:10px 0}.file-link{font-family:ui-monospace,monospace;font-size:12px;overflow-wrap:anywhere}.footer{border-top:1px solid var(--line);padding-top:20px;color:var(--muted);font-size:12px}.hash{font:11px ui-monospace,monospace;overflow-wrap:anywhere}.download{display:inline-block;font-size:13px;margin-right:16px}.sticky-note{font-size:12px;color:var(--muted);margin:0}dialog{border:0;border-radius:12px;max-width:96vw;padding:15px;background:#fff}dialog::backdrop{background:#071a2bd9}dialog img{display:block;max-width:90vw;max-height:80vh}dialog .toolbar{justify-content:space-between}.zoom-button{font-size:12px;padding:3px 8px}.divider{height:1px;background:var(--line);margin:24px 0}svg .cursor-line{stroke:#162a3b;stroke-width:1.5;stroke-dasharray:4 3}#live-log{max-height:330px}#full-log{max-height:360px}
@media(max-width:850px){main{padding:25px 18px 50px}header .wrap{padding:0 20px}header{padding:34px 0 26px}.nav>div{padding:11px 18px;gap:10px 18px}.nav a{font-size:12px}.grid3,.chain{grid-template-columns:1fr}.grid2{grid-template-columns:1fr}.viewer-grid{grid-template-columns:1fr}.viewer-grid aside{display:grid;grid-template-columns:140px 1fr;gap:15px}.card{padding:18px}.snapshot{grid-template-columns:repeat(2,1fr)}h2{font-size:22px}.metric-row{gap:20px}.legend{gap:9px}.chart-box{padding:7px}.kv{grid-template-columns:1fr 1fr}.event-list button{grid-template-columns:60px 1fr}}
@media(prefers-reduced-motion:reduce){html{scroll-behavior:auto}button{transition:none}}
.viewer-grid aside,.viewer-grid aside>div{min-width:0;overflow-wrap:anywhere}
@media(max-width:850px){.viewer-grid{grid-template-columns:minmax(0,1fr)}.viewer-grid aside{grid-template-columns:120px minmax(0,1fr)}.viewer-grid .depth{width:120px;height:120px}.chart-box{overflow-x:auto}.chart-box .chart{min-width:720px}.chart-box:after{content:'图表可左右滑动';display:block;color:var(--muted);font-size:11px;margin:5px 3px}.view-controls .toolbar{gap:6px}.view-controls select{font-size:14px}}
@media print{.nav,.toolbar,.event-buttons,video{display:none}body{background:white}.card{break-inside:avoid}header{-webkit-print-color-adjust:exact;print-color-adjust:exact}details{display:block}}
</style></head><body>
<header><div class="wrap"><div class="eyebrow">KITCHEN20_12 · ORIGINAL RUN EVIDENCE · 2026.11.16</div>
<h1>洗手架近在眼前，<br>为什么机器人还是不前进？</h1>
<p>原始画面已经出现完整目标，但控制器没有采用这次新测量。三个问题串成一条阻塞链：<strong>裁切参考过早建立 → 完整新观测持续被拒 → 恢复动作仍沿用旧参考。</strong></p>
<div class="tags"><span class="tag">案板 → 洗手架 · 修正场景</span><span class="tag">WFOV 512² · RTX · Sim 6.2</span><span class="tag">rgbd-v4final / dev-v17</span><span class="tag green">原运行取证 · 新增导航 0 · 模型调用 0</span></div>
</div></header>
<nav class="nav" aria-label="报告导航"><div><a href="#overview">判断总览</a><a href="#issue1">① 裁切参考</a><a href="#issue2">② 观测拒绝</a><a href="#issue3">③ 恢复循环</a><a href="#replay">完整录像</a><a href="#sources">来源与边界</a></div></nav>
<main>
<section id="overview"><div class="grid3">
<article class="card summary"><div class="num">问题 01 / 初始化与进场条件不一致</div><a href="#issue1">不完整的画面建立了目标参考</a><p>80.4 秒的掩码贴左边界，仅覆盖图像 x=0～159。它被接受并用于规划；进场却需要新的完整横向中心。</p></article>
<article class="card summary"><div class="num">问题 02 / 旧参考挡住新观测</div><a href="#issue2">16 次完整观测，接受 0 次</a><p>14 次被 40 cm 实例关联门拒绝，另 2 次被 25 cm 中心跳变门拒绝，区域更新始终为 0。</p></article>
<article class="card summary"><div class="num">问题 03 / 恢复未解除参考阻塞</div><a href="#issue3">调整了视角，没有刷新参考</a><p>侧移补看与两次有界重观测后，目标仍来自 80.4 秒；157.6 秒耗尽三次恢复预算。</p></article>
</div><div class="metric-row"><div class="metric"><strong>59.0 s</strong><span>案板已确认到达</span></div><div class="metric"><strong class="result">157.6 s</strong><span>洗手架未完成 · 恢复预算耗尽</span></div><div class="metric"><strong>1,577 / 316</strong><span>原运行观测帧 / SAM 调用</span></div><div class="metric"><strong>0</strong><span>原运行障碍接触</span></div></div>
<div class="callout"><p><strong>已确认的是观测更新与进场条件的阻塞机制。</strong>这不是“看不见洗手架”的证据，也不能据此断言任意向前动作都安全；修正后能否完成整条导航，尚未验证。</p></div></section>

<section id="issue1" class="card"><span class="section-label">01 / 原图与接受记录</span><h2>首次接受的目标，其实在画面外侧</h2>
<p class="lead">80.4 秒只有洗手架的一小部分进入 RGB 左侧。系统把这次裁切测量作为目标参考，80.5 秒就提交正式观察位，而完整视图预测尚不可用。</p>
<div class="toolbar"><button id="global-mask" class="active" aria-pressed="true">隐藏 SAM 掩码</button><span class="note">青色：原始 SAM 掩码；黄框：实际边界；红线：触碰图像边界。底图始终是原始 PNG。</span></div>
<div class="grid2"><figure><div class="figure-title"><span>80.4 s · 首次参考</span><span class="badge bad">裁切，但被接受</span></div><div class="image-wrap" data-frame="804"><img class="raw" alt="80.4 秒原始 RGB，洗手架位于图像左边界"><img class="mask" alt="80.4 秒同帧 SAM 掩码"><span class="stamp">#804 / 原始 RGB 1280 × 720</span></div><figcaption>掩码边界 [0, 239, 159, 645]；x=0，左侧被截断。只表示横向不完整，不是完整三维形状判定。</figcaption><dl class="kv"><dt>SAM score</dt><dd>0.552455</dd><dt>horizontal_complete</dt><dd class="result">false</dd><dt>accepted / depth_points</dt><dd>true / 544</dd><dt>目标源</dt><dd>source_sequence=804</dd></dl><button class="zoom-button" data-zoom="804">放大原图</button></figure>
<figure><div class="figure-title"><span>140.4 s · 停稳后补看</span><span class="badge good">横向完整</span></div><div class="image-wrap" data-frame="1404"><img class="raw" alt="140.4 秒原始 RGB，洗手架水槽横向完整进入画面"><img class="mask" alt="140.4 秒同帧 SAM 掩码"><span class="stamp">#1404 / 原始 RGB 1280 × 720</span></div><figcaption>掩码边界 [108, 375, 882, 568]；两侧均不触边，且 v=0、ω=0。原运行仍拒绝该次测量。</figcaption><dl class="kv"><dt>SAM score</dt><dd>0.637162</dd><dt>horizontal_complete</dt><dd class="ok">true</dd><dt>新测量距旧参考</dt><dd class="result">47.1547 cm &gt; 40 cm</dd><dt>原运行判定</dt><dd>different_instance</dd></dl><button class="zoom-button" data-zoom="1404">放大原图</button></figure></div>
<div class="chain"><div><b>① 首次参考准入</b>裁切拦截带有 <code>previous is not None</code> 条件；首次没有旧参考，因此能被接受。</div><div><b>② 规划随即提交</b><code>plan_id=1</code>，提交于 80.5 s；<code>view_prediction.available=false</code>，原因 <code>no_complete_extent</code>。</div><div><b>③ 进场要求更严格</b><code>require_fresh_horizontal_center=true</code>；要有停稳观察之后的完整横向中心，才能移交进场。</div></div>
<div class="callout warn"><p><strong>问题在两个阶段采用的证据要求不一致。</strong>首次参考可以来自裁切视图，后续进场却依赖完整新观测；后者又被旧参考限制，形成阻塞。</p></div>
<details><summary>查看 80.5 秒原运行字段</summary><pre id="initial-log"></pre></details>
<div data-code="first_accept"></div><div data-code="entry"></div><div data-code="region"></div><div data-code="view_extent"></div>
</section>

<section id="issue2" class="card"><span class="section-label">02 / 全量完整观测与离线重算</span><h2>新观测已经完整，却被旧参考判成不一致</h2>
<p class="lead">洗手架阶段 197 次 SAM 请求中有 65 次阳性，包含 16 次横向完整掩码。16 次均未被原跟踪器接受，离线复算与原运行拒绝原因逐次一致。</p>
<div class="metric-row"><div class="metric"><strong>16</strong><span>横向完整观测</span></div><div class="metric"><strong class="result">14 + 2</strong><span>实例关联拒绝 + 中心跳变拒绝</span></div><div class="metric"><strong class="result">0</strong><span>完整观测接受 / 区域更新</span></div></div>
<div class="chart-box"><div class="legend"><span><i class="dot" style="background:#bc3c4c"></i>40 cm 关联门拒绝</span><span><i class="dot" style="background:#c28c29"></i>25 cm 跳变门拒绝</span><span>点击圆点或表格，逐帧查看原图与日志</span></div><svg id="distance-chart" class="chart" viewBox="0 0 1080 285" role="img" aria-label="16 次完整观测与旧参考的距离，全部超过25厘米，14次超过40厘米"></svg></div>
<div class="divider"></div><div class="view-controls"><div class="toolbar" style="margin:0"><label for="frame-select">完整观测</label><select id="frame-select"></select><button id="prev-frame" aria-label="上一帧">←</button><button id="next-frame" aria-label="下一帧">→</button></div><button id="frame-seek">在录像中查看此刻</button></div>
<div class="viewer-grid"><figure><div class="image-wrap" id="selected-image"><img id="selected-rgb" class="raw" alt="选中时刻的原始 RGB"><img id="selected-mask" class="mask" alt="选中时刻的同帧 SAM 掩码"><span class="stamp" id="frame-stamp"></span></div><figcaption id="frame-caption"></figcaption><div class="toolbar"><button id="selected-mask-toggle" class="active" aria-pressed="true">隐藏此帧掩码</button><button id="selected-zoom">放大原图</button></div></figure>
<aside><div><img class="depth" id="selected-depth" alt="选中时刻原始 WFOV 深度的伪彩色展示"><p class="note">同帧 WFOV 深度 512²<br>固定色标 0.2～4.0 m；深蓝近、橙红远，黑色无效。深度视场与 RGB 不同，此图未做像素对齐。</p></div><div><h3 id="frame-title">140.4 s</h3><div id="frame-metrics"></div><div id="trace-steps" class="trace-steps"></div></div></aside></div>
<div class="callout bad"><p><strong>以 140.4 秒为例：</strong>机器人已于 140.1 秒开始停稳观察。这次掩码横向完整，但离线单帧新测量距原参考 47.15 cm。原运行先在 40 cm 关联门处拒绝它，后续“停稳、多帧一致后更新”的逻辑根本没有机会处理这次测量。</p></div>
<p class="note">“新测量”由保存的同帧 RGB-D / SAM、原估计位姿与图优化状态，调用冻结测量代码离线重算；没有调用模型，没有修改阈值，也没有使用真实位姿。它是被原运行拒绝的候选，不是已证明正确的真值。仅凭这份记录，不能把 47 cm 差异全部归因于裁切或定位。</p>
<details><summary>当前帧：原运行拒绝记录、离线复算与数据来源</summary><pre id="full-log"></pre></details>
<details><summary>展开全部 16 次完整观测（点击某行切换原图）</summary><div class="table-wrap"><table id="probe-table"><thead><tr><th>仿真时间 / 帧</th><th>掩码 x 范围</th><th>离旧参考</th><th>实际 v / ω</th><th>原运行拒绝原因</th><th>复算</th></tr></thead><tbody></tbody></table></div></details>
<div data-code="association"></div><div data-code="consensus"></div>
</section>

<section id="issue3" class="card"><span class="section-label">03 / 原指令与恢复过程</span><h2>恢复有动作，但没有解除旧参考造成的阻塞</h2>
<p class="lead">机器人确实执行了侧移补看，并获得过完整视图。之后仍保留 80.4 秒目标源和 80.8 秒前缘参考，重观测最终消耗完三次恢复预算。</p>
<div class="grid3"><div class="callout" style="margin:0"><b>目标源始终 80.4 s</b><br>末帧时经过 77.2 s，区域更新 0 次。</div><div class="callout warn" style="margin:0"><b>前缘参考始终 80.8 s</b><br>两次确认后锁定，朝向控制继续使用它。</div><div class="callout bad" style="margin:0"><b>122.8 s 以后无正线速度</b><br>仍有转向，不能写成全程完全静止。</div></div>
<div class="chart-box"><div class="legend"><span><i class="dot" style="background:#087f79"></i>实际接收线速度 v（m/s）</span><span><i class="dot" style="background:#3168ab"></i>实际接收角速度 ω（rad/s）</span><span><i class="dot" style="background:#bc3c4c"></i>目标参考年龄（s，按当前时刻计算）</span></div><svg id="motion-chart" class="chart" viewBox="0 0 1080 405" role="img" aria-label="59.1至157.6秒运动指令及目标参考年龄，122.8秒以后没有正向线速度"></svg></div>
<label for="time-scrub" class="note">拖动查看原日志；点击事件同时跳转录像（静态证据原图保留 0.1 秒精度，录像为 5 fps）。</label><input id="time-scrub" class="scrub" type="range" min="59.1" max="157.6" value="140.4" step="0.1">
<div class="snapshot"><div>原日志时间<b id="snap-time"></b></div><div>实际 v / ω<b id="snap-speed"></b></div><div>目标源 / 参考年龄<b id="snap-age"></b></div><div>已用恢复次数<b id="snap-recovery"></b></div></div><div id="snap-status" class="video-status"></div>
<div class="grid2"><div class="event-list" id="event-list"></div><div><details open><summary>当前时刻原始状态摘录</summary><pre id="live-log"></pre></details><div class="callout warn"><p><strong>前缘是地图参考，不等于实时新测量。</strong>末端日志的 <code>workarea_edge.valid=false</code> 与 <code>map_reference_valid=true</code> 同时出现：前者表示测量已老，后者表示仍按静态地图锚点使用。它不是一项独立的障碍物碰撞失败。</p></div><details><summary>157.6 秒的终止记录</summary><pre id="terminal-log"></pre></details></div></div>
<details><summary>查看末端 157.4 秒原图与同帧掩码</summary><div class="grid2" style="margin-top:14px"><figure><div class="image-wrap" data-frame="1574"><img class="raw" alt="157.4 秒末端原始 RGB"><img class="mask" alt="157.4 秒同帧 SAM 掩码"><span class="stamp">157.4 s / #1574 · 末端 SAM 源帧</span></div><figcaption>这是末端一次 SAM 对应的原图，不是 157.6 秒终止帧。可在问题一的掩码开关处统一切换叠加。</figcaption><button class="zoom-button" data-zoom="1574">放大原图</button></figure><div><h3>目标仍在眼前，采用的几何源没有变</h3><p>末端这次掩码又触碰图像左边界，不能把它当成新鲜完整中心。此前已有 16 次完整观测，但全部被拒，跟踪器依然保留 80.4 秒建立的参考。</p><p class="note">因此，停在末端画面不能只解释为“这一帧裁切了”。需要同时看前面完整观测为何未能刷新参考。</p></div></div></details>
<div class="callout"><p><strong>直接停止分支来自“没有可用的新鲜完整目标观测”。</strong>日志里部分运动净空查询通过，只能说明当时被查询的动作通过；不能据此认证一个尚未提出的向前轨迹安全。此报告没有绕过安全检查或尝试向前控制。</p></div>
<div data-code="edge"></div><div data-code="orientation"></div><div data-code="timeout"></div><div data-code="budget"></div>
</section>

<section id="replay" class="card"><span class="section-label">原运行录像 / 直接内嵌</span><h2>把判断放回完整闭环过程</h2><p class="note">复用本轮原录像字节：960 × 360、5 fps。左侧 RGB；右侧同轮深度、SAM、近期 / 长期二维地图与阶段信息。二维地图由深度射线生成，未新增 LiDAR。右侧诊断使用当时或此前最近存档，时间已标注。</p>
<video id="replay-video" controls playsinline preload="metadata" muted><source src="@@VIDEO@@" type="video/webm"></video><div id="video-status" class="video-status">载入原运行录像…</div><div class="event-buttons" id="video-events"></div><p class="note">录像按 0.2 秒采样；事件跳到对应时刻之前最近的视频帧，显示实际源帧时间。精确判定请以同页原图、0.1 秒原日志和 SAM 源帧为准。</p></section>

<section id="sources" class="card"><span class="section-label">证据范围 / 可复核来源</span><h2>哪些是记录，哪些仍待验证</h2>
<div class="grid2"><div><h3>本页已经核对</h3><p>18 张原始 RGB（首参考、全部 16 次完整观测、末端裁切观测）直接嵌入，显示底图未重编码。SAM 叠加来自对应的保存掩码，深度只做固定色标展示。16 次离线关联复算与实际拒绝记录逐次一致。</p><p>485 份冻结源码与原来源清单逐字节核对；原报告、结果、逐帧决策、评分、地图 / 任务登记保持。累计导航 <b>80</b> 次、SAM <b>18,701</b> 次，本次展示新增均为 <b>0</b>。</p><p class="note">逐例源码快照是在原导航结束后，从已在启动时准入的共同源码归档；全部字节与启动准入来源匹配，详情见原 <code>source_archive_receipt.json</code>。代码片段引用该归档，未更改策略。</p></div>
<div><h3>本页不构成后续成功验证</h3><p>已确认旧参考如何挡住观测更新、进而阻止进场。新测量与旧参考的误差组成尚未单独拆分，也没有运行“改门槛 / 重建参考后能否成功”的完整反事实导航。</p><p>“横向完整”仅表示 SAM 掩码左右不触边，不等于完整三维几何或正确深度已获独立验收。原整例仍为未完成，零障碍接触也不代表任务通过。</p><p class="note">本页只做既有数据的展示和一致性核对；未启动仿真、物理、语义模型或机械臂。</p></div></div>
<div class="source-list"><p><a href="../kitchen20_sim62_transfer12_20261116_v2/index.html">连续转移原报告</a> · <a href="../kitchen20_sim62_report_panels_20261116_v1/index.html">此前完整 12 例与三后端报告</a> · <a href="../kitchen20_sim62_transfer12_20261116_v2/stop_reason_analysis_20261116/evidence.json">原离线复算 evidence.json</a> · <a href="../kitchen20_sim62_transfer12_20261116_v2/stop_reason_analysis_20261116/probe.py">原复算脚本</a></p>
<p><a class="download" id="download-evidence" download="stop_reason_evidence.json">下载本页结构化证据</a><a class="download" href="evidence_validation.json">展示一致性核验</a><a class="download" href="browser_validation.json">离线浏览器核验</a></p></div>
<details><summary>原始文件 SHA-256 与代码来源</summary><pre id="provenance"></pre></details>
</section><div class="footer">独立证据报告 · kitchen20_12 · 场景 sink-facing-arrival-20261116 · 仅复用既有观测与执行记录 · 所有时间为原运行仿真秒。原报告与原结果未覆盖。</div>
</main><dialog id="image-dialog"><div class="toolbar"><span id="dialog-title"></span><button id="close-dialog">关闭</button></div><img id="dialog-image" alt="原始分辨率 RGB"></dialog>
<script id="report-data" type="application/json">@@DATA@@</script>
<script>
'use strict';
const D=JSON.parse(document.getElementById('report-data').textContent), $=s=>document.querySelector(s), $$=s=>[...document.querySelectorAll(s)];
const fmt=(n,k=2)=>Number(n).toFixed(k), pretty=x=>JSON.stringify(x,null,2);
let currentSeq=1404, selectedMask=true, globalMask=true;
for(const el of $$('[data-frame]')){const f=D.frames[el.dataset.frame];el.querySelector('.raw').src=f.rgb;el.querySelector('.mask').src=f.mask;}
$('#global-mask').addEventListener('click',()=>{globalMask=!globalMask;for(const el of $$('[data-frame] .mask'))el.hidden=!globalMask;$('#global-mask').textContent=globalMask?'隐藏 SAM 掩码':'显示 SAM 掩码';$('#global-mask').classList.toggle('active',globalMask);$('#global-mask').setAttribute('aria-pressed',globalMask);});
function zoom(seq){const f=D.frames[seq];$('#dialog-title').textContent=`${fmt(f.time,1)} s · #${f.sequence} · 原始 PNG 1280 × 720`;$('#dialog-image').src=f.rgb;$('#image-dialog').showModal();}
for(const b of $$('[data-zoom]'))b.addEventListener('click',()=>zoom(b.dataset.zoom));$('#selected-zoom').onclick=()=>zoom(currentSeq);$('#close-dialog').onclick=()=>$('#image-dialog').close();$('#image-dialog').onclick=e=>{if(e.target===$('#image-dialog'))$('#image-dialog').close();};
for(const node of $$('[data-code]')){const c=D.code[node.dataset.code], details=document.createElement('details'),summary=document.createElement('summary'),pre=document.createElement('pre'),p=document.createElement('p'),a=document.createElement('a');summary.textContent=`冻结代码 · ${c.file}:${c.start}–${c.end} · ${c.title}`;pre.textContent=c.text;a.href='../kitchen20_sim62_transfer12_20261116_v2/runs/kitchen20_12/source_snapshot/depth_method/rgbd_v4/'+c.file;a.textContent=`原始文件 ${c.file} · SHA-256 ${c.sha256}`;a.className='file-link';p.append(a);details.append(summary,pre,p);node.append(details);}
$('#initial-log').textContent=pretty({time_s:80.5,target_track:D.logs['805'].target_track,formal_staging_region:D.logs['805'].formal_staging_region});
$('#terminal-log').textContent=pretty({time_s:157.6,status:D.logs['1576'].status,recovery:D.logs['1576'].recovery,target_track:D.logs['1576'].target_track,workarea_edge:D.logs['1576'].workarea_edge,note:'按终止时间计算目标源年龄=157.6−80.4=77.2秒；live_target 是上一控制周期缓存，其 source_age_s=77.1。'});
const svgNS='http://www.w3.org/2000/svg';function svg(tag,attrs={},text){const e=document.createElementNS(svgNS,tag);for(const[k,v]of Object.entries(attrs))e.setAttribute(k,v);if(text!==undefined)e.textContent=text;return e;}
function line(root,x1,y1,x2,y2,attrs={}){root.append(svg('line',{x1,y1,x2,y2,...attrs}));}function text(root,x,y,str,attrs={}){root.append(svg('text',{x,y,...attrs},str));}
const distances=$('#distance-chart'), dx=t=>62+(t-108)/37*925, dy=d=>235-(d-15)/40*190;
for(const val of[15,25,40,50,55]){line(distances,62,dy(val),1000,dy(val),{class:'axis'});text(distances,51,dy(val)+4,String(val),{'text-anchor':'end'});}
text(distances,8,23,'cm');for(const t of[110,120,130,140]){text(distances,dx(t),260,t+' s',{'text-anchor':'middle'});}
for(const[cm,color,label]of[[25,'#a36a0a','25 cm 中心跳变门'],[40,'#bc3c4c','40 cm 实例关联门']]){line(distances,62,dy(cm),1000,dy(cm),{stroke:color,'stroke-dasharray':'6 4'});text(distances,990,dy(cm)-8,label,{'text-anchor':'end',style:`fill:${color};font-size:12px`});}
for(const seq of D.complete){const f=D.frames[seq],distance=f.probe.distance_from_first_reference_m*100,c=svg('circle',{cx:dx(f.time),cy:dy(distance),r:5.5,fill:distance>40?'#bc3c4c':'#c28c29','data-point':seq,tabindex:0,role:'button','aria-label':`${f.time}秒，偏离${fmt(distance)}厘米，查看该帧`});c.append(svg('title',{},`${f.time} s · ${fmt(distance)} cm · ${f.probe.actual_runtime_association.reason}`));c.onclick=()=>selectFrame(seq);c.onkeydown=e=>{if(e.key==='Enter'||e.key===' ')selectFrame(seq);};distances.append(c);}
for(const seq of D.complete){const f=D.frames[seq],opt=document.createElement('option');opt.value=seq;opt.textContent=`${fmt(f.time,1)} s / #${seq}`;$('#frame-select').append(opt);const tr=document.createElement('tr');tr.dataset.seq=seq;const p=f.probe;for(const v of[`${fmt(f.time,1)} s / #${seq}`,`${f.bounds[0]}～${f.bounds[2]}`,`${fmt(p.distance_from_first_reference_m*100)} cm`,`${fmt(f.applied_vw[0])} / ${fmt(f.applied_vw[1])}`,p.actual_runtime_association.reason==='target_measurement_jump'?'25 cm 中心跳变拒绝':'40 cm 实例关联拒绝','一致']){const td=document.createElement('td');td.textContent=v;tr.append(td);}tr.onclick=()=>selectFrame(seq);$('#probe-table tbody').append(tr);}
function selectFrame(seq){currentSeq=Number(seq);const f=D.frames[seq],p=f.probe,dist=p.distance_from_first_reference_m*100,isRadius=dist>40;$('#frame-select').value=seq;$('#selected-rgb').src=f.rgb;$('#selected-mask').src=f.mask;$('#selected-mask').hidden=!selectedMask;$('#selected-depth').src=f.depth;$('#frame-stamp').textContent=`${fmt(f.time,1)} s / #${seq} · 原始 PNG`;
 $('#frame-title').textContent=`${fmt(f.time,1)} s · 原运行拒绝`;
 $('#frame-caption').textContent=`同帧 RGB / SAM；掩码边界 [${f.bounds.join(', ')}]，${f.pixels.toLocaleString()} 像素，横向完整。底图未经重编码。`;
 const metric=$('#frame-metrics');metric.replaceChildren();const dl=document.createElement('dl');dl.className='kv';for(const[k,v]of[['SAM score',fmt(f.score,6)],['距旧参考',`${fmt(dist,4)} cm`],['实际 v / ω',`${fmt(f.applied_vw[0],3)} / ${fmt(f.applied_vw[1],3)}`],['停稳观察始于',f.observation_state?.observe_since_s==null?'尚未进入':`${fmt(f.observation_state.observe_since_s,1)} s`]]){const dt=document.createElement('dt'),dd=document.createElement('dd');dt.textContent=k;dd.textContent=v;dl.append(dt,dd);}metric.append(dl);
 const steps=$('#trace-steps');steps.replaceChildren();for(const[s,fail]of[[`① 掩码通过横向完整性检查`,false],[`② 与旧参考的关联距离 ${fmt(dist)} cm ${isRadius?'>':'≤'} 40 cm`,isRadius],[isRadius?'③ different_instance → 无同实例测量；未进入停稳一致性更新':'③ 超过 25 cm；当时在旋转，不满足停稳更新条件',!isRadius],[`④ 原运行：${p.actual_runtime_association.reason}；离线重算一致`,true]]){const el=document.createElement('div');el.className=fail?'reject':'';el.textContent=s;steps.append(el);}
 $('#full-log').textContent=pretty({sequence:f.sequence,time_s:f.time,mask:{bounds:f.bounds,pixels:f.pixels,horizontal_complete:f.horizontal_complete,score:f.score},actual_runtime_association:f.association,actual_runtime_inner_rejection:f.inner_rejection,offline_probe:{candidate_xy:p.candidate_xy,distance_from_first_reference_m:p.distance_from_first_reference_m,accepted:p.original_tracker_accepted,association:p.association,coordinate_scope:'原估计地图坐标，不是真实位姿；该测量被原运行拒绝。'},actual_applied_vw:f.applied_vw,observation_state:f.observation_state,original_data:{rgb:f.rgb_path,rgb_sha256:f.rgb_sha256,depth:f.depth_path,depth_sha256:f.depth_sha256,response:f.mask_path,response_sha256:f.mask_sha256}});
 for(const e of $$('[data-point]'))e.classList.toggle('selected',Number(e.dataset.point)===Number(seq));for(const e of $$('#probe-table tr[data-seq]'))e.classList.toggle('selected-row',Number(e.dataset.seq)===Number(seq));}
$('#frame-select').onchange=e=>selectFrame(e.target.value);$('#prev-frame').onclick=()=>selectFrame(D.complete[Math.max(0,D.complete.indexOf(currentSeq)-1)]);$('#next-frame').onclick=()=>selectFrame(D.complete[Math.min(D.complete.length-1,D.complete.indexOf(currentSeq)+1)]);$('#selected-mask-toggle').onclick=()=>{selectedMask=!selectedMask;$('#selected-mask').hidden=!selectedMask;$('#selected-mask-toggle').textContent=selectedMask?'隐藏此帧掩码':'显示此帧掩码';$('#selected-mask-toggle').classList.toggle('active',selectedMask);$('#selected-mask-toggle').setAttribute('aria-pressed',selectedMask);};selectFrame(1404);
const motion=$('#motion-chart'), tx=t=>68+(t-59.1)/(157.6-59.1)*940, tracks=[{lo:18,hi:102,min:-.1,max:.25,get:r=>r.applied[0],name:'v  (m/s)',color:'#087f79',ticks:[0,.1,.2]},{lo:143,hi:230,min:-.5,max:.5,get:r=>r.applied[1],name:'ω  (rad/s)',color:'#3168ab',ticks:[-.4,0,.4]},{lo:273,hi:355,min:0,max:80,get:r=>r.reference==null?null:r.t-r.reference,name:'参考年龄 (s)',color:'#bc3c4c',ticks:[0,40,80]}];
const shade=tx(122.8);motion.append(svg('rect',{x:shade,y:9,width:1008-shade,height:355,fill:'#fff4e1'}));text(motion,shade+10,21,'122.8 s 后无正线速度',{'style':'fill:#95630b;font-size:11px'});
for(const track of tracks){const sy=n=>track.hi-(n-track.min)/(track.max-track.min)*(track.hi-track.lo);for(const v of track.ticks){line(motion,68,sy(v),1008,sy(v),{class:'axis'});text(motion,58,sy(v)+4,fmt(v,Math.abs(v)<1&&v!==0?1:0),{'text-anchor':'end'});}text(motion,68,track.lo-5,track.name,{style:`fill:${track.color};font-size:11px`});let d='',open=false;for(const r of D.timeline){const val=track.get(r);if(val===null){open=false;continue;}d+=`${open?'L':'M'}${tx(r.t).toFixed(2)},${sy(val).toFixed(2)} `;open=true;}motion.append(svg('path',{d,fill:'none',stroke:track.color,'stroke-width':1.8}));}
for(const t of[60,80,100,120,140,157.6]){line(motion,tx(t),367,tx(t),372,{stroke:'#9aabb6'});text(motion,tx(t),391,t+' s',{'text-anchor':'middle'});}const cursor=svg('line',{class:'cursor-line',x1:tx(140.4),x2:tx(140.4),y1:5,y2:367});motion.append(cursor);
function atTime(t){let idx=Math.max(0,Math.min(D.timeline.length-1,Math.round((t-59.1)*10)));while(idx>0&&D.timeline[idx].t>t+.00001)idx--;while(idx<D.timeline.length-1&&D.timeline[idx+1].t<=t+.00001)idx++;return D.timeline[idx];}
function updateSnapshot(t){const r=atTime(t);$('#time-scrub').value=r.t;$('#snap-time').textContent=fmt(r.t,1)+' s';$('#snap-speed').textContent=fmt(r.applied[0],2)+' / '+fmt(r.applied[1],2);$('#snap-age').textContent=r.reference==null?'尚未建立':`${fmt(r.reference,1)} / ${fmt(r.t-r.reference,1)} s`;$('#snap-recovery').textContent=`${r.recovery} / 3`;$('#snap-status').textContent=`#${r.seq} · 阶段 ${r.stage} · ${r.status}`;$('#live-log').textContent=pretty({observation_time_s:r.t,sequence:r.seq,status:r.status,stage:r.stage,receiver_applied_vw:r.applied,estimated_pose_se2:r.pose,target_source_time_s:r.reference,target_reference_age_computed_s:r.reference==null?null:Number(fmt(r.t-r.reference,1)),region_updates:r.region_updates,edge_reference_time_s:r.edge_reference,recovery_attempt:r.recovery,observe_since_s:r.observe_since});cursor.setAttribute('x1',tx(r.t));cursor.setAttribute('x2',tx(r.t));for(const b of $$('#event-list button'))b.classList.toggle('active',Math.abs(Number(b.dataset.time)-r.t)<.06);}
$('#time-scrub').oninput=e=>updateSnapshot(Number(e.target.value));motion.onclick=e=>{const p=motion.createSVGPoint();p.x=e.clientX;p.y=e.clientY;const q=p.matrixTransform(motion.getScreenCTM().inverse());updateSnapshot(Math.max(59.1,Math.min(157.6,59.1+(q.x-68)/940*98.5)));};
const video=$('#replay-video');let targetSeek=null;function videoFrame(t){let f=D.video_alignment[0];for(const a of D.video_alignment){if(a.source>t+.000001)break;f=a;}return f;}
function seek(t,scroll=true){const f=videoFrame(t);video.pause();if(video.readyState>=1){video.currentTime=f.video;}else{targetSeek=f.video;video.load();}if(t>=59.1)updateSnapshot(t);if(scroll)$('#replay').scrollIntoView({behavior:matchMedia('(prefers-reduced-motion:reduce)').matches?'auto':'smooth',block:'start'});}
video.addEventListener('loadedmetadata',()=>{if(targetSeek!==null){video.currentTime=targetSeek;targetSeek=null;}});video.addEventListener('timeupdate',()=>{const i=Math.max(0,Math.min(D.video_alignment.length-1,Math.floor((video.currentTime+.001)*5))),f=D.video_alignment[i],r=atTime(f.source);$('#video-status').textContent=`录像 ${fmt(video.currentTime,1)} s · RGB 源帧 ${fmt(f.source,1)} s / #${f.seq} · ${f.source<59.1?'案板阶段':r.status}${f.source>=59.1?' · 目标源 '+(r.reference==null?'尚未建立':fmt(r.reference,1)+' s'):''}`;if(f.source>=59.1)updateSnapshot(f.source);});
$('#frame-seek').onclick=()=>seek(D.frames[currentSeq].time);
for(const ev of D.events){const button=document.createElement('button');button.dataset.time=ev.t;const time=document.createElement('time');time.textContent=fmt(ev.t,1)+' s';const body=document.createElement('span'),b=document.createElement('strong'),s=document.createElement('small');b.textContent=ev.title;s.textContent=ev.text;body.append(b,s);button.append(time,body);button.onclick=()=>seek(ev.t);$('#event-list').append(button);const shortcut=document.createElement('button');shortcut.textContent=fmt(ev.t,1)+' s · '+ev.title;shortcut.onclick=()=>seek(ev.t,false);$('#video-events').append(shortcut);}
updateSnapshot(140.4);
const structured={provenance:D.provenance,complete_view_probes:D.complete.map(s=>{const f=D.frames[s];return{...f.probe,actual_inner_rejection:f.inner_rejection,rgb_path:f.rgb_path,rgb_sha256:f.rgb_sha256,response_path:f.mask_path,response_sha256:f.mask_sha256,depth_path:f.depth_path,depth_sha256:f.depth_sha256};}),events:D.events,timeline:D.timeline,original_logs:D.logs,code:D.code};const blob=new Blob([pretty(structured)],{type:'application/json'});$('#download-evidence').href=URL.createObjectURL(blob);$('#provenance').textContent=pretty({...D.provenance,frames:Object.values(D.frames).map(f=>({sequence:f.sequence,rgb:f.rgb_path,rgb_sha256:f.rgb_sha256,depth:f.depth_path,depth_sha256:f.depth_sha256,response:f.mask_path,response_sha256:f.mask_sha256})),code:Object.values(D.code).map(({text,...c})=>c)});
window.reportReady=true;window.reportState=()=>({currentSeq,completeCount:D.complete.length,selectedMask,reference:D.logs['1576'].target_track.source_time_s,sourceAge:157.6-D.logs['1576'].target_track.source_time_s,rejectionCounts:D.complete.reduce((a,s)=>{const k=D.frames[s].probe.actual_runtime_association.reason;a[k]=(a[k]||0)+1;return a;},{})});
</script></body></html>'''

page = template.replace('@@DATA@@', escape_json(payload)).replace('@@VIDEO@@', data_uri(video_path))
(OUT / 'index.html').write_text(page)
after = {relative(p): sha(p) for p in protected}
assert before == after
assert all(sha(SNAP / name) == digest for name, digest in manifest.items())

max_drift = max(float(np.linalg.norm(np.array(r['estimated_pose_se2'][:2]) - np.array(after_stop[0]['estimated_pose_se2'][:2]))) for r in after_stop)
validation = dict(passed=True, scope='Presentation and archived evidence checks; no navigation or model execution',
    new_navigation_runs=0, new_model_calls=0, thresholds_changed=False,
    embedded_original_RGB_frames=18, frame_checks=frame_checks,
    complete_view_count=16, complete_view_accepted_count=0,
    complete_rejection_counts=dict(reject_counts),
    runtime_vs_offline_association_exact_match_all_16=True,
    original_inner_different_instance_distance_matched_all_14=True,
    target_geometry_source_remained_80_4_s=True, target_region_updates=0,
    edge_source_remained_80_8_s_after_lock=True,
    formal_plan_id_remained_1=True, formal_plan_committed_s=80.5,
    no_positive_linear_commands_at_or_after_s=122.8,
    maximum_estimated_xy_drift_from_122_8_s_m=max_drift,
    final_target_source_age_computed_s=77.2, cached_terminal_live_target_source_age_s=rows[-1]['v4']['live_target']['source_age_s'],
    video=dict(sha256=sha(video_path), bytes=video_path.stat().st_size,
        reused_without_reencoding=True, frame_count=789, width=960, height=360, fps=5,
        original_all_frames_diagnostics_not_from_future=True),
    frozen_source_files_verified=485, all_original_frozen_source_hashes_match=True,
    original_artifacts_unchanged=True, original_artifacts_sha256=before,
    original_navigation_counter=80, original_SAM_counter=18701,
    counter_registry_unchanged=True, html_sha256=sha(OUT / 'index.html'),
    html_bytes=(OUT / 'index.html').stat().st_size,
    final_live_age_cache_note='Terminal live_target is retained from prior control cycle (77.1 s); age at 157.6 s calculated from source_time_s=80.4 is 77.2 s.')
(OUT / 'evidence_validation.json').write_text(json.dumps(validation, ensure_ascii=False, indent=2) + '\n')
(OUT / 'original_artifacts_sha256.json').write_text(json.dumps(before, ensure_ascii=False, indent=2) + '\n')
print(json.dumps({k:validation[k] for k in ['passed','embedded_original_RGB_frames','complete_view_count','complete_rejection_counts','frozen_source_files_verified','original_artifacts_unchanged','html_bytes','html_sha256']},ensure_ascii=False))
