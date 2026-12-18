"""Build an offline lit-scene rendering ablation report from all planned trials."""
import argparse
import base64
import hashlib
import html
import json
import os
from pathlib import Path
import shutil

import numpy as np
from PIL import Image


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--confirmation', type=Path, help='Completed high-detail confirmation report')
    a = p.parse_args()
    out = a.output.resolve()
    payload = json.loads((out / 'results.json').read_text())
    completion = json.loads((out / 'completion.json').read_text())
    protocol, trials = payload['protocol'], payload['trials']
    planned = len(protocol['profiles']) * 3
    if not completion['passed'] or len(trials) != planned or any(
        t['returncode'] != 0 or not t['result']['passed'] for t in trials
    ):
        raise RuntimeError('All planned native trials must have completed')
    profiles = protocol['profiles']
    confirmation = None
    if a.confirmation:
        confirmation_path = a.confirmation.resolve()
        confirmation = json.loads((confirmation_path / 'summary.json').read_text())
        if not confirmation['completion']['passed'] or confirmation['protocol']['variant'] != 'high_detail':
            raise RuntimeError('Expected a completed high-detail confirmation')
    grouped = {p['id']: [t for t in trials if t['profile'] == p['id']] for p in profiles}
    for profile in profiles:
        rows = grouped[profile['id']]
        if sorted(t['repeat'] for t in rows) != [1, 2, 3]:
            raise RuntimeError('Missing planned repeat')
        for t in rows:
            r = t['result']
            if r['effective'] != dict(renderer=profile['renderer'], aa=profile['aa']):
                raise RuntimeError('Effective renderer or AA did not match requested settings')
            if r['camera_parameters'][1]['resolution'] != [512, 512] or r['light_count'] != 17 or r['light_exposure_ev'] != 4:
                raise RuntimeError('Changed depth resolution or lighting')
    summary = dict(scope='Lit scene capture ablation, no navigation, models, or realtime acceptance',
                   protocol=protocol, completion=completion, profiles={})
    embedded = {}
    for profile in profiles:
        pid = profile['id']
        rows = sorted(grouped[pid], key=lambda t: t['repeat'])
        timing = {}
        for component in ['total', 'pose', 'render_wait', 'readback']:
            means = [t['result']['timing'][component]['mean_ms'] for t in rows]
            timing[component] = dict(median_trial_mean_ms=float(np.median(means)),
                min_trial_mean_ms=float(min(means)), max_trial_mean_ms=float(max(means)), trial_means_ms=means,
                median_trial_p95_ms=float(np.median([t['result']['timing'][component]['p95_ms'] for t in rows])))
        depth_comparisons = []
        transient_comparisons = []
        rgb_comparisons = []
        for t in rows:
            baseline = out / f'repeat_{t["repeat"]}_rt2_full_2'
            current = out / t['trial']
            for view in range(4):
                depth = np.load(current / f'view_{view}_settled_depth.npy')
                reference = np.load(baseline / f'view_{view}_settled_depth.npy')
                first = np.load(current / f'view_{view}_first_depth.npy')
                valid = np.isfinite(depth) & np.isfinite(reference) & (depth > .05) & (reference > .05)
                delta = np.abs(depth[valid] - reference[valid])
                depth_comparisons.append(dict(repeat=t['repeat'], view=view,
                    common_valid_fraction=float(valid.mean()), p99_mm=float(np.percentile(delta, 99) * 1000),
                    max_mm=float(delta.max() * 1000), fraction_above_2cm=float((delta > .02).mean()),
                    validity_mismatch_fraction=float((np.isfinite(depth) != np.isfinite(reference)).mean())))
                common = np.isfinite(first) & np.isfinite(depth) & (first > .05) & (depth > .05)
                difference = np.abs(first[common] - depth[common])
                transient_comparisons.append(dict(repeat=t['repeat'], view=view,
                    depth_p99_mm=float(np.percentile(difference, 99) * 1000),
                    fraction_above_2cm=float((difference > .02).mean())))
                with Image.open(baseline / f'view_{view}_settled_rgb.png') as image:
                    reference_rgb = np.asarray(image.resize(tuple(profile['rgb_resolution']), Image.Resampling.BOX), dtype=float)
                with Image.open(current / f'view_{view}_settled_rgb.png') as image:
                    current_rgb = np.asarray(image, dtype=float)
                with Image.open(current / f'view_{view}_first_rgb.png') as image:
                    first_rgb = np.asarray(image, dtype=float)
                rgb_comparisons.append(dict(repeat=t['repeat'], view=view,
                    baseline_mae_255=float(np.abs(reference_rgb - current_rgb).mean()),
                    first_to_settled_mae_255=float(np.abs(first_rgb - current_rgb).mean())))
        freshness = [q for t in rows for q in t['result']['pose_freshness']]
        summary['profiles'][pid] = dict(profile=profile, timing=timing,
            median_fps=1000 / timing['total']['median_trial_mean_ms'],
            maximum_pose_depth_difference_mm=max(q['depth_max_difference_m'] * 1000 for q in freshness),
            maximum_depth_difference_mm=max(q['max_mm'] for q in depth_comparisons),
            maximum_depth_p99_mm=max(q['p99_mm'] for q in depth_comparisons),
            maximum_depth_fraction_above_2cm=max(q['fraction_above_2cm'] for q in depth_comparisons),
            maximum_validity_mismatch_fraction=max(q['validity_mismatch_fraction'] for q in depth_comparisons),
            mean_rgb_mae_255=float(np.mean([q['baseline_mae_255'] for q in rgb_comparisons])),
            maximum_first_to_settled_rgb_mae_255=max(q['first_to_settled_mae_255'] for q in rgb_comparisons),
            depth_comparisons=depth_comparisons, first_frame_comparisons=transient_comparisons,
            rgb_comparisons=rgb_comparisons, pose_freshness=freshness)
        # The middle repeat is fixed in advance for display; it is not selected by speed or image quality.
        current = out / f'repeat_2_{pid}'
        embedded[pid] = {}
        for view in range(4):
            embedded[pid][str(view)] = {}
            for phase in ['first', 'settled']:
                for mode in ['rgb', 'depth']:
                    path = current / f'view_{view}_{phase}_{mode}.png'
                    embedded[pid][str(view)][phase + '_' + mode] = 'data:image/png;base64,' + base64.b64encode(path.read_bytes()).decode()
    baseline_ms = summary['profiles']['rt2_full_2']['timing']['total']['median_trial_mean_ms']
    for value in summary['profiles'].values():
        value['speedup_over_baseline'] = baseline_ms / value['timing']['total']['median_trial_mean_ms']
        value['latency_reduction_percent'] = (1 - value['timing']['total']['median_trial_mean_ms'] / baseline_ms) * 100
    if confirmation:
        summary['high_detail_confirmation'] = dict(report=os.path.relpath(confirmation_path / 'index.html', out),
            summary=os.path.relpath(confirmation_path / 'summary.json', out),
            profiles={pid: {key: value[key] for key in ['timing', 'median_fps', 'speedup_over_baseline',
                'maximum_depth_p99_mm', 'maximum_depth_difference_mm']} for pid, value in confirmation['profiles'].items()})
    write(out / 'summary.json', summary)
    report_source = out / 'report_source'
    report_source.mkdir(exist_ok=True)
    shutil.copy2(Path(__file__), report_source / Path(__file__).name)
    checker = Path(__file__).with_name('check_classroom_render_report.cjs')
    shutil.copy2(checker, report_source / checker.name)
    table = ''
    bars = ''
    quality_rows = ''
    bar_scale_ms = max(float(np.mean(value['timing']['total']['trial_means_ms']))
                       for value in summary['profiles'].values()) * 1.05
    for profile in profiles:
        value = summary['profiles'][profile['id']]
        total = value['timing']['total']
        label = html.escape(profile['label'])
        table += f'<tr><td>{label}</td><td>{total["median_trial_mean_ms"]:.2f}</td><td>{total["min_trial_mean_ms"]:.2f}–{total["max_trial_mean_ms"]:.2f}</td><td>{total["median_trial_p95_ms"]:.2f}</td><td>{value["median_fps"]:.2f}</td><td>{value["speedup_over_baseline"]:.2f}×</td></tr>'
        quality_rows += f'<tr><td>{label}</td><td>{value["maximum_depth_p99_mm"]:.4f}</td><td>{value["maximum_depth_difference_mm"]:.4f}</td><td>{value["maximum_depth_fraction_above_2cm"] * 100:.4f}%</td><td>{value["mean_rgb_mae_255"]:.2f}</td><td>{value["maximum_first_to_settled_rgb_mae_255"]:.2f}</td></tr>'
        parts = ''
        for component, color in [('pose', '#f0ab5c'), ('render_wait', '#45a6d6'), ('readback', '#85c77e')]:
            # Mean components are additive per trial. Median components are illustrative and can sum slightly differently.
            mean = float(np.mean([t['result']['timing'][component]['mean_ms'] for t in grouped[profile['id']]]))
            parts += f'<span title="{component}: {mean:.3f} ms" style="width:{mean / bar_scale_ms * 100:.4f}%;background:{color}"></span>'
        bars += f'<div class="barlabel">{label}</div><div class="bar">{parts}</div>'
    options = ''.join(f'<option value="{p["id"]}">{html.escape(p["label"])}</option>' for p in profiles)
    text = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>教室渲染优化：灯光开启、深度密度不变</title><style>
*{box-sizing:border-box}body{font:16px/1.65 system-ui,sans-serif;background:#101722;color:#e6edf5;margin:0;padding:28px;overflow-wrap:anywhere}main{max-width:1180px;margin:auto}h1{font-size:28px}h2{font-size:21px;margin-top:32px}p{color:#c8d3e0}a{color:#8dcbff}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:10px;border-bottom:1px solid #344356;text-align:left}th{background:#223044}.scroll{overflow:auto}.card{background:#192434;border:1px solid #344356;border-radius:10px;padding:18px;margin:18px 0}.controls{display:flex;flex-wrap:wrap;gap:14px}label{display:flex;flex-direction:column;max-width:100%}select{font:inherit;background:#223044;color:#fff;padding:8px;border:1px solid #55708c;max-width:100%}.pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}figure{margin:16px 0;min-width:0}img{display:block;width:100%;height:auto;background:#000}figcaption{font-size:14px;margin:6px 0}.bar{height:23px;display:flex;background:#253246;margin:4px 0 15px}.bar span{height:100%;min-width:1px}.barlabel{font-size:14px}.note{font-size:14px;color:#adbed1}@media(max-width:650px){body{padding:14px}.pair{grid-template-columns:minmax(0,1fr)}h1{font-size:23px}}
</style><main><h1>教室渲染优化实测</h1>
<p>继续使用非 mobile 的 __VARIANT__ 教室：17 盏原灯始终开启，统一 +4EV；深度始终 512×512，四个视点、相机位置、视场和裁切距离不变。这里测的是 RGB-D 观测的渲染与 CPU 取数开销。</p>
<div class="card"><b>本轮边界</b><p>__COUNT__ 种配置各 3 次，共 __TRIALS__ 个全新 Isaac 进程、__FRAMES__ 帧计时观测、__DIAGNOSTIC__ 帧额外交替位姿检查。所有配置统一排除未使用的 robot.policy.examples 扩展，避免其远程素材查询阻塞启动。GPU 4 串行运行；无物理推进、SAM、SLAM 或机器人导航。结果不等于完整导航帧率、实时验收或实机性能。原始 exports、两个已交付带灯场景、rgbd-v2final 均未修改。</p></div>
<h2>速度</h2><p>主指标为三次独立进程“平均延迟”的中位数；范围列保留三次波动。P95 列同样取各次 P95 的中位数。每次 32 帧预热后测 80 帧；包含位姿更新、异步渲染等待、RGB/深度 CPU 取数，不含质量计算、图片编码或文件写入。</p>
<div class="scroll"><table><thead><tr><th>配置（实际逐帧核验）</th><th>延迟 ms</th><th>三次均值范围 ms</th><th>P95 ms</th><th>观测/秒</th><th>相对基线</th></tr></thead><tbody>__TABLE__</tbody></table></div>
<h2>时间花在哪里</h2><p class="note">橙色：位姿更新；蓝色：渲染等待；绿色：CPU 取数。条长使用三次均值，主表使用中位数，可能有微小差别。取数包含 annotator 的同步开销，并不等于纯 PCIe 复制计时。</p>__BARS__
<h2>真实灯光视图与深度审阅</h2><p>固定展示第 2 次进程；可查看切换视点后的第一帧与该视点第 20 帧。深度以相同 0～10 米灰度显示，黑色为无效。RGB 降分辨率仅改变像素数量，深度图与视场保持不变。</p>
<div class="controls"><label>左侧配置<select id="left">__OPTIONS__</select></label><label>右侧配置<select id="right">__OPTIONS__</select></label><label>视点<select id="view"><option value="0">视点 1</option><option value="1">视点 2</option><option value="2">视点 3</option><option value="3">视点 4</option></select></label><label>数据<select id="mode"><option value="rgb">RGB</option><option value="depth">深度</option></select></label><label>时刻<select id="phase"><option value="settled">第 20 帧</option><option value="first">换位后第 1 帧</option></select></label></div>
<div class="pair"><figure><figcaption id="left_caption"></figcaption><img id="left_image" alt="左侧实际仿真图"></figure><figure><figcaption id="right_caption"></figcaption><img id="right_image" alt="右侧实际仿真图"></figure></div>
<h2>几何与图像变化</h2><p>深度对照为同一重复编号下 RT2／2 子帧基线的第 20 帧，统计四视点 × 三次进程的最差值；只比较双方有效像素，无效像素变化另存 summary.json。RGB MAE 以 0～255 色值计算，640 图与面积下采样基线比较；它反映图像变化，不能代替 SAM 召回率或定位精度。最后一列反映换位首帧和第 20 帧的 RGB 收敛差别。</p>
<div class="scroll"><table><thead><tr><th>配置</th><th>最差深度 P99 mm</th><th>最大深度差 mm</th><th>差值＞2cm 占比</th><th>RGB 平均 MAE</th><th>首帧至稳定帧最大 MAE</th></tr></thead><tbody>__QUALITY__</tbody></table></div>
<h2>使用建议</h2><div class="card" id="recommendation">__RECOMMENDATION__</div>
__CONFIRMATION__
<h2>可复核记录</h2><p><a href="protocol.json">预登记协议</a> · <a href="summary.json">逐配置汇总与质量差异</a> · <a href="results.json">全部原始计时</a> · <a href="completion.json">完成与输入核验</a> · <a href="input_manifest.json">原始文件指纹</a> · <a href="../classroom_export_comparison_20261108_v5/index.html">前轮：两个场景比较</a> · <a href="../classroom_render_optimization_20261108_v1/results.json">首轮准备检查失败</a> · <a href="../classroom_render_optimization_20261108_v2/results.json">旧 RT 请求回退被拒绝</a> · <a href="../classroom_render_optimization_20261108_v3/interruption_receipt.json">远程素材启动阻塞中断记录</a></p>
<p class="note">新鲜度另检 8 次逐帧换位，逐帧深度与对应稳定视点对照；全部原始图、深度数组、Isaac 日志、GPU 采样与源码保留在各 repeat 目录。全部相机初始化后才设置渲染参数，并逐帧确认 renderer/AA；没有将初始化前的请求值当作实际配置。主机有其他 GPU 工作负载，CPU、NFS 和缓存未独占；三次重复仍仅是同一教室四视点的组件实验。</p>
</main><script>const data=__DATA__;const profiles=__PROFILES__;
document.querySelector('#right').value='rt2_full_1';
function draw(){const view=document.querySelector('#view').value;const key=document.querySelector('#phase').value+'_'+document.querySelector('#mode').value;for(const side of ['left','right']){const id=document.querySelector('#'+side).value;document.querySelector('#'+side+'_image').src=data[id][view][key];document.querySelector('#'+side+'_caption').textContent=profiles.find(p=>p.id===id).label+' · 视点 '+(Number(view)+1);}}
for(const id of ['left','right','view','mode','phase'])document.querySelector('#'+id).addEventListener('change',draw);draw();</script></html>'''
    # Keep recommendation explicit and conservative; optional faster modes need semantic validation.
    candidate = summary['profiles']['rt2_full_1']
    recommendation = (f'<p>保持 1280×720 RGB、512×512 深度与 RT2＋DLSS，先将子帧从 2 改成 1：'
        f'本轮延迟 {baseline_ms:.2f}→{candidate["timing"]["total"]["median_trial_mean_ms"]:.2f} ms，'
        f'加速 {candidate["speedup_over_baseline"]:.2f} 倍。深度最差 P99 差 '
        f'{candidate["maximum_depth_p99_mm"]:.4f} mm。主要耗时仍在渲染等待，CPU 取数中位耗时 '
        f'{candidate["timing"]["readback"]["median_trial_mean_ms"]:.2f} ms。</p>'
        '<p>须用实际 SAM／SLAM 与运动场景验证后才能接入导航。当前仅交付组件配置，不替换冻结导航默认值。'
        '旧 RT 请求在当前捕获入口回退 RT2，该失败保留，未记为有效 RT 性能数据。</p>')
    if 'rt2_half_1' in summary['profiles']:
        recommendation += '<p>640×360 为独立对照，原始三次耗时全部保留。RGB 像素减少可能影响目标识别；深度和两路渲染同步开销仍存在，不能按 RGB 像素比例推算整体提速。</p>'
    if 'rt2_no_viewport_1' in summary['profiles']:
        no_viewport = summary['profiles']['rt2_no_viewport_1']
        recommendation += (f'<p>同分辨率、同 1 子帧下，关闭默认编辑器视口后为 '
            f'{no_viewport["timing"]["total"]["median_trial_mean_ms"]:.2f} ms；RGB 和深度两个传感器 render product 仍正常输出。'
            f'但与基线的 RGB MAE 为 {no_viewport["mean_rgb_mae_255"]:.2f}，不能仅凭深度一致就当作感知等价。'
            '本轮仅在 isaac_sim 上测试，该项保留为进一步验证候选。</p>')
    replacements = {'__TABLE__': table, '__BARS__': bars, '__OPTIONS__': options, '__QUALITY__': quality_rows,
                    '__RECOMMENDATION__': recommendation, '__DATA__': json.dumps(embedded),
                    '__PROFILES__': json.dumps(profiles, ensure_ascii=False), '__COUNT__': str(len(profiles)),
                    '__TRIALS__': str(planned), '__FRAMES__': str(planned * 80), '__DIAGNOSTIC__': str(planned * 8),
                    '__VARIANT__': html.escape(protocol['variant']), '__CONFIRMATION__': ''}
    if confirmation:
        confirmation_rows = ''
        for name, values in [('isaac_sim', summary['profiles']), ('high_detail', confirmation['profiles'])]:
            before = values['rt2_full_2']['timing']['total']['median_trial_mean_ms']
            after = values['rt2_full_1']['timing']['total']['median_trial_mean_ms']
            confirmation_rows += f'<tr><td>{name}</td><td>{before:.2f}</td><td>{after:.2f}</td><td>{before / after:.2f}×</td><td>{(1 - after / before) * 100:.1f}%</td></tr>'
        link = html.escape(os.path.relpath(confirmation_path / 'index.html', out))
        replacements['__CONFIRMATION__'] = ('<h2>高精度场景独立确认</h2><p>在 high_detail 上另开 6 个全新进程，'
            '2 子帧与 1 子帧各 3 次；不复用前轮速度结果。两种场景分别以本轮各自基线比较，'
            '不把先后两个批次的速度差当作严格的场景优劣对照。</p><div class="scroll"><table><thead><tr>'
            '<th>场景</th><th>2 子帧 ms</th><th>1 子帧 ms</th><th>加速</th><th>延迟减少</th></tr></thead><tbody>'
            + confirmation_rows + f'</tbody></table></div><p><a href="{link}">高精度场景确认：原图、深度与 6 次记录</a></p>')
    for key, value in replacements.items():
        text = text.replace(key, value)
    (out / 'index.html').write_text(text)
    write(out / 'candidate_capture_profile.json', dict(status='component-tested, explicit opt-in only',
        profile=candidate['profile'], depth_resolution=[512, 512], light_exposure_ev=4.,
        must_apply_after_render_product_initialization=True, frozen_navigation_default_changed=False,
        scene=protocol['scenes'][protocol['variant']], requirement='Validate SAM/SLAM and moving-camera capture before navigation use'))
    hashes = {str(path.relative_to(out)): sha(path) for path in [out / 'index.html', out / 'summary.json',
        out / 'candidate_capture_profile.json', *sorted((out / 'source').glob('*.py')),
        *sorted(path for path in report_source.iterdir() if path.suffix in ['.py', '.cjs'])]}
    write(out / 'report_verification.json', dict(passed=True, complete_native_trials=planned, measured_rgbd_frames=planned * 80,
        effective_settings_checked=True, profiles=len(profiles), depth_resolution_unchanged=True, lights_enabled=True,
        input_manifest_files=len(json.loads((out / 'input_manifest.json').read_text())), hashes=hashes))
    print(json.dumps({pid: dict(ms=value['timing']['total']['median_trial_mean_ms'],
        speedup=value['speedup_over_baseline'], depth_p99_mm=value['maximum_depth_p99_mm'],
        rgb_mae=value['mean_rgb_mae_255']) for pid, value in summary['profiles'].items()}, indent=2))


if __name__ == '__main__':
    main()
