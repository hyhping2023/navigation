"""Causal five-panel videos from saved online outputs and physical traces.

Rendering never reruns perception. Every panel uses the newest saved output
whose observation timestamp is no later than the displayed RGB timestamp.
Physics/reference data are post-hoc visualization only, in a separate panel.
"""
import argparse
import base64
from bisect import bisect_right
import html
import json
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from .evaluation import read_json, write_json, summarize, sha256, yaw


PANEL_W, PANEL_H = 320, 240
CANVAS_SIZE = (1280, 528)
PANELS = {'depth': (640, 24), 'occupancy': (960, 24),
          'semantic': (640, 264), 'trajectory': (960, 264)}


def font(size=14):
    path = Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
    return ImageFont.truetype(str(path), size) if path.exists() else ImageFont.load_default()


def source_index(times, time_s):
    return bisect_right(times, time_s+1e-8)-1


def video_encoder(path, size, fps):
    import imageio_ffmpeg
    encoder = imageio_ffmpeg.write_frames(str(path), size, fps=fps, codec='libx264',
        pix_fmt_in='rgb24', pix_fmt_out='yuv420p', macro_block_size=1,
        output_params=['-crf', '19', '-threads', '2', '-movflags', '+faststart'])
    encoder.send(None)
    return encoder


def colorize(values, low, high, *, name='turbo_r', valid=None):
    import matplotlib
    lut = (matplotlib.colormaps[name](np.linspace(0., 1., 256))[:, :3]*255).astype(np.uint8)
    valid = np.isfinite(values) if valid is None else valid & np.isfinite(values)
    normalized = np.clip((np.nan_to_num(values, nan=low)-low)/max(high-low, 1e-8), 0., 1.)
    rgb = lut[(normalized*255).astype(np.uint8)]
    rgb[~valid] = [55, 61, 70]
    return rgb


def map_image(snapshot, bounds, semantic=False, settings=None):
    width, height = PANEL_W, PANEL_H-26
    lo, hi = bounds
    xs = lo[0]+(np.arange(width)+.5)*(hi[0]-lo[0])/width
    ys = hi[1]-(np.arange(height)+.5)*(hi[1]-lo[1])/height
    xx, yy = np.meshgrid(xs, ys)
    cells_x = np.floor((xx-snapshot['origin'][0])/float(snapshot['resolution'])).astype(int)
    cells_y = np.floor((yy-snapshot['origin'][1])/float(snapshot['resolution'])).astype(int)
    shape = snapshot['known'].shape
    inside = (cells_x >= 0) & (cells_y >= 0) & (cells_x < shape[0]) & (cells_y < shape[1])
    indices = (np.clip(cells_x, 0, shape[0]-1), np.clip(cells_y, 0, shape[1]-1))
    known, occupied = snapshot['known'][indices] & inside, snapshot['occupied'][indices] & inside
    if semantic:
        valid = (snapshot['semantic_confidence'][indices] > 0.) & inside
        limits = (settings or {}).get('semantic_range', [.1, .4])
        rgb = colorize(snapshot['semantic_value'][indices], *limits, name='viridis', valid=valid)
        rgb[occupied] = [30, 30, 35]
    else:
        rgb = np.full((height, width, 3), [68, 73, 82], np.uint8)
        rgb[known] = [230, 233, 236]
        rgb[occupied] = [220, 65, 62]
        if 'near_risk' in snapshot:
            rgb[snapshot['near_risk'][indices] & inside] = [242, 157, 46]
    return Image.fromarray(rgb)


def projection(bounds, width=PANEL_W, height=PANEL_H-26):
    lo, hi = bounds
    def point(xy):
        xy = np.asarray(xy)
        return (float((xy[0]-lo[0])/(hi[0]-lo[0])*width),
                float((hi[1]-xy[1])/(hi[1]-lo[1])*height))
    return point


def line(draw, points, project, color, width=2):
    if len(points) > 1:
        draw.line([project(p) for p in points], fill=color, width=width)


def dot(draw, xy, project, color, radius=3):
    x, y = project(xy)
    draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=color)


def title_panel(content, title, subtitle=''):
    panel = Image.new('RGB', (PANEL_W, PANEL_H), '#111b29')
    panel.paste(content.resize((PANEL_W, PANEL_H-26)), (0, 26))
    draw = ImageDraw.Draw(panel)
    draw.text((6, 3), title, fill='white', font=font(12))
    if subtitle:
        draw.text((6, PANEL_H-16), subtitle, fill='white', stroke_width=1,
                  stroke_fill='#152031', font=font(10))
    return panel


def online_panels(snapshot, prediction, bounds, estimated, settings):
    depth = colorize(snapshot['depth_m'], *settings.get('depth_range_m', [.15, 5.]))
    if 'depth_reliability' in snapshot and snapshot['depth_reliability'].shape == snapshot['depth_m'].shape:
        uncertain = (snapshot['depth_reliability'] < .55) & np.isfinite(snapshot['depth_m'])
        depth[uncertain] = (depth[uncertain]*.45+np.array([245, 160, 45])*.55).astype(np.uint8)
    panels = {'depth': title_panel(Image.fromarray(depth), 'RGB-estimated depth / m',
                                   '0.15-5 m; amber: low reliability')}
    if 'lidar_points' in snapshot:
        scan=Image.new('RGB',(PANEL_W,PANEL_H-26),'#152031');draw=ImageDraw.Draw(scan)
        points=np.asarray(snapshot['lidar_points']);valid=np.isfinite(points).all(1)
        for x,y,_ in points[valid]:
            px,py=160-float(y)*32,107-float(x)*32
            if 0<=px<320 and 0<=py<214:draw.ellipse((px-1,py-1,px+1,py+1),fill='#4ae4b0')
        draw.line((160,107,160,87),fill='white',width=2)
        panels['depth']=title_panel(scan,'C1 laser scan / sensor frame','10 Hz / 500 rays / green measured returns')
    project = projection(bounds)
    state = prediction.get('controller_state', {})
    target = prediction.get('target_state', {})
    for kind in ('occupancy', 'semantic'):
        content = map_image(snapshot, bounds, semantic=kind == 'semantic', settings=settings)
        draw = ImageDraw.Draw(content)
        line(draw, estimated, project, '#1469d4', 2)
        line(draw, snapshot.get('path_xy', []), project, '#f78a18', 2)
        line(draw, snapshot.get('controller_preview', []), project, '#04b6b6', 1)
        pose = snapshot['map_from_base']
        dot(draw, pose[:2, 3], project, '#0054cc', 4)
        line(draw, [pose[:2, 3], pose[:2, 3]+pose[:2, 0]*.22], project, '#0054cc', 2)
        center = target.get('center_xyz')
        if center is not None:
            dot(draw, center[:2], project, '#d319bd', 4)
        goal = state.get('goal_pose') or state.get('waypoint_pose')
        if goal is not None:
            dot(draw, goal[:2], project, '#19863c', 4)
        title = (('Laser-only obstacle map' if 'lidar_points' in snapshot else 'Revisable obstacle map') if kind == 'occupancy' else 'Semantic cosine relevance / 0.10-0.40')
        subtitle = ('gray unknown / red blocked / amber uncertain' if kind == 'occupancy'
                    else 'blue executed VO / orange planned / green goal')
        panels[kind] = title_panel(content, title, subtitle)
    return panels


def physical_panel(states, reference, goal, time_s, bounds):
    content = Image.new('RGB', (PANEL_W, PANEL_H-26), '#e9eef3')
    draw, project = ImageDraw.Draw(content), projection(bounds)
    line(draw, reference[:, 2:4], project, '#9aa6b2', 2)
    executed = states[states[:, 1] <= time_s+1e-8]
    line(draw, executed[:, 2:4], project, '#1469d4', 2)
    dot(draw, goal, project, '#c51e57', 4)
    if len(executed):
        last = executed[-1]
        heading = float(yaw(last[5:9]))
        dot(draw, last[2:4], project, '#1469d4', 4)
        line(draw, [last[2:4], last[2:4]+.2*np.array([np.cos(heading), np.sin(heading)])], project, '#1469d4', 2)
    return title_panel(content, 'Physical trajectory / post-hoc only',
                       'blue actual / gray expert / red scoring goal')


def square_bounds(points, aspect=PANEL_W/(PANEL_H-26), minimum=2.):
    points = np.asarray(points, float).reshape(-1, 2)
    lo, hi = points.min(0), points.max(0)
    center = (lo+hi)/2
    height = max((hi[1]-lo[1])*1.15, (hi[0]-lo[0])*1.15/aspect, minimum)
    span = np.array([height*aspect, height])
    return center-span/2, center+span/2


def extract_panels(composite, folder):
    import imageio_ffmpeg
    ffmpeg = shutil.which('ffmpeg') or imageio_ffmpeg.get_ffmpeg_exe()
    names = list(PANELS)
    filters = '[0:v]split=4'+''.join(f'[s{i}]' for i in range(4))+';'
    filters += ';'.join(f'[s{i}]crop=320:240:{PANELS[name][0]}:{PANELS[name][1]}[v{i}]'
                        for i, name in enumerate(names))
    args = [ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-i', str(composite), '-filter_complex', filters]
    for i, name in enumerate(names):
        args += ['-map', f'[v{i}]', '-an', '-c:v', 'libx264', '-threads', '2', '-crf', '19',
                 '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(folder/f'{name}_live.mp4')]
    subprocess.run(args, check=True)


def build_episode(root, manifest, case, result, number):
    folder = root/'episodes'/case['id']
    diagnostics = root/'policy_outputs'/f"episode_{number:03d}_{result['target_category']}"
    observations = [json.loads(s) for s in (folder/'observations.jsonl').read_text().splitlines()]
    predictions = [json.loads(s) for s in (diagnostics/'predictions.jsonl').read_text().splitlines()]
    saved = [p for p in predictions if (diagnostics/f"frame_{p['frame']:06d}.npz").exists()]
    times = [p['time_s'] for p in saved]
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError('Online diagnostic timestamps are not strictly increasing')
    states = np.load(folder/'trajectory.npz', allow_pickle=False)['states']
    reference = np.load(case['reference_trajectory'], allow_pickle=False)['states']
    physical_bounds = square_bounds(np.vstack((states[:, 2:4], reference[:, 2:4], case['task']['target']['goal_xy'])))
    map_points = [np.zeros((1, 2))]
    for item in saved:
        with np.load(diagnostics/f"frame_{item['frame']:06d}.npz", allow_pickle=False) as s:
            cells = np.argwhere(s['known'])
            if len(cells):
                map_points.append(s['origin']+np.array([cells.min(0), cells.max(0)+1])*float(s['resolution']))
            map_points.append(s['map_from_base'][:2, 3][None])
    map_bounds = square_bounds(np.vstack(map_points), minimum=2.5)
    output = folder/'v6_dashboard.mp4'
    fps = float(manifest['protocol']['policy_hz'])
    encoder = video_encoder(output, CANVAS_SIZE, fps)
    previous_index = None
    snapshot = None
    estimated = []
    matches = []
    try:
        for obs in observations:
            time_s = float(obs['time_s'])
            index = source_index(times, time_s)
            frame = Image.new('RGB', CANVAS_SIZE, '#101b2b')
            draw = ImageDraw.Draw(frame)
            prediction = obs['policy_prediction']
            command = prediction.get('command_vw', [0., 0.])
            label=manifest['adapter_config'].get('method_revision','v6').split('-')[0].upper()
            draw.text((8, 3), f"{label}  {case['id']} / {result['target_category']}   t={time_s:5.1f}s   v={command[0]:+.3f}  w={command[1]:+.3f}",
                      fill='white', font=font(14))
            rgb = Image.open(folder/obs['rgb']).convert('RGB')
            if index >= 0:
                item = saved[index]
                if index != previous_index:
                    with np.load(diagnostics/f"frame_{item['frame']:06d}.npz", allow_pickle=False) as data:
                        snapshot = {k: data[k].copy() for k in data.files}
                    estimated.append(snapshot['map_from_base'][:2, 3].copy())
                    previous_index = index
                # A held diagnostic's old mask must not be painted on new RGB.
                if abs(time_s-times[index]) < 1e-8:
                    image = np.asarray(rgb).copy()
                    mask = snapshot['mask']
                    image[mask] = (.5*image[mask]+.5*np.array([240, 65, 100])).astype(np.uint8)
                    rgb = Image.fromarray(image)
                panels = online_panels(snapshot, item, map_bounds, estimated, manifest['adapter_config']['visualization'])
            else:
                panels = {name: title_panel(Image.new('RGB', (320, 214), '#363c46'), 'No online output yet')
                          for name in ('depth', 'occupancy', 'semantic')}
            frame.paste(rgb.resize((640, 480)), (0, 24))
            panels['trajectory'] = physical_panel(states, reference, case['task']['target']['goal_xy'], time_s, physical_bounds)
            for name, panel in panels.items():
                frame.paste(panel, PANELS[name])
            age = time_s-times[index] if index >= 0 else None
            caption = f"{prediction.get('reason', '')} | online source age: {age:.1f}s" if age is not None else 'No causal diagnostic available'
            draw.text((8, 509), caption[:150], fill='#d6e3f1', font=font(12))
            encoder.send(np.asarray(frame))
            matches.append(dict(rgb_time_s=time_s, diagnostic_frame=saved[index]['frame'] if index >= 0 else None,
                                diagnostic_time_s=times[index] if index >= 0 else None, source_age_s=age))
            if len(matches) == max(1, len(observations)//2):
                frame.save(folder/'dashboard_preview.jpg', quality=92)
    finally:
        encoder.close()
    extract_panels(output, folder)
    receipt = dict(case=case['id'], dashboard=str(output.relative_to(root)),
        dashboard_sha256=sha256(output), size=list(CANVAS_SIZE), fps=fps, frames=len(observations),
        online_frames=len(saved), nominal_duration_s=len(observations)/fps,
        synchronized_single_clock=True, online_outputs_rerun=False,
        truth_only_in_posthoc_trajectory_panel=True,
        causal_source_alignment=all(r['diagnostic_time_s'] is None or r['diagnostic_time_s'] <= r['rgb_time_s']+1e-8 for r in matches),
        online_sources=matches, panel_crops={k:[*v, PANEL_W, PANEL_H] for k,v in PANELS.items()},
        panel_videos={name:str((folder/f'{name}_live.mp4').relative_to(root)) for name in PANELS})
    write_json(folder/'dashboard_receipt.json', receipt)
    return receipt


def uri(path, mime):
    return f'data:{mime};base64,'+base64.b64encode(Path(path).read_bytes()).decode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', type=Path, required=True)
    args = parser.parse_args()
    root = args.evaluation.resolve()
    manifest, summary = read_json(root/'manifest.json'), summarize(root)
    subprocess.run([sys.executable, '-m', 'rgbnav.report', '--evaluation', str(root), '--videos'], check=True)
    cards, receipts = [], []
    by_id = {r['id']: r for r in summary['results']}
    for number, case in enumerate(manifest['cases'], 1):
        if case['id'] not in by_id:
            continue
        result = by_id[case['id']]
        receipt = build_episode(root, manifest, case, result, number)
        receipts.append(receipt)
        folder = root/'episodes'/case['id']
        links = ''.join(f'<a download="{case["id"]}_{name}_live.mp4" href="{uri(root/path, "video/mp4")}">{html.escape(name)} 小视频</a> '
                        for name, path in receipt['panel_videos'].items())
        csvs = ''.join(f'<a download="{case["id"]}_{name}" href="{uri(folder/name,"text/csv")}">{name}</a> '
                       for name in ('trajectory.csv', 'aligned_comparison.csv'))
        cards.append(f'''<section><h2>{html.escape(case['id'])} / {html.escape(result['target_category'])}</h2>
        <p>{html.escape(result['outcome'])}；{result['duration_sim_s']:.1f} 仿真秒；位置误差 {result['position_error_m']:.3f} m；朝向误差 {result['heading_error_rad']:.3f} rad。</p>
        <video controls preload="metadata" data-case="{case['id']}" src="{uri(folder/'v6_dashboard.mp4','video/mp4')}"></video>
        <p>独立导出：{links}</p><p>真实轨迹：{csvs}</p></section>''')
    acceptance = read_json(root/'acceptance.json') if (root/'acceptance.json').exists() else {}
    audit = read_json(root/'curved_path_audit.json') if (root/'curved_path_audit.json').exists() else {}
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
    <title>我们的方法 v6：实时地图与同步导航视频</title><style>
    body{font:16px/1.7 system-ui,sans-serif;max-width:1500px;margin:24px auto;padding:0 16px;background:#f2f5f9;color:#193047}
    section{padding:20px;background:white;border-radius:12px;margin:24px 0;min-width:0}video{display:block;width:100%;height:auto;background:#101b2b}
    p,h1,h2{overflow-wrap:anywhere}a{display:inline-block;margin:3px 14px 3px 0;color:#176b9b}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}
    </style><h1>我们的方法 v6：随观测修正地图</h1>
    <p>左侧为实际 RGB 与当前目标掩码；右侧四个同步小画面依次为 RGB 估计深度、障碍图、语义相关性图、真实轨迹与专家参考。
    五画面已合成同一视频时钟，播放、暂停、拖动始终同步。所有视频、独立小视频下载和 CSV 直接嵌入此 HTML。</p>
    <p>v6 用可靠的新视角修正旧障碍；低可信近距深度保留保守阻挡作用，不用于清除障碍或重定位目标。
    语义分数按来源时间和有限历史权重更新，是 BLIP2 图文余弦相关性，不是目标概率或像素语义分割。</p>
    <p>此次不加入行人。地图与目标轨迹取自当时保存的在线推理，不进行离线深度重算；蓝色为已执行 VO 轨迹，橙色为当前规划路径，青色为控制预览，绿色为当前途径点。
    右下的真实物理轨迹、灰色专家参考与红色评分终点仅用于事后展示，未进入控制。</p>
    <p>保持原初始化与严格 8 cm / 0.12 rad 评分。播放使用仿真观测时间，不能据此认定实际推理达到 10 Hz。</p>'''
    revision=manifest['adapter_config'].get('method_revision','v6')
    page=page.replace('我们的方法 v6：','我们的方法 '+html.escape(revision.split('-')[0])+'：')
    if manifest['adapter_config'].get('lidar',{}).get('enabled'):
        page=page.replace('随观测修正地图','C1激光扫描与导航地图')
        page=page.replace('依次为 RGB 估计深度、障碍图','依次为 C1 激光扫描、激光障碍图')
        page=page.replace('v6 用可靠的新视角修正旧障碍；低可信近距深度保留保守阻挡作用，不用于清除障碍或重定位目标。',
            'V7障碍图仅由原生PhysX激光射线更新，单层扫描中心离地31cm；静态CAD遮挡、近距盲区和无回波均不清空后方空间。MoGe只用于视觉运动预测和目标几何，不参与障碍建图。')
        page=page.replace('蓝色为已执行 VO 轨迹','蓝色为已执行RGB＋激光匹配估计轨迹')
        page += '<p><strong>传感器范围：</strong>C1参数自定义扫描近似模型，非厂家认证数字孪生；10Hz、500点/圈、0.72°，15mm量化和近似±30mm误差。瞬时扫描未模拟旋转畸变；单个高度层不能证明全车高度净空。定位使用RGB增量与局部激光匹配，无真值位姿输入。</p>'
    if manifest.get('retest_reused_cases'):
        page += '<p style="background:#fff1ce;padding:12px"><strong>既有案例复测：本轮案例已用于前期故障分析或模型选择，成绩用于同初始化比较，不作为新的独立测试成绩。</strong></p>'
    geometry=manifest['adapter_config'].get('geometry',{})
    if geometry.get('backend')=='laser_icp':
        target_depth_only=bool(manifest['adapter_config'].get('target_depth',{}).get('enabled'))
        page=page.replace('MoGe只用于视觉运动预测和目标几何，不参与障碍建图。',
            ('SAM3类别检出后才运行MoGe-2 B估计掩码内目标深度，按来源C1位姿投到目标语义层；'
             'RGB深度不参与定位、障碍建图或自由空间清除。C1负责局部扫描匹配与导航地图。'
             if target_depth_only else '不加载RGB深度模型，也不使用RGB深度补充障碍。RGB只提供语义身份、方位与可见性；C1负责局部扫描匹配、距离与障碍建图。'))
        page=page.replace('蓝色为已执行RGB＋激光匹配估计轨迹','蓝色为已执行纯激光匹配估计轨迹')
        page=page.replace('定位使用RGB增量与局部激光匹配，无真值位姿输入。',
            '定位只使用历史与当前C1扫描，无RGB深度或真值位姿输入。单层激光距离不等于目标上部的相机深度。')
    if geometry.get('depth_provider')=='moge2':
        page += (f'<p>深度模型：MoGe-2 ViT-B，{geometry["depth_num_tokens"]} tokens，固定相机内参，FP16混合精度。'
                 '米制深度来自当时的在线RGB推理；未使用仿真真实深度或逐帧尺度拟合。安全绕行与持续语义探索沿用V6.1。</p>')
    scope = '测试集' if manifest['split'] == 'test_same_layout' else '验证集'
    count, total = len(manifest['cases']), manifest['source_split_cases']
    page += f'<p>本轮固定选取{scope} {count}/{total} 条；' + ('这是子集评测，不代表完整测试集结果。' if manifest['subset'] else '本轮覆盖该 split 的全部任务。') + '</p>'
    page += f'<p>方法版本：{html.escape(manifest["adapter_config"].get("method_revision", "unknown"))}。</p>'
    if manifest.get('purpose') == 'development_replay':
        page += '<p style="background:#fff1ce;padding:12px"><strong>开发复测：这些案例已用于故障分析和修复，不作为未参与开发的测试成绩。保持原初始化；本轮时长上限另见配置。</strong></p>'
    rendering = manifest.get('rendering')
    if rendering:
        page += (f'<p>实际 RGB 渲染 {rendering["width"]}×{rendering["height"]}，子帧 {rendering["rt_subframes"]}；'
                 f'以原有重建滤波输出 {rendering["policy_width"]}×{rendering["policy_height"]} 模型输入，保持相机标定。'
                 '可见性评分使用独立 320×240 语义产品，未送入策略。五画面合成视频为 1280×528。</p>')
    page += f'<p>严格成功 {sum(r["outcome"]=="success" for r in summary["results"])}/{len(summary["results"])}；执行契约检查：{acceptance.get("contract_passed", "未执行")}；地图路径回放检查：{audit.get("passed", "未执行")}。</p>'
    page += ''.join(cards)+'</html>'
    (root/'index.html').write_text(page)
    write_json(root/'dashboard_validation.json', dict(episodes=receipts, embedded_media=True,
        passed=len(receipts)==len(manifest['cases']) and all(r['causal_source_alignment'] for r in receipts)))
    print(json.dumps(dict(html=str(root/'index.html'), episodes=len(receipts), embedded_media=True)))


if __name__ == '__main__':
    main()
