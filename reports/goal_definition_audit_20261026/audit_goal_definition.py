"""Post-hoc task-objective audit. Does not change GT or run a controller."""
from pathlib import Path
import base64
import hashlib
import html
import json
import subprocess

import numpy as np


DEST = Path(__file__).resolve().parent
ROOT = DEST.parents[1]
REFINED = ROOT / 'our_method/outputs/recoverable_parking_mpc_20261026_v2'
ORIGINAL = ROOT / 'our_method/outputs/test_v76_r16_three_stage_10_20261024'
NAMES = {'sink': '水槽', 'microwave': '微波炉', 'toaster': '烤面包机', 'stove': '灶台'}
# Scene-facing directions, not the old GT bearing. Sink/cooktop are horizontal
# objects: the approach axis uses their support-facade direction and their own
# geometric center. Microwave +X-facing door bounds independently verify -X.
HEADINGS = {'sink': 0., 'microwave': np.pi, 'toaster': np.pi / 2, 'stove': np.pi / 2}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def angle_error(a, b):
    return abs(float(np.arctan2(np.sin(a-b), np.cos(a-b))))


def geometry(manifest):
    code = """
from pxr import Usd, UsdGeom
import hashlib, json
paths = ['/home/ubuntu/hyh/navigation/scenes/kitchen_l1_navigation.usda',
         '/home/ubuntu/hyh/navigation/scenes/kitchen_l1_recording_demo.usda']
hashes = {p: hashlib.sha256(open(p, 'rb').read()).hexdigest() for p in paths}
stage = Usd.Stage.Open(paths[1])
cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render'], False, True)
xforms = UsdGeom.XformCache()
targets = {}
for name in ['Sink054', 'Stovetop012_01', 'Toaster003', 'Microwave017']:
    prim = stage.GetPrimAtPath('/World/Kitchen/'+name)
    bounds = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    row = dict(center=list(bounds.GetMidpoint()), low=list(bounds.GetMin()),
               high=list(bounds.GetMax()), transform=[list(v) for v in xforms.GetLocalToWorldTransform(prim)])
    if name == 'Microwave017':
        door = cache.ComputeWorldBound(prim.GetChild('Microwave017_Door')).ComputeAlignedRange()
        row['door'] = dict(center=list(door.GetMidpoint()), low=list(door.GetMin()), high=list(door.GetMax()))
    targets[name] = row
print(json.dumps(dict(scene_sha256=hashes, targets=targets)))
"""
    run = subprocess.run(['docker', 'exec', '-i', 'team-gpu7',
                          '/tmp/kitchen-nav-tools/bin/python', '-'],
                         input=code, text=True, capture_output=True, check=True)
    result = json.loads(run.stdout)
    assert result['scene_sha256'] == manifest['source_scene_hashes']
    return result


def pose(states):
    q = states[-1, 5:9]
    yaw = np.arctan2(2*(q[0]*q[3]+q[1]*q[2]), 1-2*(q[2]**2+q[3]**2))
    return np.r_[states[-1, 2:4], yaw]


def measure(p, target, heading):
    center = np.asarray(target['center_m'][:2])
    tangent = np.array([-np.sin(heading), np.cos(heading)])
    return dict(object_center_distance_cm=float(np.linalg.norm(p[:2]-center)*100),
                geometric_centerline_error_cm=abs(float((p[:2]-center)@tangent))*100,
                facade_heading_error_deg=angle_error(p[2], heading)*180/np.pi,
                old_gt_position_error_cm=float(np.linalg.norm(p[:2]-target['goal_xy'])*100),
                world_pose=p.tolist())


def draw(rows, geo, trajectory):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties, fontManager
    from matplotlib.patches import Rectangle
    font = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    fontManager.addfont(font.get_file())
    plt.rcParams.update({'font.family': font.get_name(), 'axes.unicode_minus': False})
    fig = plt.figure(figsize=(16, 10), layout='constrained')
    grid = fig.add_gridspec(2, 3, height_ratios=[1, 1.25])
    labels = [r['id'].split('_')[1][-3:]+' '+NAMES[r['target']['name']] for r in rows]
    for j, (key, title) in enumerate([
        ('object_center_distance_cm', '距物体几何中心（cm）'),
        ('geometric_centerline_error_cm', '偏离物体几何中轴线（cm）'),
        ('facade_heading_error_deg', '偏离正面法线朝向（°）')]):
        ax = fig.add_subplot(grid[0, j]); y = np.arange(len(rows))
        ax.barh(y-.18, [r['before'][key] for r in rows], .34, color='#2463ad', label='原 SLAM 停车')
        ax.barh(y+.18, [r['after'][key] for r in rows], .34, color='#df6c25', label='旧 GT 精调后')
        ax.set_yticks(y, labels); ax.invert_yaxis(); ax.set_title(title+' · 越小越好')
        ax.grid(axis='x', alpha=.15); ax.set_axisbelow(True)
        if j == 0: ax.legend(fontsize=9, loc='lower right')
    ax = fig.add_subplot(grid[1, :])
    row = next(r for r in rows if r['id'] == 'task_000020_a00')
    center = np.asarray(row['target']['center_m'][:2])
    bounds = geo['targets']['Sink054']
    lo = (np.asarray(bounds['low'][:2])-center)*100
    hi = (np.asarray(bounds['high'][:2])-center)*100
    ax.add_patch(Rectangle(lo, *(hi-lo), facecolor='#d9e7df', edgecolor='#688570', alpha=.8))
    ax.text(-3, 33, '水槽几何外框\n（不是车体安全边界）', ha='center', fontsize=11)
    ax.axhline(0, color='#43824e', linestyle='--', label='穿过水槽中心的正面中轴线')
    oldgt = (np.asarray(row['target']['goal_xy'])-center)*100
    ax.scatter(*oldgt, marker='x', color='#ad3e8a', s=120, zorder=6, label='旧 GT 接近点')
    path = (trajectory[:, 2:4]-center)*100
    ax.plot(*path.T, color='#df6c25', alpha=.65, lw=2, label='020 实际末端轨迹')
    for name, color, label in [('before', '#2463ad', '原 SLAM'), ('after', '#df6c25', '精调后')]:
        p = np.array(row[name]['world_pose']); xy = (p[:2]-center)*100
        ax.scatter(*xy, s=75, color=color, zorder=5)
        ax.arrow(*xy, 12*np.cos(p[2]), 12*np.sin(p[2]), color=color,
                 width=.5, head_width=2.8, length_includes_head=True, zorder=4)
        ax.plot([xy[0], xy[0]], [xy[1], 0], color=color, linestyle=':')
        ax.text(-82 if name == 'before' else -112, 7 if name == 'before' else -29,
                f"{label}：横偏 {row[name]['geometric_centerline_error_cm']:.2f} cm，"
                f"朝向偏差 {row[name]['facade_heading_error_deg']:.2f}°", ha='left', color=color, fontsize=11)
    ax.scatter(0, 0, color='#43824e', s=45); ax.text(2, 2, '水槽中心', color='#43824e')
    ax.set_xlim(-125, 35); ax.set_ylim(-49, 49); ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel('相对水槽中心的世界 X（cm；向右更接近）')
    ax.set_ylabel('相对水槽中心的世界 Y（cm）')
    ax.set_title('020：更接近旧 GT，却向后、向侧面移动，且转离正面法线')
    ax.legend(loc='upper left', fontsize=9)
    fig.suptitle('停车目标定义核查：旧 GT 精度改善 ≠ 更贴近物体并处于中轴线', fontsize=18)
    fig.savefig(DEST/'goal_definition_audit.png', dpi=140)
    plt.close(fig)


def build():
    manifest = json.loads((REFINED/'manifest.json').read_text())
    geo = geometry(manifest)
    batch = Path(manifest['source_batch'])
    config = json.loads((batch/'batch_config.json').read_text())
    snapshot = batch/'runtime_snapshot/navigation_batch_store.py'
    text = snapshot.read_text()
    assert 'grid.snap(specification["approach_anchor_xy"])' in text
    assert 'math.atan2(center[1] - goal[1], center[0] - goal[0])' in text
    rows, evidence = [], []
    selected_trajectory = None
    for i, case in enumerate(manifest['cases']):
        target = case['task']['target']; heading = HEADINGS[target['name']]
        expected_center = geo['targets'][target['path'].split('/')[-1]]['center']
        assert np.allclose(expected_center, target['center_m'], atol=1e-8, rtol=0.)
        old_path = ORIGINAL/'episodes'/case['id']/'trajectory.npz'
        new_path = REFINED/f'eval_{i}'/'recoverable_mpc/trajectory.npz'
        old = np.load(old_path)['states']; new = np.load(new_path)['states']
        assert np.array_equal(old[-1, 2:9], new[0, 2:9])
        before = measure(pose(old), target, heading)
        after = measure(pose(new), target, heading)
        row = dict(id=case['id'], target=target, axis_heading_rad=heading, before=before, after=after,
                   center_distance_increased=after['object_center_distance_cm']>before['object_center_distance_cm'],
                   centerline_error_increased=after['geometric_centerline_error_cm']>before['geometric_centerline_error_cm'])
        if target['name'] == 'microwave':
            door_y = geo['targets']['Microwave017']['door']['center'][1]
            row['door_centerline_error_cm'] = dict(before=abs(before['world_pose'][1]-door_y)*100,
                                                   after=abs(after['world_pose'][1]-door_y)*100)
        rows.append(row)
        for p in [old_path, new_path]:
            evidence.append(dict(path=str(p.relative_to(ROOT)), sha256=sha(p)))
        if case['id'] == 'task_000020_a00': selected_trajectory = new
    rows.sort(key=lambda r:r['id'])
    data = dict(protocol=dict(new_experiments=0, historical_gt_changed=False, controller_changed=False,
                    unique_development_states=6, new_scores_are_posthoc=True,
                    centerline='Line through target world AABB center parallel to its scene-facing facade normal.',
                    distance='Robot reference point to target XY AABB center; NOT footprint clearance or closest feasible gap.',
                    axis_directions='sink +X; toaster/cooktop +Y support-facing approach; microwave -X, verified by door bounds.',
                    limitations='Geometric center is an audit definition, not a newly validated functional parking annotation. No nearest-safe-pose search or MPC-only ablation.'),
                gt_generation=dict(config_path=str(batch/'batch_config.json'),
                    generator_path=str(snapshot), generator_sha256=sha(snapshot), generator_lines=[198,199,206],
                    anchors=config['targets'], rule='Nearest safe 5 cm grid cell to manually specified approach anchor; yaw points toward object AABB center.'),
                scene_geometry=geo, cases=rows, evidence=evidence,
                summary=dict(farther_from_object_center=sum(r['center_distance_increased'] for r in rows),
                             farther_from_centerline=sum(r['centerline_error_increased'] for r in rows)))
    (DEST/'audit_data.json').write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n')
    draw(rows, geo, selected_trajectory)
    table = ''.join('<tr><td>'+html.escape(r['id'])+' '+NAMES[r['target']['name']]+'</td>'+''.join(
        f"<td>{r['before'][k]:.2f} → {r['after'][k]:.2f}</td>" for k in [
            'object_center_distance_cm', 'geometric_centerline_error_cm', 'facade_heading_error_deg',
            'old_gt_position_error_cm'])+'</tr>' for r in rows)
    picture = base64.b64encode((DEST/'goal_definition_audit.png').read_bytes()).decode()
    document = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>停车目标定义核查</title><style>body{font:16px/1.75 system-ui,sans-serif;max-width:1200px;margin:30px auto;padding:0 20px;color:#223044}h1{line-height:1.35}img{width:100%}table{border-collapse:collapse;width:100%;font-size:14px}td,th{border:1px solid #ddd;padding:8px;text-align:left}aside{background:#fff0dc;padding:16px;border-left:5px solid #c77a20}.scroll{overflow-x:auto}code{overflow-wrap:anywhere}</style>
<h1>旧 GT 定义与“尽量靠近、处于中轴线”的要求不一致</h1>
<aside>此前证明的是“更准确到达旧参考位姿”。这不能直接证明“更靠近实际物体、且更靠近正面中轴线”，也没有单独证明 MPC 的收益。</aside>
<p>冻结的数据生成源码先将人工 <code>approach_anchor_xy</code> 吸附到安全栅格，再用机器人到物体包围盒中心的连线设置朝向。它没有沿物体正面中轴线寻找最近安全位姿。安全栅格为 5 cm，允许完整原地旋转；预检只检查目标可见、初始无重叠。</p>
<p>六个已观察开发状态中，三例精调后距离物体中心更远，四例偏离几何中轴线更多。020 水槽中，横偏由 5.84 cm 增至 15.63 cm，正面朝向偏差由 0.55° 增至 9.01°；距物体中心由 87.80 cm 增至 101.45 cm。原 SLAM 在这三项上更好。</p>
<img alt="六例指标核查与020俯视示意" src="data:image/png;base64,''' + picture + '''">
<div class="scroll"><table><thead><tr><th>案例</th><th>距物体中心 cm</th><th>中轴线横偏 cm</th><th>正面朝向偏差 °</th><th>旧 GT 位置误差 cm</th></tr></thead><tbody>''' + table + '''</tbody></table></div>
<p>数值均为“原 SLAM → 旧 GT 精调后”。中轴线定义为穿过物体世界包围盒中心、平行于正面法线的直线；水槽和灶台采用支撑立面方向。微波炉若改用门中心定义轴线，横偏仍由约 0.50 cm 增至 10.20 cm，退化结论不变。</p>
<p><b>距离解释：</b>表中距离是机器人参考点到物体 XY 几何中心的距离，不是车体到表面的间隙，也没有证明哪个终点是最近可行位置。本次只做事后分析，没有改旧 GT、重跑仿真、调整控制器或放宽安全余量。场景两份源码 SHA256 均与冻结 manifest 一致，六个交接位姿与原停车状态逐值一致。</p>
<p><b>下一步目标：</b>为每个目标定义功能正面中心和法线。先以车体足迹、原安全余量、已知自由空间及可达/可刹停约束筛选可行停车集合；再要求横向对中和朝向对正，并使沿正面法线的安全间隙尽量小。保留原三阶段作为基线，用同一目标集合比较原跟踪器与 MPC，同时记录耗时、换向和累计路程；旧 GT 分数继续单列。</p>
<p>证据：原 R16 与 recoverable_parking_mpc_20261026_v2 的 12 份轨迹；原批次 runtime_snapshot/navigation_batch_store.py 第 198–206 行及 batch_config.json。完整路径、SHA256、场景几何和逐例数值见同目录 audit_data.json。</p></html>'''
    (DEST/'Goal_Definition_Audit.html').write_text(document)
    print(json.dumps(data['summary'], ensure_ascii=False))
    print(DEST/'Goal_Definition_Audit.html')


if __name__ == '__main__':
    build()
