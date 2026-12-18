"""Recompute the rejected staging endpoints on the surrounding map snapshots."""

import json
import sys

import numpy as np
from PIL import Image

from check_chain import CASE, OUTPUT, read, read_decisions

sys.path.insert(0, str(CASE / 'source_snapshot/our_method'))
from femto_dev.navigation import NativeAdapter, NativeFrame
from rgbd_v2.body_model import BodyModel
from rgbd_v3.geometry import CircleMap
from rgbd_v3.transit_clearance import ReservedRoutes, margin
from rgbd_v4.endpoint_staging import centered_lateral, optical_point
from rgbd_v4.route_memory import route_proof
from rgbd_v4.target import world_points
from rgbdnav.contracts import base_from_optical, transform


def review():
    row = next(r for r in read_decisions(CASE / 'decisions.jsonl') if r['observation_sequence'] == 1697)
    assert row['status'] == 'v4_no_reachable_facing_region' and not row['v4']['staging_candidates']
    config = read(CASE / 'derived_config.json')
    settings = config['development']['stage2_navigation']['v4']
    robot = config['robot']
    stage = row['v4']
    pose = np.asarray(row['estimated_pose_se2'])
    radius = stage['circle_radius_m']
    reserve = stage['recovery']['route_recheck']['tracking_reserve_m']
    edge = stage['workarea_edge']
    n, t = np.asarray(edge['normal']), np.asarray(edge['tangent'])
    yaw = edge['yaw']
    target = np.asarray(row['measured_target']['center'])
    reference = target[:2] + ((np.asarray(edge['point']) - target[:2]) @ n) * n
    front = max(b['center'][0] + b['size'][0] / 2 for b in robot['collision_boxes_base'])
    desired_gap = settings['desired_gap_m']
    goal = reference + n * (front + desired_gap)
    adapter = NativeAdapter(config)
    extrinsic = base_from_optical(config['camera'])
    rgb_from_base = adapter.rgb_from_depth @ np.linalg.inv(extrinsic)
    ideal = centered_lateral(target, goal, yaw, t, rgb_from_base)
    body = BodyModel([robot['navigation_bounding_box_base']], robot['obstacle_margin_m'], (0., 0.))

    def position(gap, offset):
        return goal + n * (gap - desired_gap) + t * (ideal + offset)

    def snapshot(sequence):
        with np.load(CASE / 'maps' / f'{sequence:06d}.npz') as src:
            layers = {name: src[name] for name in ('origin', 'resolution', 'prior_anchor',
                        'single_free', 'single_occupied', 'single_unknown', 'single_height_bounds_m',
                        'v3_circle_center_free')}
        circle = CircleMap(layers['single_free'], layers['single_occupied'], layers['origin'],
                           float(layers['resolution']), radius, (layers['prior_anchor'], .5))
        assert np.array_equal(circle.allowed, layers['v3_circle_center_free'])
        routes = ReservedRoutes(circle, reserve)
        lower = circle.origin + np.stack(np.indices(circle.shape), axis=-1) * circle.resolution
        candidates = []
        for gap in (.40, .45, .50):
            for offset in (-.04, -.02, 0., .02, .04):
                point = position(gap, offset)
                final_camera = optical_point(target, position(desired_gap, offset), yaw, rgb_from_base)
                error = abs(final_camera[0] * adapter.kr[0, 0] / final_camera[2] / config['development']['rgb']['width'])
                alignment_ok = bool(error <= settings['horizontal_center_tolerance'] and abs(ideal + offset) <= .3)
                delta = np.maximum(np.maximum(lower - point, point - lower - circle.resolution), 0.)
                covered = np.sum(delta * delta, axis=-1) <= routes.radius ** 2 + 1e-12
                occupied = int(np.count_nonzero(covered & layers['single_occupied']))
                unknown = int(np.count_nonzero(covered & circle.blocked & ~layers['single_occupied']))
                indices = tuple(body.footprint_cells(body.boxes[0], [*point, yaw], circle.origin, circle.resolution).T)
                candidates.append(dict(position=point.tolist(), gap_m=gap, lateral_offset_m=offset,
                    center_error=error, alignment_passed=alignment_ok, route_circle_passed=routes.clear(point),
                    circle_occupied_cells=occupied, circle_unknown_cells=unknown,
                    nearest_blocked_m=margin(routes.buffered, point) + routes.radius,
                    static_padded_rectangle_occupied_cells=int(layers['single_occupied'][indices].sum()),
                    static_padded_rectangle_unknown_cells=int(layers['single_unknown'][indices].sum())))
        alternative = position(.50, -.20)
        path = routes.plan(pose, alternative)
        assert route_proof(routes, path)
        final = tuple(body.footprint_cells(body.boxes[0], [*goal, yaw], circle.origin, circle.resolution).T)
        return dict(sequence=sequence, candidates=candidates, alternative_path=path.tolist(),
                    alternative_endpoint_margin_m=margin(routes.buffered, alternative),
                    nominal_final_static_rectangle_occupied_cells=int(layers['single_occupied'][final].sum())), layers

    before, layers = snapshot(1695)
    after, _ = snapshot(1700)
    assert before['candidates'] == after['candidates']
    rgb = np.asarray(Image.open(CASE / 'rgb/001697.png').convert('RGB'))
    raw = np.load(CASE / 'depth_f32/001697.npy')
    _, points, *_ = adapter.project(NativeFrame(rgb, raw, 169.7, 169.7, 169.7, 1697))
    base = transform(points, extrinsic)
    mapped = world_points(base, pose)
    lo, hi = layers['single_height_bounds_m']
    in_circle = np.linalg.norm(mapped[:, :2] - position(.45, 0.), axis=1) <= radius + reserve
    selected = in_circle & (base[:, 2] >= lo) & (base[:, 2] <= hi)
    with (CASE / 'camera_states_eval_only.jsonl').open() as stream:
        camera = next(json.loads(line) for i, line in enumerate(stream) if i == 1697)
    matrix = np.asarray(camera['cameras']['Depth']['matrix'])
    world = (points[selected] * [1, -1, -1]) @ matrix[:3, :3] + matrix[3, :3]
    # Frozen scene USD aligned TableB bounds, used only to identify raw returns after the run.
    table_min = np.array([1.95056174993515, 3.350025862455368, 0.])
    table_max = np.array([2.6494382500648497, 5.149974137544632, .8500053286552429])
    table = ((world >= table_min - .02) & (world <= table_max + .02)).all(axis=1)
    evidence = dict(failure_sequence=1697, analysis_scope='Read-only; compared surrounding map snapshots',
        route_circle_radius_m=radius + reserve, body_circle_radius_m=radius, reserve_m=reserve,
        raw_depth_samples_in_representative_circle=len(world), samples_on_table_b=int(table.sum()),
        samples_world_bounds=[world.min(axis=0).tolist(), world.max(axis=0).tolist()],
        measured_fridge_front_xy=reference.tolist(), logged_base_xy=pose[:2].tolist(),
        snapshots=[before, after])
    (OUTPUT / 'staging_reachability_review.json').write_text(json.dumps(evidence, indent=2) + '\n')
    return evidence, layers, reference, t, n, mapped[selected][table], rgb


def draw(evidence, layers, reference, tangent, normal, table_points, rgb):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.font_manager import FontProperties, fontManager
    from matplotlib.patches import Circle

    font = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    fontManager.addfont(font)
    plt.rcParams.update({'font.family': FontProperties(fname=font).get_name(), 'axes.unicode_minus': False})
    def local(points):
        return (np.asarray(points)[..., :2] - reference) @ np.column_stack((tangent, -normal))

    fig, (ax, photo) = plt.subplots(1, 2, figsize=(12.7, 6.5), gridspec_kw={'width_ratios': [1.13, 1]})
    fig.suptitle('冰箱停靠选点 · 169.7 秒首次拒绝', x=.055, ha='left', fontsize=20, weight='bold')
    cells = np.stack(np.indices(np.asarray(layers['single_free'].shape) + 1), axis=-1)
    vertices = local(layers['origin'] + cells * layers['resolution'])
    colors = np.where(layers['single_occupied'], 2, np.where(layers['single_free'], 1, 0))
    ax.pcolormesh(vertices[..., 0], vertices[..., 1], colors, cmap=ListedColormap(['#d5dce3', '#f6faf9', '#d67a6d']))
    saved = evidence['snapshots'][0]
    eligible = np.asarray([c['position'] for c in saved['candidates'] if c['alignment_passed']])
    dots = local(eligible)
    ax.scatter(*dots.T, c='#912e2b', s=22, marker='x', zorder=3, label='对正合格的 9 个原候选')
    center = local(next(c['position'] for c in saved['candidates'] if c['gap_m'] == .45 and c['lateral_offset_m'] == 0))
    ax.add_patch(Circle(center, evidence['route_circle_radius_m'], fill=False, ec='#982724', lw=2,
                        label='正中候选的规划圆'))
    ax.scatter(*local(table_points).T, s=7, c='#633621', marker='.', alpha=.5, label='失败帧观测到的右侧案板桌')
    path = local(saved['alternative_path'])
    ax.plot(*path.T, 'o--', color='#0a6477', lw=2, label='左偏观察位的离线路线')
    ax.annotate('机器人', path[0], xytext=(-48, -22), textcoords='offset points', color='#0a6477')
    ax.plot([-.25, .25], [0, 0], color='#7d4c22', lw=3)
    ax.text(-.24, .035, '冰箱前缘', color='#603e27')
    ax.set(xlim=(-1.06, .81), ylim=(-1.55, .17), xlabel='沿冰箱前缘的左右偏移（米）', ylabel='相对冰箱前缘的纵向位置（米）')
    ax.set_aspect('equal')
    ax.legend(loc='lower right', fontsize=8.5)
    photo.imshow(rgb)
    photo.set_title('169.7 秒实际相机画面', loc='left', fontsize=13)
    photo.axis('off')
    fig.text(.55, .19, '红色为占据格，灰色为未确认区域。\n'
             '地图取 169.5 秒，170.0 秒快照复算得到相同候选结果。\n'
             '蓝线是离线验证的观察位路线。', fontsize=12, linespacing=1.55, va='top')
    fig.tight_layout(rect=(.02, .04, .99, .91))
    fig.savefig(OUTPUT / 'staging_reachability_review.png', dpi=140, bbox_inches='tight', facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    draw(*review())
