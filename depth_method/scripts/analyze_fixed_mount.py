"""Ideal pinhole mount tradeoffs, not measured visibility or motion authorization."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def optical_coordinates(points, height, pitch_deg, camera_x=.13):
    p = math.radians(pitch_deg); c, s = math.cos(p), math.sin(p)
    delta = np.asarray(points) - [camera_x, 0, height]
    return np.column_stack((-delta[:, 1], -s*delta[:, 0]-c*delta[:, 2], c*delta[:, 0]-s*delta[:, 2]))


def visible(points, height, pitch, hfov, vfov, minimum_z=.2):
    p = optical_coordinates(points, height, pitch)
    return ((p[:, 2] >= minimum_z) & (p[:, 2] <= 8) &
            (np.abs(p[:, 0]) <= p[:, 2]*math.tan(math.radians(hfov/2))) &
            (np.abs(p[:, 1]) <= p[:, 2]*math.tan(math.radians(vfov/2))))


def first_visible_x(height, pitch, hfov, vfov, z, half_width=0.):
    x = np.linspace(.13, 4., 38701)
    left = visible(np.column_stack((x, np.full_like(x, -half_width), np.full_like(x, z))), height, pitch, hfov, vfov)
    right = visible(np.column_stack((x, np.full_like(x, half_width), np.full_like(x, z))), height, pitch, hfov, vfov)
    ids = np.flatnonzero(left & right)
    return None if not len(ids) else float(x[ids[0]])


def draw_figure(folder, rows, scenarios):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.patches import Rectangle
    font = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    profiles = [('当前：0.98 m / 15°', .98, 15, '#cf604d'),
                ('同高度：0.98 m / 25°', .98, 25, '#417aaf'),
                ('降低：0.80 m / 20°', .80, 20, '#318e72')]
    scenario = scenarios[0]
    for label, height, pitch, color in profiles:
        camera = np.array([.13, height]); beta = scenario['vfov_deg']/2
        ground = height/math.tan(math.radians(pitch+beta))+.13
        axes[0].plot([.13, ground], [height, 0], color=color, lw=2, label=label)
        axes[0].scatter(*camera, color=color, s=30)
    axes[0].axhline(0, color='#555'); axes[0].axvline(.2775, ls='--', color='#888', label='车头 x=0.2775 m')
    axes[0].add_patch(Rectangle((-.2985, 0), .576, .24, facecolor='#8996a7', alpha=.3))
    axes[0].set_xlim(-.35, 1.25); axes[0].set_ylim(-.03, 1.16)
    axes[0].set_title('侧视：固定俯角能减小盲区，不能自动消除', fontproperties=font)
    axes[0].set_xlabel('底盘坐标 X / m', fontproperties=font); axes[0].set_ylabel('高度 Z / m', fontproperties=font)
    axes[0].legend(prop=font, fontsize=9); axes[0].grid(alpha=.2)
    for label, h, p, color in profiles:
        series = [r for r in rows if r['height_m']==h and r['pitch_down_deg']==p and r['fov_scenario']==scenario['id']][0]
        gap = series['floor_center_gap_ahead_of_front_m']
        speed = np.linspace(.05, .2, 100)
        axes[1].plot(speed, gap/speed, color=color, label=label)
    axes[1].axhline(3, color='#555', ls='--', label='当前自由证据 TTL：3 s')
    axes[1].set_xlabel('前进速度 / (m/s)', fontproperties=font); axes[1].set_ylabel('跨过近地盲区所需历史时长 / s', fontproperties=font)
    axes[1].set_title('历史证据必须覆盖接近过程；降速也会延长时长', fontproperties=font)
    axes[1].grid(alpha=.2); axes[1].legend(prop=font, fontsize=9)
    fig.suptitle('理想光学几何示意：不含遮挡、失测与碰撞认证', fontproperties=font, fontsize=13)
    fig.tight_layout(); fig.savefig(folder/'fixed_mount_tradeoffs.png', dpi=160)
    fig.savefig(folder/'fixed_mount_tradeoffs.svg'); plt.close(fig)


def main():
    p = argparse.ArgumentParser(); p.add_argument('--output', type=Path, required=True); args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    config = json.loads((ROOT/'config/method_v1.json').read_text()); camera = config['camera']
    vfov = math.degrees(2*math.atan(camera['height']/(2*camera['K'][1][1])))
    scenarios = [dict(id='existing_ideal_sim', hfov_deg=87., vfov_deg=vfov,
        source='existing simulation K; no hardware identity'),
        dict(id='narrower_reference_vga', hfov_deg=75., vfov_deg=62.,
        source='D400 datasheet D435 VGA reference only; user camera not identified')]
    profiles = [('original', .98, 15), ('same_height_20', .98, 20), ('same_height_25', .98, 25),
                ('lower_80_20', .80, 20), ('lower_80_25', .80, 25), ('near_down_optional', .35, 40)]
    rows = []
    for scenario in scenarios:
        for name, height, pitch in profiles:
            hfov, vfov = scenario['hfov_deg'], scenario['vfov_deg']
            center = first_visible_x(height, pitch, hfov, vfov, 0.)
            full_width = first_visible_x(height, pitch, hfov, vfov, 0., .2375+.04)
            gap = max(0., center-config['robot']['footprint_xy_m'][2])
            rows.append(dict(profile=name, fov_scenario=scenario['id'], height_m=height, pitch_down_deg=pitch,
                ideal_floor_center_first_x_base_m=center,
                ideal_floor_full_padded_width_first_x_base_m=full_width,
                ideal_robot_top_full_width_first_x_base_m=first_visible_x(height, pitch, hfov, vfov, 1.10, .2775),
                floor_center_gap_ahead_of_front_m=gap,
                historical_floor_bridge_s_at_0p15=gap/.15,
                historical_floor_bridge_s_at_0p05=gap/.05))
    original = rows[0]
    assert abs(original['ideal_floor_center_first_x_base_m']-.9395647293) < .0002
    assert original['historical_floor_bridge_s_at_0p15'] > config['mapping']['free_age_s']
    same25 = next(r for r in rows if r['profile']=='same_height_25' and r['fov_scenario']=='existing_ideal_sim')
    assert same25['ideal_floor_center_first_x_base_m'] < original['ideal_floor_center_first_x_base_m']
    near = next(r for r in rows if r['profile']=='near_down_optional' and r['fov_scenario']=='narrower_reference_vga')
    assert near['ideal_robot_top_full_width_first_x_base_m'] is None
    assert near['ideal_floor_full_padded_width_first_x_base_m'] < .32
    footprint = config['robot']['footprint_xy_m']; margin = config['robot']['obstacle_margin_m']
    radius = math.hypot(max(abs(footprint[0]), abs(footprint[2]))+margin,
                        max(abs(footprint[1]), abs(footprint[3]))+margin)
    source = Path(__file__)
    result = dict(scope='ideal_mount_geometry_design_only', simulated_or_physical_rollouts=0,
        occlusion_or_depth_returns_simulated=False, authorizes_any_motion=False,
        runtime_config_changed=False, minimum_depth_optical_z_m=.2,
        camera_origin_base_x_m=.13, robot_front_base_x_m=footprint[2],
        fov_scenarios=scenarios, profiles=rows,
        ideal_rectangle_rotation_diameter_including_4cm_padding_m=radius*2,
        scalar_geometry_assertions_passed=True,
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        runtime_config_sha256=hashlib.sha256((ROOT/'config/method_v1.json').read_bytes()).hexdigest(),
        sources=['https://realsenseai.com/wp-content/uploads/2024/10/Intel-RealSense-D400-Series-Datasheet-October-2024.pdf'],
        limitations=['FOV and minimum range are examples, not user hardware calibration',
            'Floor-centre projection is not full-height or full-body clearance',
            'The optional down-facing camera is not selected or installed',
            'Slower motion does not create free evidence or remove blind spots'])
    (args.output/'geometry.json').write_text(json.dumps(result, indent=2)+'\n')
    draw_figure(args.output, rows, scenarios)
    print(json.dumps(dict(output=str(args.output), profiles=len(rows), original=original,
        rotation_diameter_m=radius*2, assertions_passed=True), indent=2))


if __name__ == '__main__': main()
