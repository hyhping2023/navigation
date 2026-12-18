"""Centre-plane geometry for the identified Femto Bolt, not a calibrated sensor model."""
import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def floor_x(height, camera_x, down_deg, vfov_deg):
    angle = math.radians(down_deg + vfov_deg/2)
    return camera_x + height/math.tan(angle) if 0 < angle < math.pi/2 else None


def main():
    p = argparse.ArgumentParser(); p.add_argument('--output', type=Path, required=True); a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    profile_path = ROOT/'designs/femto_bolt_fixed_v1.json'; profile = json.loads(profile_path.read_text())
    mount = profile['mount_design']; h = mount['depth_optical_center_height_base_m_assumed']
    cx = mount['depth_optical_center_forward_base_m_assumed']; front = .2775
    rows = []
    for mode in ['preferred_depth', 'comparison_depth']:
        specification = profile[mode]
        for pitch in mount['comparison_depth_optical_pitch_down_deg']:
            x = floor_x(h, cx, pitch, specification['nominal_vfov_deg'])
            rgb_pitch = pitch-mount['nominal_depth_down_tilt_relative_to_rgb_deg']
            rgb_x = floor_x(h, cx, rgb_pitch, profile['rgb']['nominal_vfov_deg'])
            rows.append(dict(mode=specification['mode'], depth_optical_pitch_deg=pitch,
                nominal_rgb_optical_pitch_deg=rgb_pitch, floor_center_first_x_base_m=x,
                floor_center_gap_ahead_of_front_m=max(0., x-front),
                rgb_overlap_floor_center_first_x_base_m=rgb_x,
                floor_history_bridge_s_at_0p15=max(0., x-front)/.15))
    chosen = next(r for r in rows if r['mode']=='WFOV_2x2_binned' and r['depth_optical_pitch_deg']==20)
    assert .30 < chosen['floor_center_first_x_base_m'] < .31
    assert chosen['rgb_overlap_floor_center_first_x_base_m'] > 1.3
    assert chosen['nominal_rgb_optical_pitch_deg'] == 14
    assert all(next(r['floor_center_first_x_base_m'] for r in rows if r['mode']=='WFOV_2x2_binned' and r['depth_optical_pitch_deg']==pitch)
               < next(r['floor_center_first_x_base_m'] for r in rows if r['mode']=='NFOV_unbinned' and r['depth_optical_pitch_deg']==pitch)
               for pitch in [15, 20, 25])
    result = dict(scope='nominal_vertical_centre_plane_geometry_only', profile=str(profile_path.relative_to(ROOT)),
        profile_sha256=hashlib.sha256(profile_path.read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        camera_height_assumed_m=h, camera_forward_assumed_m=cx, robot_front_m=front,
        profiles=rows, chosen_candidate=chosen, scalar_geometry_checks_passed=True,
        native_camera_frames=0, physics_or_navigation_executions=0,
        limitations=['Circular WFOV validity, distortion, depth/RGB optical-centre translation, minimum range, edge dropouts and self-occlusion are not simulated',
            'Centre ground ray is not full-width or full-height clearance; no motion authorization',
            'RGB and depth optical centres are coincident only in this illustrative calculation',
            'Device SDK calibration is required; no intrinsic matrix has been fabricated'])
    (a.output/'geometry.json').write_text(json.dumps(result, indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.patches import Rectangle
    font = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for label, pitch, vfov, color in [
        ('原生 WFOV 深度：120°，光轴下俯20°', 20, 120, '#198c78'),
        ('RGB 覆盖：51°，光轴名义下俯14°', 14, 51, '#d18a32'),
        ('NFOV 深度对照：65°，光轴下俯20°', 20, 65, '#7086af')]:
        x = floor_x(h, cx, pitch, vfov)
        ax.plot([cx, x], [h, 0], lw=2.5, color=color, label=label)
        ax.scatter([x], [0], color=color, s=40)
        ax.text(x+.015, .035, f'X={x:.3f} m', color=color)
    ax.scatter([cx], [h], color='#33445b', s=45)
    ax.add_patch(Rectangle((-.2985, 0), .576, .24, color='#8795aa', alpha=.3))
    ax.axvline(front, color='#65758c', ls='--', label='车头 X=0.2775 m')
    ax.axhline(0, color='#65758c'); ax.set_xlim(-.35, 1.65); ax.set_ylim(-.03, 1.12)
    ax.set_xlabel('底盘坐标 X / m', fontproperties=font); ax.set_ylabel('高度 Z / m', fontproperties=font)
    ax.set_title('Femto Bolt：保留原生深度视野，避免将建图范围裁到RGB视野\n中心截面估算，不含畸变、失测与自遮挡', fontproperties=font)
    ax.legend(prop=font, loc='upper right'); ax.grid(alpha=.2); fig.tight_layout()
    fig.savefig(a.output/'femto_bolt_coverage.png', dpi=160); fig.savefig(a.output/'femto_bolt_coverage.svg'); plt.close(fig)
    print(json.dumps(dict(output=str(a.output), profiles=len(rows), chosen=chosen, checks_passed=True), indent=2))


if __name__ == '__main__': main()
