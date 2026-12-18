"""Encode the recorded PhysX demo and build a standalone offline HTML review."""
import argparse
import base64
import hashlib
import html
import json
from pathlib import Path
import subprocess


def data_url(path, media_type):
    return f"data:{media_type};base64," + base64.b64encode(path.read_bytes()).decode()


def chart(rows):
    width, height = 840, 230
    left, top, plot_w, plot_h = 50, 18, 760, 170
    xmax = max(row["sim_time_s"] for row in rows)
    def points(key):
        return " ".join(f'{left+row["sim_time_s"]/xmax*plot_w:.2f},{top+plot_h-row[key]/100*plot_h:.2f}' for row in rows)
    lines = []
    for angle in [0, 30, 60, 90]:
        y = top + plot_h - angle/100*plot_h
        lines.append(f'<path d="M{left} {y}H810" stroke="#e5eaf0"/><text x="38" y="{y+4}" text-anchor="end" fill="#7a8896" font-size="12">{angle}°</text>')
    return f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="冰箱门目标角与实测角曲线">{"".join(lines)}<polyline points="{points("target_deg")}" fill="none" stroke="#aab8c5" stroke-width="2" stroke-dasharray="6 4"/><polyline points="{points("actual_deg")}" fill="none" stroke="#278576" stroke-width="3"/><text x="50" y="215" fill="#7a8896" font-size="12">0 s</text><text x="810" y="215" text-anchor="end" fill="#7a8896" font-size="12">{xmax:.1f} s 仿真时间</text></svg>'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    folder = args.run.resolve()
    result = json.loads((folder / "simulation_result.json").read_text())
    rows = json.loads((folder / "door_trajectory.json").read_text())
    import imageio_ffmpeg
    video = folder / "fridge_open_close.mp4"
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "warning",
               "-framerate", "10", "-i", str(folder / "door_frames/frame_%04d.png"),
               "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(video)]
    encoded = subprocess.run(command, capture_output=True, text=True)
    (folder / "encoding.log").write_text(encoded.stdout + encoded.stderr)
    if encoded.returncode:
        raise RuntimeError(encoded.stderr)
    assets = [
        ("整体布置", "classroom_open.png"),
        ("L 型操作区", "workstations_open.png"),
        ("俯视布局", "overview.png"),
        ("冰箱打开", "fridge_open.png"),
        ("冰箱关闭", "fridge_closed.png"),
        ("独立洗手台", "sink_stand.png"),
    ]
    pictures = {name: data_url(folder / name, "image/png") for _, name in assets}
    tabs = "".join(f'<button type="button" data-image="{name}" class="{"active" if index==0 else ""}">{label}</button>'
                   for index, (label, name) in enumerate(assets))
    checked = all(result["checks"].values())
    check_items = "".join(f'<li>{"✓" if passed else "✗"} {label}</li>' for key, label in [
        ("door_opens", "门由物理驱动打开到约 90°"),
        ("door_closes", "关门回到 2° 以内"),
        ("base_stable", "固定箱体位置稳定"),
        ("no_reported_door_external_contacts", "本次未收到门与外部物体的接触报告"),
        ("floor_supported", "地面碰撞查询命中"),
    ] for passed in [result["checks"][key]])
    page = '''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>教室仿真初版 · L 型双长桌与可开门冰箱</title><style>
*{box-sizing:border-box}body{margin:0;background:#f2f5f7;color:#263644;font:15px/1.75 system-ui,-apple-system,"Noto Sans CJK SC","Microsoft YaHei",sans-serif}main{max-width:1280px;margin:auto;padding:32px 22px 60px}h1{font-size:30px;margin:8px 0}h2{font-size:20px;margin:0 0 12px}h3{font-size:16px;margin:20px 0 6px}p{margin:8px 0 14px}.eyebrow{color:#6b8493;letter-spacing:2px;font-size:12px}.intro{color:#617889;max-width:1000px}.panel{background:white;border:1px solid #dfe6ec;border-radius:12px;overflow:hidden;margin-top:20px}.hero img{display:block;width:100%;aspect-ratio:1.6;object-fit:contain;background:#dde5e9}.tabs{display:flex;gap:8px;flex-wrap:wrap;padding:14px}.tabs button{border:1px solid #d4e0e6;color:#5e7383;background:#f7f9fb;border-radius:6px;padding:7px 16px;font:inherit;cursor:pointer}.tabs .active{background:#276f66;color:white;border-color:#276f66}.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-top:18px}.stat{background:white;border:1px solid #dfe6ec;border-radius:10px;padding:16px 20px}.stat strong{font-size:25px;display:block;color:#236a60}.stat span{color:#758794;font-size:13px}.grid{display:grid;grid-template-columns:1.2fr 1fr;gap:20px}.padded{padding:24px}video{display:block;width:100%;background:#152226;border-radius:8px}.note{color:#748592;font-size:13px}table{width:100%;border-collapse:collapse;font-size:14px}th,td{text-align:left;padding:10px 8px;border-bottom:1px solid #e6ecf0}th{color:#738594;font-weight:500}ul{padding-left:20px}li{margin:6px 0}a{color:#347993;text-underline-offset:3px}nav{display:flex;gap:20px;flex-wrap:wrap;margin-top:22px}.badge{display:inline-block;border-radius:15px;padding:2px 10px;background:#e4f0e9;color:#3b7965;font-size:12px}.chart svg{width:100%}footer{margin-top:20px;font-size:13px;color:#7e8d98}@media(max-width:800px){.grid{grid-template-columns:1fr}.stats{grid-template-columns:1fr 1fr}h1{font-size:25px}main{padding:22px 12px}.padded{padding:18px}}
</style></head><body><main>
<span class="eyebrow">ISAAC SIM · CLASSROOM PREVIEW</span><h1>教室仿真初版：L 型双长桌、案板与独立洗手台</h1><p class="intro">按 8 × 6 米实训教室搭建，保留六套学生课桌椅、侧窗和黑板。两张不锈钢长桌拼成 L；小冰箱放在横桌，案板放在竖桌，独立洗手台架放在案板桌末端旁。</p>
<section class="panel hero"><img id="main-image" src="__HERO__" alt="教室仿真整体布置"><div class="tabs">__TABS__</div></section>
<div class="stats"><div class="stat"><strong>8 × 6 m</strong><span>示例教室 · 六套学生桌椅</span></div><div class="stat"><strong>1.8 × 0.7 m</strong><span>两张长桌 · 高约 0.85 m</span></div><div class="stat"><strong>__OPEN__°</strong><span>冰箱门最大实测开角</span></div><div class="stat"><strong>__CLOSED__°</strong><span>关门结束时的实测角度</span></div></div>
<div class="grid"><section class="panel padded"><h2>冰箱开关门演示</h2><video controls playsinline preload="metadata" poster="__POSTER__"><source src="__VIDEO__" type="video/mp4"></video><p class="note">原生门关节在 PhysX 中由驱动控制：关门 → 打开至 90° → 保持 → 关门。视频来自实际仿真渲染；不是直接写门位姿的动画。渲染时暂停物理，不代表实时控制。</p></section>
<section class="panel padded"><span class="badge">__STATUS__</span><h2 style="margin-top:12px">本轮检查</h2><ul>__CHECKS__</ul><p class="note">以上检查限于本次门驱动与场景演示；尚未执行机器人导航、抓取或拉门任务。</p><div class="chart">__CHART__</div><p class="note">绿色为实测门角，灰色虚线为目标门角。</p></section></div>
<section class="panel padded"><h2>布置与素材</h2><table><thead><tr><th>区域</th><th>布置</th><th>素材</th></tr></thead><tbody>
<tr><td>L 型操作区</td><td>同型号工作桌两张，台面端接</td><td>NVIDIA table_metal_stainless_a03</td></tr>
<tr><td>桌 A</td><td>约 48 × 50 × 50 cm 小冰箱；门朝操作区</td><td>Palatial Mini Fridge D00201，独立门体与铰链</td></tr>
<tr><td>桌 B</td><td>约 60 × 26 cm 案板</td><td>现有 Lightwheel 案板</td></tr>
<tr><td>独立洗手台</td><td>约 90 × 65 cm 四腿钢架，盆沿高约 85 cm</td><td>Lightwheel Sink054 + 本次搭建的钢架</td></tr>
<tr><td>教学区</td><td>六套课桌椅、黑板、侧窗、顶灯</td><td>本次按假定尺寸搭建</td></tr>
</tbody></table></section>
<nav><a href="classroom_snapshot.usda">本轮场景 USD</a><a href="fridge_open_close.mp4">下载开关门视频</a><a href="simulation_result.json">仿真检查记录</a><a href="door_trajectory.json">实测门角轨迹</a><a href="../../../reports/classroom_scene_plan_20261028/index.html">前期素材分析与平面图</a></nav>
<footer>素材署名：NVIDIA 与 Palatial Platforms（CC BY 4.0）；Lightwheel Kitchen（CC BY-NC 4.0）。完整包下载来源与 SHA256 见 classroom_scene/assets/download_manifest.json；本轮保留源码快照、日志与原始渲染帧。原厨房场景与雷达版导航配置保持原有版本。</footer>
</main><script>const pictures=__PICTURES__;document.querySelectorAll('[data-image]').forEach(button=>button.addEventListener('click',()=>{document.getElementById('main-image').src=pictures[button.dataset.image];document.querySelectorAll('[data-image]').forEach(item=>item.classList.toggle('active',item===button));}));</script></body></html>'''
    replacements = {
        "__HERO__": pictures["classroom_open.png"], "__TABS__": tabs,
        "__OPEN__": f'{result["maximum_actual_open_deg"]:.2f}',
        "__CLOSED__": f'{result["final_closed_deg"]:.2f}',
        "__POSTER__": pictures["fridge_open.png"], "__VIDEO__": data_url(video, "video/mp4"),
        "__STATUS__": "本轮检查通过" if checked else "部分检查需继续处理",
        "__CHECKS__": check_items, "__CHART__": chart(rows),
        "__PICTURES__": json.dumps(pictures),
    }
    for key, value in replacements.items():
        page = page.replace(key, value)
    (folder / "index.html").write_text(page)
    inventory = {str(p.relative_to(folder)): {"bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                 for p in folder.rglob("*") if p.is_file() and p.name != "artifact_inventory.json"}
    (folder / "artifact_inventory.json").write_text(json.dumps(inventory, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps({"html": str(folder / "index.html"), "video": str(video), "checks_passed": checked,
                      "files": len(inventory)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
