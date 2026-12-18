"""Standalone HTML containing physical videos, traces and actual online outputs."""
import argparse
import base64
from collections import Counter
import html
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from .evaluation import read_json, write_json, summarize


def uri(path, mime):
    return "data:"+mime+";base64,"+base64.b64encode(Path(path).read_bytes()).decode()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evaluation", type=Path, required=True)
    args = p.parse_args()
    root = args.evaluation.resolve()
    subprocess.run([sys.executable, "-m", "rgbnav.report", "--evaluation", str(root), "--videos"], check=True)
    summary, manifest = summarize(root), read_json(root/"manifest.json")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    cards, records = [], []
    for number, result in enumerate(summary["results"], 1):
        folder = root/"episodes"/result["id"]
        observations = [json.loads(line) for line in (folder/"observations.jsonl").read_text().splitlines()]
        stats = Counter(row["policy_prediction"]["reason"] for row in observations)
        commands = np.load(folder/"trajectory.npz")["commands"]
        dt = np.diff(commands[:, 1])
        forward = float(dt[commands[:-1, 3] == 2].sum())
        reverse = float(dt[commands[:-1, 3] == 3].sum())
        inputs = sorted((root/"policy_outputs").glob(f"episode_*_{result['target_category']}"))
        diagnostic = root/"policy_outputs"/f"episode_{number:03d}_{result['target_category']}"
        if not diagnostic.is_dir():
            diagnostic = None
        samples = []
        if diagnostic:
            available = sorted(diagnostic.glob("frame_*.npz"))
            indices = sorted(set([0, len(available)//2, len(available)-1]))
            for index in indices:
                values = np.load(available[index])
                rgb_path = folder/"rgb"/f"frame_{index:06d}.png"
                if not rgb_path.exists():
                    continue
                rgb = np.array(Image.open(rgb_path))
                fig, axes = plt.subplots(1, 3, figsize=(14, 4))
                overlay = rgb.copy()
                overlay[values["mask"]] = (.45*overlay[values["mask"]]+.55*np.array([240, 65, 90])).astype(np.uint8)
                axes[0].imshow(overlay)
                axes[0].set_title(f"RGB + online target mask / {index/10:.1f}s")
                depth = axes[1].imshow(values["depth_m"], vmin=.15, vmax=4., cmap="magma_r")
                axes[1].set_title("RGB-predicted depth (m)")
                fig.colorbar(depth, ax=axes[1], fraction=.04)
                known, occupied = values["known"], values["occupied"]
                image = np.full((*known.shape, 3), .35)
                image[known] = .92
                image[occupied] = [0.8, .15, .12]
                origin, res = values["origin"], float(values["resolution"])
                extent = [origin[0], origin[0]+len(known)*res, origin[1], origin[1]+len(known)*res]
                axes[2].imshow(image.transpose(1, 0, 2), origin="lower", extent=extent)
                pose = values["map_from_base"]
                axes[2].scatter(*pose[:2, 3], c="blue", s=15)
                axes[2].arrow(*pose[:2, 3], *(pose[:2, 0]*.25), color="blue", width=.025)
                axes[2].set(xlim=(pose[0, 3]-2., pose[0, 3]+2.), ylim=(pose[1, 3]-2., pose[1, 3]+2.))
                axes[2].set_title("Causal local map / gray unknown / red occupied")
                axes[0].axis("off")
                axes[1].axis("off")
                fig.tight_layout()
                path = root/"plots"/f"{result['id']}_online_{index:06d}.png"
                fig.savefig(path, dpi=120)
                plt.close(fig)
                samples.append('<img loading="lazy" alt="Online RGB depth mask and map" src="'+uri(path,"image/png")+'">')
        record = {"id": result["id"], "forward_s": forward, "reverse_s": reverse,
                  "reason_frames": dict(stats), "online_diagnostics": str(diagnostic) if diagnostic else None,
                  "outcome": result["outcome"], "path_length_m": result["path_length_m"]}
        records.append(record)
        top = "; ".join(f"{reason}: {count} 帧" for reason, count in stats.most_common(4))
        cards.append(f'''<section><h2>{number}. {html.escape(result['id'])} / {result['target_category']}</h2>
        <p>结果：{result['outcome']}；真实路程 {result['path_length_m']:.3f} m；前进 {forward:.2f} s；后退 {reverse:.2f} s；
        原地旋转 {result['stationary_rotation_s']:.2f} s；终点误差 {result['position_error_m']:.3f} m / {result['heading_error_rad']:.3f} rad。</p>
        <p>{html.escape(top)}</p>
        <video controls preload="metadata" src="{uri(folder/'front_rgb.mp4','video/mp4')}"></video>
        <img alt="Physical rollout compared with expert" src="{uri(root/'plots'/(result['id']+'.png'),'image/png')}">
        {''.join(samples)}</section>''')
    write_json(root/"behavior_analysis.json", {"records": records, "online_outputs": True,
        "model": manifest["model_revisions"], "oracle_used_for_control": False,
        "limitations": "Short validation trials establish execution behavior, not a full test success rate."})
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Our method RGB navigation validation</title>
    <style>body{max-width:1200px;margin:36px auto;padding:0 20px;font:16px/1.7 system-ui;color:#183042;background:#f5f8fa}
    section{background:white;border-radius:12px;padding:24px;margin:24px 0}video{width:55%;background:#111}img{max-width:100%;height:auto}video+img{width:42%;vertical-align:top}h1,h2{line-height:1.3}</style>
    <h1>我们的方法：纯 RGB 几何探索与 SAM 3.1 目标接近</h1>
    <p>独立初版。Depth Pro 预测深度；RGB/PnP 估计位姿；局部栅格与底盘轮廓检查；SAM 3.1 文本分割、多帧三维关联和地面接近位姿。
    左转、右转、前进、后退、暂停、到达六动作互斥执行。</p>
    <p>下方是验证集短测，不能作为完整测试集成功率。相机、动作和物理初始化与专家参考相同。
    世界真值仅用于评测。所有视频和图片均直接嵌入，深度/掩码/局部地图取自实际在线推理，无离线补算。</p>'''+''.join(cards)+"</html>"
    (root/"index.html").write_text(page)
    print(json.dumps({"html": str(root/"index.html"), "embedded_media": True, "episodes": len(records)}))


if __name__ == "__main__":
    main()
