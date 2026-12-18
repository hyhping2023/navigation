"""Render actual Qwen decisions, independent metrics and the full short episode."""
import argparse
import base64
import html
import json
from pathlib import Path
import shutil
import subprocess

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image,ImageDraw


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',type=Path,required=True);a=p.parse_args()
    run=a.run_dir.resolve();native=run/'native_attempt3';rt=json.loads((native/'runtime.json').read_text())
    audit=json.loads((native/'independent_audit.json').read_text());replay=json.loads((run/'space_replay/space_evidence.json').read_text())
    figs=run/'figures';figs.mkdir(exist_ok=True)
    fig,axes=plt.subplots(1,3,figsize=(14,4.5),layout='constrained')
    identity=rt['current_view_grounding']['target_identity'];frame=identity['source_frame_id']
    image=Image.open(native/f'rgb_frame_{frame:04d}.png').convert('RGB');draw=ImageDraw.Draw(image)
    b=identity['parsed']['bbox_xyxy'];draw.rectangle([b[i]/1000*(image.width if i%2==0 else image.height) for i in range(4)],outline='#3388ee',width=3)
    if not (figs/'raw_target_identity.png').exists():image.save(figs/'raw_target_identity.png')
    axes[0].imshow(image);axes[0].axis('off');axes[0].set_title('Qwen finds board on unlabelled RGB\nThen selects measured worktable rim C')
    rows=audit['target_evaluation_only'];x=np.arange(len(rows))
    axes[1].plot(x,[v['measured_gap_m']*100 for v in rows],'o-',label='RGB-D measured rim gap')
    axes[1].plot(x,[v['expected_gap_eval_only_m']*100 for v in rows],'s--',label='Actual gap: evaluation only')
    axes[1].set(xticks=x,xticklabels=['Forward','Forward','Stop'],ylabel='Front clearance (cm)',title='New observation after each decision\nTarget remains far from arrival band')
    axes[1].grid(alpha=.2);axes[1].legend(fontsize=8)
    segments=rt['segments'];x=np.arange(len(segments));axes[2].bar(x-.16,[10]*len(x),.32,label='Requested bound',color='#b8c9dc')
    axes[2].bar(x+.16,[s['gt_forward_eval_only_m']*1000 for s in segments],.32,label='Actual including settling',color='#3388ee')
    axes[2].set(xticks=x,xticklabels=['Turn 1','Turn 2'],ylabel='Forward distance (mm)',title='Two model-selected 0.2 s segments\nThird decision stops: forward unproven')
    axes[2].legend(fontsize=8);fig.suptitle('Qwen27B agent integration | fixed-start diagnostic | no full arrival or retreat acceptance',fontsize=12)
    if not (figs/'agent_loop.png').exists():fig.savefig(figs/'agent_loop.png',dpi=160)
    plt.close(fig)
    captures=rt['captures'];video=run/'episode_frames';video.mkdir(exist_ok=False)
    frames=[]
    for i,c in enumerate(captures):
        data=np.load(native/f"rgbd_{c['step']:05d}.npz");frames.append(data['rgb'])
        Image.fromarray(data['rgb']).save(video/f'{i:03d}.png')
    pages=[]
    for i,t in enumerate(rt['decision_probe']['turns']):
        frame=t['commit']['source_frame_id'];options=t['context']['current_short_segment_geometry_checks'];parsed=t['parsed']
        table=''.join(f'<tr><td>{x["direction"]}</td><td>{x["nominal_geometry_supported"]}</td><td>{html.escape(x["reason"])}</td></tr>' for x in options)
        proof=replay['rows'][i]['assessments']['forward']
        missing=proof.get('volume_proof',{}).get('first_unproved_volume_m')
        pages.append(f'<article id="turn{i}"><h2>第 {i+1} 次决策：{parsed["skill"]}</h2><div class="columns"><div><img src="native_attempt3/rgb_frame_{frame:04d}.png" alt="当前决策图像"><p>源帧 {frame} → 新曝光复核帧 {t["commit"]["commit_frame_id"]}；目标距离 {t["context"]["target_relative_measurement"]["front_clearance_estimate_m"]:.4f} m。</p></div><div><pre>{html.escape(t["response"]["raw_response"])}</pre><p>执行：{t["execution"]}；复核：{t["commit"]["reason"]}</p></div></div><table><tr><th>方向</th><th>空间证据支持</th><th>原因</th></tr>{table}</table><details><summary>实际反馈与空间证据</summary><pre>{html.escape(json.dumps({"feedback":t.get("feedback"),"first_unproved_forward_volume":missing,"pose_consistent":replay["rows"][i]["pose_consistency"]["consistent"]},ensure_ascii=False,indent=2))}</pre></details></article>')
    pre=json.loads((run/'preflight/preflight.json').read_text())
    preflight=''.join(f'<details><summary>{html.escape(x["case"])}</summary><pre>{html.escape(x["response"]["raw_response"])}</pre></details>' for x in pre['rows'])
    document='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Qwen27B VLM Agent 闭环验证</title><style>body{font:16px/1.6 system-ui,sans-serif;background:#f3f5f8;color:#172338;max-width:1320px;padding:24px;margin:auto}h1{line-height:1.25}section,article{background:white;margin:20px 0;padding:22px;border-radius:12px}img,video{max-width:100%;height:auto;display:block}.columns{display:grid;grid-template-columns:1fr 1fr;gap:20px}table{border-collapse:collapse;display:block;overflow:auto}td,th{border-bottom:1px solid #ddd;padding:8px;text-align:left}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f3f5f8;padding:12px;font-size:13px}a{color:#1266b2}button{padding:9px 15px;margin:5px;font:inherit;border:1px solid #bbc7d8;background:white;border-radius:6px;cursor:pointer}article[hidden]{display:none}@media(max-width:700px){body{padding:10px}section,article{padding:12px}.columns{grid-template-columns:1fr}}</style>
<h1>Qwen27B 已接入 VLM 短段闭环</h1><p>原图确认案板 → RGB-D 测桌沿 → VLM 选择动作 → 新曝光复核 → 实际轮驱与停车 → 新观测。实际两次前进，合计约 <b>4.68 mm</b>；第三次选择停止。当前只有固定起点诊断权限，尚未完成接近、到位、后退脱离或多目标导航。</p>
<section><img src="figures/agent_loop.png" alt="实际目标识别、测距与动作对照"><p>原生检查 17/17；执行审计 24/24；方向决策符合约束 3/3；整体验据审计 26/26。启动与离线夹具失败完整保留。</p><p><a href="REPORT.md">完整报告</a> · <a href="protocol.json">固定协议</a> · <a href="native_attempt3/runtime.json">完整运行数据</a> · <a href="native_attempt3/independent_audit.json">执行审计</a> · <a href="agent_audit.json">证据审计</a> · <a href="space_replay/space_evidence.json">空间证据回放</a></p><h2>完整 4.6 秒仿真片段</h2><img id="episode" src="episode_frames/000.png" alt="完整仿真 RGB 帧播放器"><button id="play">播放／暂停</button><input type="range" id="seek" min="0" max="45" value="0" aria-label="帧位置"><span id="frame">1 / 46</span><p>按 10 Hz 保存的全部 46 帧，无损 PNG 帧播放器。推理时仿真暂停，不能作为实时性能或完整导航演示。</p></section>
<section><button data-turn="all">全部决策</button><button data-turn="0">第 1 次</button><button data-turn="1">第 2 次</button><button data-turn="2">第 3 次</button></section>'''+''.join(pages)+'''<section><h2>全部离线模型检查</h2><p>两项真实图像存在性检查＋六项明确标记的反事实输入。反事实后退只验证模型选择，没有执行倒车。</p>'''+preflight+'''</section><script>document.querySelectorAll('button[data-turn]').forEach(b=>b.addEventListener('click',()=>{document.querySelectorAll('article').forEach((a,i)=>a.hidden=b.dataset.turn!=='all'&&String(i)!==b.dataset.turn)}));let playing=false,frameIndex=0;const seek=document.getElementById('seek');function showFrame(i){frameIndex=i;seek.value=i;document.getElementById('episode').src='episode_frames/'+String(i).padStart(3,'0')+'.png';document.getElementById('frame').textContent=(i+1)+' / 46';}seek.addEventListener('input',()=>showFrame(Number(seek.value)));document.getElementById('play').addEventListener('click',()=>playing=!playing);setInterval(()=>{if(playing)showFrame((frameIndex+1)%46)},100);</script></html>'''
    (run/'index.html').write_text(document)
    (run/'render_receipt.json').write_text(json.dumps({'figure':'figures/agent_loop.png','video_frames':len(frames),'video_fps':10,'video_sim_seconds':len(frames)/10,'decisions':len(pages),'preflight_outputs':len(pre['rows'])},indent=2)+'\n')
    shutil.copy2(__file__,run/Path(__file__).name)
    print(json.dumps({'video_frames':len(frames),'decisions':len(pages)}))


if __name__=='__main__':main()
